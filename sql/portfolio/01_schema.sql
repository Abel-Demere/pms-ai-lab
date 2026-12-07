-- Part B/C: a BaleBeyt-style property-management schema (synthetic data only).
-- Modelled on BaleBeyt's properties, tenants, lease_contracts, lease_agreements,
-- lease_payments (allocation_json) and property_logs tables, normalised for analytics:
-- the agreement is folded into lease, allocation_json becomes payment_allocation rows,
-- property_logs split into expense and issue, and the place hierarchy gets a closure table.

DO $$ BEGIN
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ai_view_owner') THEN
    CREATE ROLE ai_view_owner NOLOGIN;
  END IF;
  IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'portfolio_reader') THEN
    CREATE ROLE portfolio_reader LOGIN PASSWORD 'reader_local_only';
  END IF;
END $$;

DROP SCHEMA IF EXISTS ai CASCADE;
DROP SCHEMA IF EXISTS pms CASCADE;
CREATE SCHEMA pms;

CREATE TABLE pms.lab_settings (
    id      boolean PRIMARY KEY DEFAULT true CHECK (id),
    as_of   date NOT NULL           -- the synthetic data's "today"
);

CREATE TABLE pms.landlord (
    landlord_id  uuid PRIMARY KEY,
    display_name text NOT NULL
);

CREATE TABLE pms.property (
    property_id          uuid PRIMARY KEY,
    landlord_id          uuid NOT NULL REFERENCES pms.landlord,
    parent_id            uuid REFERENCES pms.property,
    name                 text NOT NULL,
    hierarchy_type       text NOT NULL CHECK (hierarchy_type IN ('site','building','floor','room')),
    property_type        text,
    city                 text,
    area_sqm             numeric(10,1),
    bedrooms             int,
    bathrooms            int,
    listing_rent_monthly numeric(14,2),
    currency             char(3) NOT NULL DEFAULT 'ETB'
);

-- Closure table: one row per (property, ancestor-or-self). Answers "everything inside
-- building X" and "is any ancestor leased" without recursive SQL at query time.
CREATE TABLE pms.property_path (
    landlord_id uuid NOT NULL,
    property_id uuid NOT NULL REFERENCES pms.property,
    ancestor_id uuid NOT NULL REFERENCES pms.property,
    depth       int  NOT NULL,
    PRIMARY KEY (property_id, ancestor_id)
);

CREATE TABLE pms.property_owner (
    property_id   uuid NOT NULL REFERENCES pms.property,
    landlord_id   uuid NOT NULL,
    owner_name    text NOT NULL,
    ownership_pct numeric(5,2) NOT NULL,
    is_primary    boolean NOT NULL
);

CREATE TABLE pms.tenant (
    tenant_id     uuid PRIMARY KEY,
    landlord_id   uuid NOT NULL REFERENCES pms.landlord,
    property_id   uuid REFERENCES pms.property,
    first_name    text,
    last_name     text,
    business_name text,
    email         text
);

CREATE TABLE pms.lease (
    lease_id             uuid PRIMARY KEY,           -- BaleBeyt contract_id
    landlord_id          uuid NOT NULL REFERENCES pms.landlord,
    tenant_id            uuid NOT NULL REFERENCES pms.tenant,
    property_id          uuid NOT NULL REFERENCES pms.property,
    start_date           date NOT NULL,
    end_date             date NOT NULL,              -- exclusive: the first day after the term
    ended_on             date,                       -- set when finished early (last billed day)
    payment_cycle_months int  NOT NULL,
    rent_per_cycle       numeric(14,2) NOT NULL,
    due_day              int,
    CHECK (start_date < end_date)
);

-- Every rent period on the lease's grid with its due date (BaleBeyt's due projection).
CREATE TABLE pms.rent_charge (
    lease_id     uuid NOT NULL REFERENCES pms.lease,
    landlord_id  uuid NOT NULL,
    period_no    int  NOT NULL,
    period_start date NOT NULL,
    period_end   date NOT NULL,                      -- exclusive
    due_date     date NOT NULL,
    amount_due   numeric(14,2) NOT NULL,
    PRIMARY KEY (lease_id, period_start)
);

CREATE TABLE pms.payment (
    payment_id  uuid PRIMARY KEY,
    landlord_id uuid NOT NULL REFERENCES pms.landlord,
    lease_id    uuid NOT NULL REFERENCES pms.lease,
    property_id uuid NOT NULL REFERENCES pms.property,
    paid_on     date NOT NULL,
    amount      numeric(14,2) NOT NULL CHECK (amount > 0),
    reference   text
);

CREATE TABLE pms.payment_allocation (
    payment_id   uuid NOT NULL REFERENCES pms.payment,
    landlord_id  uuid NOT NULL,
    lease_id     uuid NOT NULL,
    period_start date NOT NULL,
    amount       numeric(14,2) NOT NULL,
    PRIMARY KEY (payment_id, period_start),
    FOREIGN KEY (lease_id, period_start) REFERENCES pms.rent_charge (lease_id, period_start)
);

CREATE TABLE pms.expense (
    expense_id  uuid PRIMARY KEY,
    landlord_id uuid NOT NULL REFERENCES pms.landlord,
    property_id uuid NOT NULL REFERENCES pms.property,
    category    text NOT NULL,
    description text,
    amount      numeric(14,2) NOT NULL,
    occurred_on date NOT NULL,
    resolved_on date
);

CREATE TABLE pms.issue (
    issue_id       uuid PRIMARY KEY,
    landlord_id    uuid NOT NULL REFERENCES pms.landlord,
    property_id    uuid NOT NULL REFERENCES pms.property,
    title          text NOT NULL,
    opened_on      date NOT NULL,
    resolved_on    date,
    last_update_on date NOT NULL
);

-- Ground truth for the lab's own evaluations. Never visible to the LLM role and never
-- used as a model feature.
CREATE TABLE pms.planted_anomaly (
    kind        text NOT NULL,           -- duplicate_payment | expense_amount_typo
    record_id   uuid NOT NULL,
    landlord_id uuid NOT NULL,
    note        text
);
CREATE TABLE pms.payer_profile (
    lease_id uuid PRIMARY KEY REFERENCES pms.lease,
    profile  text NOT NULL               -- punctual | occasional | chronic | deteriorating
);

CREATE INDEX ON pms.property (landlord_id, parent_id);
CREATE INDEX ON pms.property_path (ancestor_id);
CREATE INDEX ON pms.lease (landlord_id, property_id);
CREATE INDEX ON pms.lease (landlord_id, end_date);
CREATE INDEX ON pms.rent_charge (landlord_id, due_date);
CREATE INDEX ON pms.payment (landlord_id, paid_on);
CREATE INDEX ON pms.payment (lease_id);
CREATE INDEX ON pms.payment_allocation (lease_id, period_start);
CREATE INDEX ON pms.expense (landlord_id, occurred_on);
CREATE INDEX ON pms.issue (landlord_id, resolved_on);
