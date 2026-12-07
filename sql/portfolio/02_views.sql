-- The only objects the text-to-SQL role can read: flat, documented views in schema "ai".
-- They are owned by ai_view_owner (not the table owner), so the row-level-security
-- policies on pms.* apply to every row these views return.
-- The view owner may read the base tables (RLS still applies to it: it is not their owner).
GRANT USAGE ON SCHEMA pms TO ai_view_owner;
GRANT SELECT ON pms.lab_settings, pms.landlord, pms.property, pms.property_path, pms.property_owner,
                pms.tenant, pms.lease, pms.rent_charge, pms.payment, pms.payment_allocation,
                pms.expense, pms.issue
      TO ai_view_owner;

CREATE SCHEMA ai AUTHORIZATION ai_view_owner;
SET ROLE ai_view_owner;

-- The data set's "today". Generated SQL must use ai.today(), never CURRENT_DATE;
-- the SQL guard rewrites CURRENT_DATE / now() to ai.today() as a safety net.
-- A constant, so the planner inlines it (a SECURITY DEFINER lookup is not inlined and runs
-- once per row: measured as a 3 s timeout on rent_charges). The loader re-creates it with
-- the data set's as-of date after loading.
CREATE FUNCTION ai.today() RETURNS date LANGUAGE sql IMMUTABLE AS
$$ SELECT DATE '2000-01-01' $$;

CREATE VIEW ai.properties AS
SELECT p.property_id,
       p.name                    AS property_name,
       p.hierarchy_type          AS property_level,   -- site | building | floor | room
       p.property_type,                               -- apartment, office, commercial, ...
       p.city,
       parent.name               AS parent_name,
       root.name                 AS top_level_property_name,
       p.area_sqm,
       p.bedrooms,
       p.listing_rent_monthly,
       p.currency
FROM pms.property p
LEFT JOIN pms.property parent ON parent.property_id = p.parent_id
JOIN pms.property_path rp ON rp.property_id = p.property_id
JOIN pms.property root ON root.property_id = rp.ancestor_id AND root.parent_id IS NULL;
COMMENT ON VIEW ai.properties IS 'Every place: sites contain buildings, buildings contain floors, floors contain rooms.';

CREATE VIEW ai.leases AS
SELECT l.lease_id,
       l.tenant_id,
       concat_ws(' ', t.first_name, t.last_name) AS tenant_name,
       t.business_name,
       l.property_id,
       p.name                     AS property_name,
       p.hierarchy_type           AS property_level,
       root.name                  AS top_level_property_name,
       p.city,
       l.start_date,
       l.end_date,                                    -- the day after the final day of the term
       l.ended_on,                                    -- set only when finished early
       CASE WHEN l.start_date > ai.today() THEN 'future'
            WHEN l.ended_on IS NOT NULL AND l.ended_on < ai.today() THEN 'ended_early'
            WHEN l.end_date <= ai.today() THEN 'expired'
            ELSE 'active' END    AS status,
       l.payment_cycle_months,
       l.rent_per_cycle,
       round(l.rent_per_cycle / l.payment_cycle_months, 2) AS monthly_rent,
       l.due_day
FROM pms.lease l
JOIN pms.tenant t ON t.tenant_id = l.tenant_id
JOIN pms.property p ON p.property_id = l.property_id
JOIN pms.property_path rp ON rp.property_id = l.property_id
JOIN pms.property root ON root.property_id = rp.ancestor_id AND root.parent_id IS NULL;

CREATE VIEW ai.tenants AS
SELECT t.tenant_id,
       concat_ws(' ', t.first_name, t.last_name) AS tenant_name,
       t.business_name,
       t.email,
       t.property_id,
       p.name AS property_name
FROM pms.tenant t
LEFT JOIN pms.property p ON p.property_id = t.property_id;

CREATE VIEW ai.rent_charges AS
-- Paid amount per period via an indexed LATERAL lookup. (A grouped CTE here was rescanned
-- once per outer row under some plans: 476 loops, 4 s for a one-month filter.)
SELECT c.lease_id,
       l.tenant_id,
       l.tenant_name,
       l.property_name,
       l.top_level_property_name,
       l.status                   AS lease_status,
       c.period_start,
       c.period_end,
       c.due_date,
       c.amount_due,
       coalesce(p.amount_paid, 0)                         AS amount_paid,
       c.amount_due - coalesce(p.amount_paid, 0)          AS balance,
       CASE WHEN coalesce(p.amount_paid, 0) >= c.amount_due THEN 'paid'
            WHEN coalesce(p.amount_paid, 0) > 0 THEN 'partial'
            ELSE 'unpaid' END                             AS payment_status,
       (c.amount_due > coalesce(p.amount_paid, 0) AND c.due_date < ai.today()) AS is_overdue,
       CASE WHEN c.amount_due > coalesce(p.amount_paid, 0) AND c.due_date < ai.today()
            THEN ai.today() - c.due_date END              AS days_overdue
FROM pms.rent_charge c
JOIN ai.leases l ON l.lease_id = c.lease_id
LEFT JOIN LATERAL (
    SELECT sum(a.amount) AS amount_paid FROM pms.payment_allocation a
    WHERE a.lease_id = c.lease_id AND a.period_start = c.period_start
) p ON true
-- Billing stops when a lease ends early: periods after ended_on are not owed.
WHERE NOT EXISTS (SELECT 1 FROM pms.lease x WHERE x.lease_id = c.lease_id
                  AND x.ended_on IS NOT NULL AND c.period_start > x.ended_on);
COMMENT ON VIEW ai.rent_charges IS 'One row per rent period of each lease. Overdue = unpaid balance and due_date before ai.today().';

CREATE VIEW ai.payments AS
SELECT pay.payment_id,
       pay.lease_id,
       l.tenant_name,
       l.property_name,
       l.top_level_property_name,
       pay.paid_on,
       pay.amount,
       pay.reference
FROM pms.payment pay
JOIN ai.leases l ON l.lease_id = pay.lease_id;

CREATE VIEW ai.units AS
-- Rentable rooms. A room is occupied when it, or a floor/building/site containing it,
-- has an active lease today.
WITH active AS (
    SELECT lease_id, property_id FROM ai.leases WHERE status = 'active'
), last_end AS (
    SELECT pp.property_id, max(coalesce(l.ended_on + 1, l.end_date)) AS last_lease_end
    FROM pms.property_path pp
    JOIN pms.lease l ON l.property_id = pp.ancestor_id
    WHERE coalesce(l.ended_on + 1, l.end_date) <= ai.today()
    GROUP BY pp.property_id
)
SELECT r.property_id                    AS unit_id,
       r.name                           AS unit_name,
       parent.name                      AS floor_name,
       root.name                        AS top_level_property_name,
       r.city,
       r.listing_rent_monthly,
       occ.lease_id                     AS active_lease_id,
       occ.lease_id IS NOT NULL         AS is_occupied,
       CASE WHEN occ.lease_id IS NULL THEN le.last_lease_end END AS vacant_since,
       CASE WHEN occ.lease_id IS NULL AND le.last_lease_end IS NOT NULL
            THEN ai.today() - le.last_lease_end END              AS days_vacant
FROM pms.property r
LEFT JOIN pms.property parent ON parent.property_id = r.parent_id
JOIN pms.property_path rp ON rp.property_id = r.property_id
JOIN pms.property root ON root.property_id = rp.ancestor_id AND root.parent_id IS NULL
LEFT JOIN LATERAL (
    SELECT a.lease_id FROM pms.property_path pp JOIN active a ON a.property_id = pp.ancestor_id
    WHERE pp.property_id = r.property_id LIMIT 1
) occ ON true
LEFT JOIN last_end le ON le.property_id = r.property_id
WHERE r.hierarchy_type = 'room';
COMMENT ON VIEW ai.units IS 'Rooms only. days_vacant is NULL when the room was never leased.';

CREATE VIEW ai.expenses AS
SELECT e.expense_id,
       e.property_id,
       p.name           AS property_name,
       root.name        AS top_level_property_name,
       e.category,
       e.amount,
       e.occurred_on,
       e.resolved_on,
       CASE WHEN e.resolved_on IS NULL THEN 'open' ELSE 'resolved' END AS status
FROM pms.expense e
JOIN pms.property p ON p.property_id = e.property_id
JOIN pms.property_path rp ON rp.property_id = e.property_id
JOIN pms.property root ON root.property_id = rp.ancestor_id AND root.parent_id IS NULL;

CREATE VIEW ai.issues AS
SELECT i.issue_id,
       i.property_id,
       p.name           AS property_name,
       root.name        AS top_level_property_name,
       i.title,
       i.opened_on,
       i.resolved_on,
       i.last_update_on,
       CASE WHEN i.resolved_on IS NULL THEN 'open' ELSE 'resolved' END AS status,
       CASE WHEN i.resolved_on IS NULL THEN ai.today() - i.opened_on END AS days_open
FROM pms.issue i
JOIN pms.property p ON p.property_id = i.property_id
JOIN pms.property_path rp ON rp.property_id = i.property_id
JOIN pms.property root ON root.property_id = rp.ancestor_id AND root.parent_id IS NULL;

RESET ROLE;
