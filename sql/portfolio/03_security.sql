-- Defence in depth for LLM-generated SQL (the SQL guard in Python is the first layer):
--  1. portfolio_reader can read ONLY the ai.* views and ai.today(); nothing in pms, listings or public.
--  2. Row-level security on every pms table: rows are visible only when landlord_id matches
--     the session setting app.landlord_id. No setting = no rows (fails closed).
--  3. set_config() is revoked so a SELECT cannot change app.landlord_id mid-query.
--  4. The executor adds a read-only transaction, statement_timeout and a row limit.

REVOKE ALL ON SCHEMA public FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA public FROM PUBLIC;
REVOKE EXECUTE ON FUNCTION pg_catalog.set_config(text, text, boolean) FROM PUBLIC;

-- (ai_view_owner's SELECT grants on pms.* are in 02_views.sql, before the views are created.)

-- The LLM's role: the ai schema only.
REVOKE ALL ON SCHEMA pms FROM portfolio_reader;
GRANT USAGE ON SCHEMA ai TO portfolio_reader;
GRANT SELECT ON ALL TABLES IN SCHEMA ai TO portfolio_reader;
GRANT EXECUTE ON FUNCTION ai.today() TO portfolio_reader;
ALTER ROLE portfolio_reader SET statement_timeout = '5s';
ALTER ROLE portfolio_reader SET default_transaction_read_only = on;
ALTER ROLE portfolio_reader CONNECTION LIMIT 10;

DO $$
DECLARE t text;
BEGIN
  FOREACH t IN ARRAY ARRAY['landlord','property','property_path','property_owner','tenant','lease',
                           'rent_charge','payment','payment_allocation','expense','issue'] LOOP
    EXECUTE format('ALTER TABLE pms.%I ENABLE ROW LEVEL SECURITY', t);
    EXECUTE format('CREATE POLICY landlord_scope ON pms.%I FOR SELECT TO ai_view_owner
                    USING (landlord_id = nullif(current_setting(''app.landlord_id'', true), '''')::uuid)', t);
  END LOOP;
END $$;
-- lab_settings holds no tenant data; it only supplies ai.today().
