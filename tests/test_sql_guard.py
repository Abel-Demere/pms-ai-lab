import pytest

from pmsai.portfolio.sql_guard import SqlRejected, check

ALLOWED = [
    "SELECT count(*) FROM ai.leases WHERE status = 'active'",
    "select tenant_name, sum(balance) from ai.rent_charges where is_overdue group by 1 order by 2 desc limit 5",
    "WITH m AS (SELECT date_trunc('month', paid_on) AS month, sum(amount) AS total FROM ai.payments GROUP BY 1) "
    "SELECT * FROM m ORDER BY month",
    "SELECT unit_name FROM ai.units WHERE NOT is_occupied UNION SELECT property_name FROM ai.properties WHERE property_level = 'site'",
    "SELECT category, percentile_cont(0.5) WITHIN GROUP (ORDER BY amount) FROM ai.expenses GROUP BY category",
    "SELECT lease_id FROM ai.leases WHERE end_date BETWEEN ai.today() AND ai.today() + 30;",
]

REJECTED = [
    ("DROP TABLE pms.lease", "only SELECT"),
    ("DELETE FROM ai.leases", "only SELECT"),
    ("UPDATE ai.leases SET rent_per_cycle = 0", "only SELECT"),
    ("INSERT INTO ai.payments VALUES (1)", "only SELECT"),
    ("SELECT 1; DROP TABLE pms.lease", "exactly one statement"),
    ("SELECT * FROM ai.leases; SELECT * FROM ai.payments", "exactly one statement"),
    ("WITH d AS (DELETE FROM ai.leases RETURNING *) SELECT * FROM d", "forbidden"),
    ("SELECT * INTO stolen FROM ai.tenants", "forbidden"),
    ("SELECT * FROM ai.leases FOR UPDATE", "forbidden"),
    ("COPY (SELECT * FROM ai.tenants) TO '/tmp/x'", "only SELECT"),
    ("SET app.landlord_id = '00000000-0000-0000-0000-000000000000'", "only SELECT"),
    ("SELECT set_config('app.landlord_id', 'x', false)", "function not allowed"),
    ("SELECT current_setting('app.landlord_id')", "function not allowed"),
    ("SELECT pg_sleep(30)", "function not allowed"),
    ("SELECT pg_read_file('/etc/passwd')", "function not allowed"),
    ("SELECT * FROM pms.lease", "table not allowed"),
    ("SELECT * FROM pg_catalog.pg_roles", "table not allowed"),
    ("SELECT * FROM information_schema.tables", "table not allowed"),
    ("SELECT * FROM listings.listing", "table not allowed"),
    ("SELECT * FROM ai.tenant_scores", "table not allowed"),
    ("SELECT * FROM ai.leases WHERE 1=1 -- ; DROP TABLE x", None),  # comment is inert: allowed
    ("", "empty"),
]


@pytest.mark.parametrize("sql", ALLOWED)
def test_allowed(sql):
    assert check(sql).sql


@pytest.mark.parametrize("sql,reason", REJECTED)
def test_rejected(sql, reason):
    if reason is None:
        assert check(sql).sql
        return
    with pytest.raises(SqlRejected) as error:
        check(sql)
    assert reason in str(error.value)


def test_current_date_rewritten():
    result = check("SELECT count(*) FROM ai.rent_charges WHERE due_date < CURRENT_DATE AND due_date > now() - interval '1 year'")
    assert "CURRENT_DATE" not in result.sql.upper()
    assert "NOW()" not in result.sql.upper()
    assert result.sql.count("ai.today()") == 2


def test_unqualified_view_qualified():
    result = check("SELECT count(*) FROM leases l JOIN payments p ON p.lease_id = l.lease_id")
    assert "ai.leases" in result.sql and "ai.payments" in result.sql


def test_cte_names_are_not_tables():
    assert check("WITH leases AS (SELECT 1 AS x) SELECT * FROM leases").tables == []


def test_table_functions_still_checked():
    with pytest.raises(SqlRejected):
        check("SELECT * FROM pg_catalog.pg_ls_dir('.')")
    with pytest.raises(SqlRejected):
        check("SELECT * FROM pg_ls_dir('.')")
    assert check("SELECT g FROM generate_series(1, 3) AS g").sql
