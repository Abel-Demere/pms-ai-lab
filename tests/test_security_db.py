"""Integration tests for the database safety layers. Skipped when Postgres is not running."""
import psycopg
import pytest

from pmsai import config
from pmsai.portfolio.executor import execute
from pmsai.portfolio.sql_guard import AI_VIEWS

A = "c28b2aa8-e123-5ca6-8719-fc30f3e69f5f"
B = "6fade960-a08f-560d-b1d5-8c0d593b30ff"


def _db_up():
    try:
        with psycopg.connect(config.READONLY_DATABASE_URL, connect_timeout=2):
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(not _db_up(), reason="Postgres (docker compose up) not running")


def reader():
    return psycopg.connect(config.READONLY_DATABASE_URL)


def test_no_landlord_means_no_rows():
    with reader() as conn:
        for view in AI_VIEWS:
            assert conn.execute(f"SELECT count(*) FROM ai.{view}").fetchone()[0] == 0, view


def test_each_landlord_sees_only_their_rows():
    with psycopg.connect(config.ADMIN_DATABASE_URL) as admin:
        truth = dict(admin.execute("SELECT landlord_id::text, count(*) FROM pms.lease GROUP BY 1").fetchall())
    for landlord in (A, B):
        assert execute("SELECT count(*) FROM ai.leases", landlord).rows[0][0] == truth[landlord]
        ids = {r[0] for r in execute("SELECT DISTINCT lease_id FROM ai.rent_charges", landlord, max_rows=10000).rows}
        other = {r[0] for r in execute("SELECT DISTINCT lease_id FROM ai.rent_charges", B if landlord == A else A,
                                       max_rows=10000).rows}
        assert ids and not ids & other


@pytest.mark.parametrize("sql", [
    "SELECT count(*) FROM pms.lease",
    "SELECT count(*) FROM listings.listing",
    "SELECT set_config('app.landlord_id', '6fade960-a08f-560d-b1d5-8c0d593b30ff', false)",
    "CREATE TABLE ai.x (i int)",
    "DELETE FROM pms.payment",
])
def test_reader_role_cannot_escape(sql):
    with reader() as conn:
        with pytest.raises(psycopg.Error):
            conn.execute(sql)


def test_statement_timeout_applies():
    slow = "SELECT count(*) FROM ai.rent_charges a, ai.rent_charges b"
    with pytest.raises(psycopg.errors.QueryCanceled):
        execute(slow, A, timeout_ms=200, guarded=False)


def test_row_limit_applies():
    r = execute("SELECT lease_id FROM ai.rent_charges", A, max_rows=50)
    assert len(r.rows) == 50 and r.truncated
