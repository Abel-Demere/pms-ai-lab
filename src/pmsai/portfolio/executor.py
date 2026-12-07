"""Run a guarded SELECT as the read-only role, scoped to one landlord."""
from __future__ import annotations

import time
import uuid
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

import psycopg

from .. import config
from .sql_guard import GuardResult, check

MAX_ROWS = 200
TIMEOUT_MS = 3000


@dataclass
class QueryResult:
    sql: str
    columns: list[str]
    rows: list[tuple]
    truncated: bool
    seconds: float
    guard: GuardResult


def plain(value):
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, uuid.UUID):
        return str(value)
    return value


def execute(sql: str, landlord_id: str, max_rows: int = MAX_ROWS, timeout_ms: int = TIMEOUT_MS,
            guarded: bool = True) -> QueryResult:
    """guarded=False is only for the hand-written gold SQL in the evaluation; it still runs
    under the same role, RLS scope, read-only transaction and timeout."""
    guard = check(sql) if guarded else GuardResult(sql)
    landlord = str(uuid.UUID(str(landlord_id)))  # validates the format before it is interpolated
    started = time.perf_counter()
    with psycopg.connect(config.READONLY_DATABASE_URL) as conn:
        conn.read_only = True
        with conn.transaction():
            conn.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
            conn.execute(f"SET LOCAL app.landlord_id = '{landlord}'")
            # A server-side cursor streams rows, so the limit is enforced without
            # rewriting the query (ORDER BY and LIMIT in the query keep their meaning).
            with conn.cursor(name="llm_query") as cur:
                cur.execute(guard.sql)
                rows = cur.fetchmany(max_rows + 1)
                columns = [d.name for d in cur.description]
    truncated = len(rows) > max_rows
    rows = [tuple(plain(v) for v in r) for r in rows[:max_rows]]
    return QueryResult(guard.sql, columns, rows, truncated, time.perf_counter() - started, guard)
