"""Validate (and minimally rewrite) LLM-generated SQL before it reaches the database.

Rules: exactly one statement; it must be a read-only query (SELECT / set operation, CTEs
allowed); no data-modifying CTEs, SELECT INTO, row locks, COPY, SET, DDL or DML; every
table must be one of the ai.* views (or a CTE defined in the query); functions outside a
safe list are rejected. CURRENT_DATE / now() are rewritten to ai.today() so answers use the
data set's "today"; unqualified view names are qualified with "ai.".

This is the first of several layers; the database role, row-level security, read-only
transaction, statement timeout and row limit still apply if a check is ever missed.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError

AI_VIEWS = {"properties", "leases", "tenants", "rent_charges", "payments", "units", "expenses", "issues"}

FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Create, exp.Drop, exp.Alter,
                   exp.Command, exp.Into, exp.Lock, exp.TruncateTable, exp.Copy, exp.Set, exp.Grant,
                   exp.Transaction, exp.Commit, exp.Rollback, exp.Use, exp.LoadData, exp.Pragma)
QUERY_ROOTS = (exp.Select, exp.Union, exp.Intersect, exp.Except, exp.Subquery)

# Functions sqlglot does not model as typed expressions arrive as exp.Anonymous.
# Only these anonymous names are allowed; everything else (set_config, pg_sleep,
# pg_read_file, dblink, lo_import, current_setting, ...) is rejected.
SAFE_ANONYMOUS = {"today", "age", "date_part", "make_date", "make_interval", "justify_days", "to_date",
                  "initcap", "string_agg", "array_agg", "width_bucket", "nullif", "greatest", "least",
                  "btrim", "split_part", "format", "date", "to_number", "trunc", "mode", "bool_or", "bool_and",
                  "every", "rank", "dense_rank", "row_number", "ntile", "lag", "lead", "first_value",
                  "last_value", "percent_rank", "cume_dist", "concat_ws", "position", "strpos"}
DENY_SUBSTRINGS = ("set_config", "current_setting", "pg_", "dblink", "lo_", "sleep", "query_to_xml",
                   "nextval", "setval", "txid", "inet_", "version", "copy", "file")


class SqlRejected(ValueError):
    pass


@dataclass
class GuardResult:
    sql: str
    rewrites: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)


def _today() -> exp.Expression:
    return sqlglot.parse_one("ai.today()", read="postgres")


def check(sql: str) -> GuardResult:
    text = (sql or "").strip().rstrip(";").strip()
    if not text:
        raise SqlRejected("empty query")
    try:
        statements = [s for s in sqlglot.parse(text, read="postgres") if s is not None]
    except ParseError as error:
        raise SqlRejected(f"could not parse SQL: {str(error).splitlines()[0][:160]}")
    if len(statements) != 1:
        raise SqlRejected(f"exactly one statement allowed, got {len(statements)}")
    tree = statements[0]
    if not isinstance(tree, QUERY_ROOTS):
        raise SqlRejected(f"only SELECT queries are allowed, got {type(tree).__name__.upper()}")
    for node in tree.walk():
        if isinstance(node, FORBIDDEN_NODES):
            raise SqlRejected(f"forbidden construct: {type(node).__name__.upper()}")

    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    rewrites, tables = [], []
    for table in list(tree.find_all(exp.Table)):
        name, schema = table.name.lower(), (table.db or "").lower()
        if not name:  # e.g. a table function such as generate_series(...)
            continue
        if not schema and name in cte_names:
            continue
        if schema in ("", "ai") and name in AI_VIEWS:
            if not schema:
                table.set("db", exp.to_identifier("ai"))
                rewrites.append(f"qualified {name} as ai.{name}")
            tables.append(f"ai.{name}")
            continue
        raise SqlRejected(f"table not allowed: {table.sql('postgres')} (use only ai.{{{', '.join(sorted(AI_VIEWS))}}})")

    for func in list(tree.find_all(exp.Func)):
        if isinstance(func, exp.Anonymous):
            fname = func.name.lower()
            if fname not in SAFE_ANONYMOUS or any(bad in fname for bad in DENY_SUBSTRINGS):
                raise SqlRejected(f"function not allowed: {func.name}")
            if fname == "today":
                parent = func.parent
                if not (isinstance(parent, exp.Dot) and parent.this.name.lower() == "ai"):
                    raise SqlRejected("use ai.today(), not today()")
        elif isinstance(func, (exp.CurrentDate, exp.CurrentTimestamp, exp.CurrentTime)):
            func.replace(_today())
            rewrites.append("replaced CURRENT_DATE/now() with ai.today()")

    final = tree.sql(dialect="postgres") if rewrites else text
    return GuardResult(final, sorted(set(rewrites)), sorted(set(tables)))
