"""Ask your portfolio: question -> SQL -> guarded execution -> plain-language answer.

Two prompt styles are compared in the evaluation:
* zero_shot: the bare view/column list and the question.
* schema_examples: column meanings, business rules (what "overdue", "active", "occupied"
  mean here, how to use ai.today()) and a handful of worked examples. The examples are
  deliberately different from the evaluation questions.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .. import db
from ..llm import Llm, strip_fences
from .executor import QueryResult, execute
from .sql_guard import AI_VIEWS, SqlRejected

SQL_RULES = "Return only one PostgreSQL SELECT statement, with no explanation and no code fences."


@lru_cache(maxsize=1)
def bare_schema() -> str:
    with db.admin(vector=False) as conn:
        rows = conn.execute("""SELECT table_name, string_agg(column_name, ', ' ORDER BY ordinal_position)
                               FROM information_schema.columns WHERE table_schema = 'ai'
                               GROUP BY table_name ORDER BY table_name""").fetchall()
    return "\n".join(f"ai.{t}({cols})" for t, cols in rows if t in AI_VIEWS)


RICH_SCHEMA = """Views (PostgreSQL, schema "ai"). Money is in ETB. All rows already belong to the signed-in landlord.

ai.properties(property_id, property_name, property_level, property_type, city, parent_name, top_level_property_name,
              area_sqm, bedrooms, listing_rent_monthly, currency)
  property_level is 'site' | 'building' | 'floor' | 'room'. Sites contain buildings, buildings floors, floors rooms.
  top_level_property_name = the site/building at the top of the hierarchy ("property" in reports).
ai.units(unit_id, unit_name, floor_name, top_level_property_name, city, listing_rent_monthly,
         active_lease_id, is_occupied, vacant_since, days_vacant)
  One row per room. Use it for occupancy and vacancy. days_vacant/vacant_since are NULL if never leased.
ai.leases(lease_id, tenant_id, tenant_name, business_name, property_id, property_name, property_level,
          top_level_property_name, city, start_date, end_date, ended_on, status, payment_cycle_months,
          rent_per_cycle, monthly_rent, due_day)
  status is 'active' | 'future' | 'ended_early' | 'expired'. end_date is the day after the term ends.
  payment_cycle_months: 1 monthly, 3 quarterly, 6 half-yearly. due_day is NULL unless a custom due day is set.
ai.tenants(tenant_id, tenant_name, business_name, email, property_id, property_name)
ai.rent_charges(lease_id, tenant_id, tenant_name, property_name, top_level_property_name, lease_status,
                period_start, period_end, due_date, amount_due, amount_paid, balance, payment_status,
                is_overdue, days_overdue)
  One row per rent period. payment_status 'paid' | 'partial' | 'unpaid'. A charge is overdue when
  is_overdue is true (unpaid balance and due_date before today). "Owed"/"outstanding" = balance.
ai.payments(payment_id, lease_id, tenant_name, property_name, top_level_property_name, paid_on, amount, reference)
  Rent received. "Collected"/"income"/"revenue" = sum(amount) by paid_on.
ai.expenses(expense_id, property_id, property_name, top_level_property_name, category, amount,
            occurred_on, resolved_on, status)
  category: 'Repairs' | 'Utilities' | 'Services' | 'Staff' | 'Marketing'. status 'open' | 'resolved'.
ai.issues(issue_id, property_id, property_name, top_level_property_name, title, opened_on, resolved_on,
          last_update_on, status, days_open)

Rules:
- Today is ai.today(). Never use CURRENT_DATE or now(). "This month" = date_trunc('month', ai.today());
  "last month" = the calendar month before it; "this year" = date_trunc('year', ai.today()).
- Date arithmetic: ai.today() + 30 adds 30 days. Use half-open ranges: d >= start AND d < end.
- When the question names a month or year ("November 2026", "in 2025"), filter on those literal dates.
- Count tenants with count(DISTINCT tenant_id). Use only the views and columns above, spelled exactly.
- Overdue means is_overdue = true (payment_status is never 'overdue').
- Answer exactly what is asked: one total gives one row. Do not add GROUP BY breakdowns (per property,
  per tenant, ...) unless the question asks "per", "by", "each" or for a list.
- Compute totals in SQL; return the columns needed to answer (e.g. a name AND its amount)."""

EXAMPLES = [
    ("How many rooms are occupied?", "SELECT count(*) FROM ai.units WHERE is_occupied"),
    ("What is the total open balance on partially paid rent periods?",
     "SELECT sum(balance) FROM ai.rent_charges WHERE payment_status = 'partial'"),
    ("What did each tenant pay in October 2026?",
     "SELECT tenant_name, sum(amount) AS paid FROM ai.payments WHERE paid_on >= '2026-10-01' AND paid_on < '2026-11-01' GROUP BY tenant_name ORDER BY paid DESC"),
    ("Which leases are overdue by more than 60 days?",
     "SELECT DISTINCT lease_id, tenant_name FROM ai.rent_charges WHERE is_overdue AND days_overdue > 60"),
    ("How much utility spending was there last quarter?",
     "SELECT sum(amount) FROM ai.expenses WHERE category = 'Utilities' AND occurred_on >= date_trunc('quarter', ai.today()) - interval '3 months' AND occurred_on < date_trunc('quarter', ai.today())"),
    ("List leases starting next month.",
     "SELECT tenant_name, start_date FROM ai.leases WHERE start_date >= date_trunc('month', ai.today()) + interval '1 month' AND start_date < date_trunc('month', ai.today()) + interval '2 months'"),
    ("Average days open of unresolved issues per top-level property",
     "SELECT top_level_property_name, round(avg(days_open), 1) FROM ai.issues WHERE status = 'open' GROUP BY 1 ORDER BY 2 DESC"),
]


def prompt(style: str, question: str) -> tuple[str, str]:
    if style == "zero_shot":
        system = f"You write PostgreSQL queries for a property-management database.\n{SQL_RULES}"
        user = f"Tables:\n{bare_schema()}\n\nQuestion: {question}"
    elif style == "schema_examples":
        shots = "\n\n".join(f"Question: {q}\nSQL: {s}" for q, s in EXAMPLES)
        system = f"You write PostgreSQL queries for a landlord's property-management database.\n{SQL_RULES}"
        user = f"{RICH_SCHEMA}\n\nExamples:\n{shots}\n\nQuestion: {question}\nSQL:"
    else:
        raise ValueError(style)
    return system, user


def clean_sql(text: str) -> str:
    sql = strip_fences(text)
    sql = re.sub(r"^\s*SQL:\s*", "", sql, flags=re.I)
    return sql.strip().rstrip(";").strip()


ANSWER_SYSTEM = """You answer a landlord's question using ONLY the query result given. Be brief (1-3 sentences),
use the numbers exactly as given (you may round money to whole ETB and add thousands separators), and say
when the result is empty. Never add up, average or otherwise calculate new numbers yourself; if the result
is a list, describe the first few rows and say how many rows there are. Do not mention SQL."""


@dataclass
class Answer:
    question: str
    sql: str | None = None
    result: QueryResult | None = None
    answer: str | None = None
    error: str | None = None
    error_kind: str | None = None          # rejected | sql_error | timeout | llm_error
    llm_seconds: float = 0.0
    rewrites: list[str] = field(default_factory=list)


def generate_sql(llm: Llm, question: str, style: str) -> tuple[str, float]:
    system, user = prompt(style, question)
    reply = llm.chat(system, user, max_tokens=500)
    return clean_sql(reply.text), reply.seconds


def ask(llm: Llm, question: str, landlord_id: str, style: str = "schema_examples",
        with_answer: bool = True, max_rows: int = 200) -> Answer:
    out = Answer(question)
    try:
        out.sql, out.llm_seconds = generate_sql(llm, question, style)
    except Exception as error:
        out.error, out.error_kind = f"LLM call failed: {error}", "llm_error"
        return out
    try:
        out.result = execute(out.sql, landlord_id, max_rows=max_rows)
        out.rewrites = out.result.guard.rewrites
    except SqlRejected as error:
        out.error, out.error_kind = str(error), "rejected"
        return out
    except Exception as error:
        message = str(error).splitlines()[0]
        out.error = message
        out.error_kind = "timeout" if "statement timeout" in message else "sql_error"
        return out
    if with_answer:
        preview = {"columns": out.result.columns, "rows": out.result.rows[:30],
                   "total_rows": len(out.result.rows), "truncated": out.result.truncated}
        try:
            reply = llm.chat(ANSWER_SYSTEM, f"Question: {question}\nResult: {json.dumps(preview, default=str)}",
                             max_tokens=250)
            out.answer = reply.text.strip()
        except Exception as error:
            out.answer = f"(Could not phrase an answer: {error}. The table below is the result.)"
    return out
