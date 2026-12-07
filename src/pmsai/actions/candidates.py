"""Next-best actions for a landlord: candidates from clear SQL rules, ranked by an
explainable priority score. The late-payment model adds proactive reminders.

Every candidate carries the facts that justify it, so the LLM layer (explain.py) can only
restate those facts, and the landlord can check them.

priority = type_weight x urgency x (1 + log10(1 + impact_etb / 1000))
  urgency in [0, 1] says how soon it matters; impact_etb says how much money is at stake.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .. import config
from ..portfolio.executor import execute

TYPE_WEIGHT = {"overdue_follow_up": 1.0, "renewal_offer": 0.9, "pre_due_reminder": 0.8,
               "vacant_unit": 0.7, "data_quality_check": 0.6, "stale_issue": 0.5}
TYPE_LABEL = {"overdue_follow_up": "Follow up overdue rent", "renewal_offer": "Offer a renewal",
              "pre_due_reminder": "Send a friendly reminder before the due date", "vacant_unit": "Fill a vacant room",
              "data_quality_check": "Check a possible data error", "stale_issue": "Update a stalled maintenance issue"}
RULES = {
    "overdue_follow_up": "Rent period with an unpaid balance past its due date.",
    "renewal_offer": "Active lease whose term ends within 60 days.",
    "pre_due_reminder": "Rent due within 14 days on a lease with nothing overdue, where the late-payment model "
                        "estimates at least a 50% chance of a late payment.",
    "vacant_unit": "Room with no active lease for 30+ days, or never leased.",
    "data_quality_check": "Two receipts on the same lease with the same amount within 2 days, or an expense far "
                          "above its category's usual range (above Q3 + 3 x IQR).",
    "stale_issue": "Open maintenance issue with no update for 30+ days.",
}
VACANCY_RELET_MONTHS = 2  # assumed months of lost rent if a renewal is missed


@dataclass
class Action:
    action_type: str
    subject: str
    facts: dict
    urgency: float
    impact_etb: float
    priority: float = 0.0
    model: dict = field(default_factory=dict)

    @property
    def label(self):
        return TYPE_LABEL[self.action_type]


def _priority(a: Action) -> float:
    return round(TYPE_WEIGHT[a.action_type] * a.urgency * (1 + math.log10(1 + max(a.impact_etb, 0) / 1000)), 4)


def _rows(sql: str, landlord: str) -> list[dict]:
    r = execute(sql, landlord, max_rows=5000, guarded=False)
    return [dict(zip(r.columns, row)) for row in r.rows]


def overdue(landlord):
    out = []
    for r in _rows("""SELECT lease_id, tenant_name, property_name, top_level_property_name,
                             count(*) AS overdue_periods, sum(balance) AS overdue_amount_etb,
                             max(days_overdue) AS oldest_days_overdue, min(due_date) AS oldest_due_date
                      FROM ai.rent_charges WHERE is_overdue
                      GROUP BY lease_id, tenant_name, property_name, top_level_property_name""", landlord):
        urgency = min(1.0, 0.4 + r["oldest_days_overdue"] / 60)
        out.append(Action("overdue_follow_up", f"{r['tenant_name']} - {r['property_name']}", r, urgency,
                          r["overdue_amount_etb"]))
    return out


def renewals(landlord):
    out = []
    for r in _rows("""SELECT lease_id, tenant_name, property_name, top_level_property_name, end_date,
                             end_date - ai.today() AS days_until_end, monthly_rent,
                             (SELECT count(*) FROM ai.rent_charges c WHERE c.lease_id = l.lease_id AND c.is_overdue)
                               AS overdue_periods_now
                      FROM ai.leases l
                      WHERE status = 'active' AND end_date > ai.today() AND end_date <= ai.today() + 60""", landlord):
        urgency = 1.0 if r["days_until_end"] <= 30 else 0.6
        out.append(Action("renewal_offer", f"{r['tenant_name']} - {r['property_name']}", r, urgency,
                          r["monthly_rent"] * VACANCY_RELET_MONTHS))
    return out


def vacancies(landlord):
    out = []
    for r in _rows("""SELECT unit_id, unit_name, floor_name, top_level_property_name, listing_rent_monthly,
                             vacant_since, days_vacant
                      FROM ai.units WHERE NOT is_occupied AND (days_vacant >= 30 OR days_vacant IS NULL)""", landlord):
        urgency = 0.3 if r["days_vacant"] is None else min(1.0, r["days_vacant"] / 180)
        r["never_leased"] = r["days_vacant"] is None
        out.append(Action("vacant_unit", f"{r['unit_name']} - {r['top_level_property_name']}", r, urgency,
                          r["listing_rent_monthly"] or 0))
    return out


def stale_issues(landlord):
    out = []
    for r in _rows("""SELECT issue_id, title, property_name, top_level_property_name, opened_on, last_update_on,
                             ai.today() - last_update_on AS days_since_update, days_open
                      FROM ai.issues WHERE status = 'open' AND ai.today() - last_update_on >= 30""", landlord):
        out.append(Action("stale_issue", f"{r['title']} - {r['property_name']}", r,
                          min(1.0, r["days_since_update"] / 120), 0))
    return out


def duplicate_payments(landlord) -> list[Action]:
    # Materialise the view once; a direct self-join of the view re-plans its joins twice (timed out at 3 s).
    rows = _rows("""WITH p AS MATERIALIZED (SELECT payment_id, lease_id, tenant_name, property_name, paid_on, amount
                                          FROM ai.payments)
                    SELECT b.payment_id, b.lease_id, b.tenant_name, b.property_name, b.paid_on, b.amount AS amount_etb,
                           a.payment_id AS earlier_payment_id, a.paid_on AS earlier_paid_on
                    FROM p a JOIN p b
                      ON a.lease_id = b.lease_id AND a.amount = b.amount
                     AND b.paid_on BETWEEN a.paid_on AND a.paid_on + 2
                     AND (a.paid_on, a.payment_id) < (b.paid_on, b.payment_id)""", landlord)
    out = []
    for r in rows:
        r["check"] = "possible duplicate receipt"
        out.append(Action("data_quality_check", f"Receipt {r['tenant_name']} {r['paid_on']}", r, 0.7, r["amount_etb"]))
    return out


def expense_outliers(landlord) -> list[Action]:
    rows = _rows("""WITH q AS (
                       SELECT category, percentile_cont(0.25) WITHIN GROUP (ORDER BY amount) AS q1,
                              percentile_cont(0.75) WITHIN GROUP (ORDER BY amount) AS q3,
                              percentile_cont(0.5) WITHIN GROUP (ORDER BY amount) AS median
                       FROM ai.expenses GROUP BY category)
                    SELECT e.expense_id, e.category, e.property_name, e.occurred_on, e.amount AS amount_etb,
                           round(q.median::numeric, 0) AS category_median_etb,
                           round((q.q3 + 3 * (q.q3 - q.q1))::numeric, 0) AS upper_fence_etb
                    FROM ai.expenses e JOIN q USING (category)
                    WHERE e.amount > q.q3 + 3 * (q.q3 - q.q1)""", landlord)
    out = []
    for r in rows:
        r["check"] = "expense far above its category's usual range"
        out.append(Action("data_quality_check", f"Expense {r['category']} {r['occurred_on']}", r, 0.7, r["amount_etb"]))
    return out


def model_reminders(landlord, as_of=None, threshold: float = 0.5) -> list[Action]:
    import joblib
    from .late_model import FEATURES, build_examples, load_periods, reason_codes
    path = config.MODELS / "late_model.joblib"
    if not path.exists():
        return []
    bundle = joblib.load(path)
    periods = load_periods(landlord)
    as_of = periods.as_of.iloc[0]
    ex = build_examples(periods, include_future=True)
    upcoming = ex[(ex.due_date > as_of) & (ex.due_date <= as_of + pd.Timedelta(days=14)) & (ex.open_prior_periods == 0)]
    if upcoming.empty:
        return []
    p = bundle["lr"].predict_proba(upcoming[FEATURES])[:, 1]
    names = {r["lease_id"]: r for r in _rows("SELECT lease_id, tenant_name, property_name FROM ai.leases", landlord)}
    out = []
    for (_, row), prob in zip(upcoming.iterrows(), p):
        if prob < threshold:
            continue
        lease = names.get(str(row.lease_id), {})
        days = int((row.due_date - as_of).days)
        facts = {"lease_id": str(row.lease_id), "tenant_name": lease.get("tenant_name"),
                 "property_name": lease.get("property_name"), "due_date": row.due_date.date().isoformat(),
                 "days_until_due": days, "amount_due_etb": round(float(row.amount_due), 2),
                 "late_probability": round(float(prob), 2), "past_periods": int(row.prior_periods),
                 "past_periods_paid_late": int(round(row.late_share * row.prior_periods)),
                 "late_in_last_3_periods": int(row.late_last3), "longest_delay_days": int(row.max_delay)}
        a = Action("pre_due_reminder", f"{facts['tenant_name']} - {facts['property_name']}", facts,
                   urgency=1.0 - days / 28, impact_etb=float(row.amount_due) * float(prob),
                   model={"late_probability": round(float(prob), 3), "reason_codes": reason_codes(bundle["lr"], row)})
        out.append(a)
    return out


def recommend(landlord: str, include_model: bool = True) -> list[Action]:
    actions = (overdue(landlord) + renewals(landlord) + vacancies(landlord) + stale_issues(landlord)
               + duplicate_payments(landlord) + expense_outliers(landlord))
    if include_model:
        actions += model_reminders(landlord)
    for a in actions:
        a.facts = {k: (float(v) if isinstance(v, (np.floating,)) else v) for k, v in a.facts.items()}
        a.priority = _priority(a)
    return sorted(actions, key=lambda a: -a.priority)
