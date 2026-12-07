"""LLM layer for next-best actions: a short grounded reason, and for tenant-facing actions an
editable draft message. Nothing is ever sent; the demo only shows text the landlord can copy.

Checks on every LLM output:
* cited_fields must be keys of the action's facts (no invented fields);
* every number in the reason or message must appear in the facts (no invented amounts/dates).
Failures fall back to a deterministic template that is grounded by construction.
"""
from __future__ import annotations

import json
import re

from ..llm import Llm, parse_json
from .candidates import RULES, Action

MESSAGE_TYPES = {"overdue_follow_up", "pre_due_reminder", "renewal_offer"}

SYSTEM = """You help a landlord act on a recommended task. You get the task type, the rule that triggered it
and its FACTS (JSON). Reply with a JSON object:
  "reason": one or two sentences explaining why this task matters now, using only the FACTS;
  "cited_fields": the list of FACTS keys you used;
  "message": only if asked, a short, polite, respectful message the landlord could send to the tenant
             (no threats, no legal language, no fees that are not in the FACTS), signed "Your landlord".
Use numbers exactly as they appear in FACTS (money in ETB). Do not invent anything."""

SCHEMA = {"type": "object", "additionalProperties": False,
          "required": ["reason", "cited_fields", "message"],
          "properties": {"reason": {"type": "string"},
                         "cited_fields": {"type": "array", "items": {"type": "string"}},
                         "message": {"type": ["string", "null"]}}}

NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers_in(obj) -> set[float]:
    out = set()
    for v in (obj.values() if isinstance(obj, dict) else obj):
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            out |= {float(v), float(round(v)), round(float(v), 2)}
            if 0 < v < 1:  # probabilities may be written as percentages
                out |= {round(v * 100), round(v * 100, 1)}
        elif isinstance(v, str):
            for n in NUMBER.findall(v):
                out.add(float(n.replace(",", "")))
            if re.match(r"^\d{4}-\d{2}-\d{2}$", v):  # dates may be written as "10 December 2026"
                y, m, d = v.split("-")
                out |= {float(y), float(int(m)), float(int(d))}
        elif isinstance(v, (list, dict)):
            out |= _numbers_in(v if isinstance(v, dict) else {i: x for i, x in enumerate(v)})
    return out


def check_grounding(text: str, facts: dict, rule: str = "") -> list[str]:
    """Numbers must come from the facts or from the rule text the model was shown (thresholds)."""
    allowed = _numbers_in(facts) | {float(n.replace(",", "")) for n in NUMBER.findall(rule)}
    bad = []
    for n in NUMBER.findall(text or ""):
        x = float(n.replace(",", ""))
        if x < 10 and x == int(x):  # small counts like "1" or "2 periods" still need to match below
            if x in allowed or x in (0, 1):
                continue
        if not any(abs(x - a) <= max(0.51, 0.005 * a) for a in allowed):
            bad.append(n)
    return bad


def template(action: Action) -> dict:
    f = action.facts
    if action.action_type == "overdue_follow_up":
        reason = (f"{f['overdue_periods']} rent period(s) unpaid, {f['overdue_amount_etb']:,.0f} ETB in total; "
                  f"the oldest is {f['oldest_days_overdue']} days overdue.")
        message = (f"Dear {f['tenant_name']},\nOur records show {f['overdue_amount_etb']:,.0f} ETB of rent for "
                   f"{f['property_name']} is still open. Could you let me know when you can pay, or tell me if our "
                   "records are wrong?\nYour landlord")
    elif action.action_type == "pre_due_reminder":
        reason = (f"Rent of {f['amount_due_etb']:,.0f} ETB is due on {f['due_date']}; {f['past_periods_paid_late']} of "
                  f"{f['past_periods']} past periods were paid late.")
        message = (f"Dear {f['tenant_name']},\nA friendly reminder that rent of {f['amount_due_etb']:,.0f} ETB for "
                   f"{f['property_name']} is due on {f['due_date']}. Thank you!\nYour landlord")
    elif action.action_type == "renewal_offer":
        reason = f"The lease ends on {f['end_date']} ({f['days_until_end']} days); monthly rent is {f['monthly_rent']:,.0f} ETB."
        message = (f"Dear {f['tenant_name']},\nYour lease for {f['property_name']} ends on {f['end_date']}. "
                   "Would you like to renew? I would be glad to discuss it.\nYour landlord")
    elif action.action_type == "vacant_unit":
        reason = ("Never leased; listed at " if f.get("never_leased") else f"Vacant for {f['days_vacant']} days; listed at ") \
                 + f"{f['listing_rent_monthly']:,.0f} ETB per month."
        message = None
    elif action.action_type == "data_quality_check":
        reason = f"{f['check'].capitalize()}: {f['amount_etb']:,.0f} ETB."
        message = None
    else:
        reason = f"'{f['title']}' has had no update for {f['days_since_update']} days."
        message = None
    return {"reason": reason, "cited_fields": [], "message": message, "source": "template"}


def explain(llm: Llm | None, action: Action) -> dict:
    want_message = action.action_type in MESSAGE_TYPES
    facts = {k: v for k, v in action.facts.items() if not k.endswith("_id") and k not in ("earlier_payment_id",)}
    if action.model:
        facts["model_reason_codes"] = [c["feature"] for c in action.model.get("reason_codes", [])]
    if llm is None:
        return {**template(action), "checks": {"fields_ok": True, "numbers_ok": True}}
    user = (f"Task: {action.label}\nRule: {RULES[action.action_type]}\nFACTS: {json.dumps(facts, default=str)}\n"
            f"{'Include a message.' if want_message else 'Do not include a message.'}")
    try:
        reply = parse_json(llm.chat(SYSTEM, user, max_tokens=400, json_schema=SCHEMA).text)
    except Exception as error:
        return {**template(action), "checks": {"fields_ok": None, "numbers_ok": None}, "llm_error": str(error)}
    cited = [str(c) for c in (reply.get("cited_fields") or [])]
    fields_ok = bool(cited) and all(c in facts for c in cited)
    unsupported = check_grounding(str(reply.get("reason", "")), facts, RULES[action.action_type])
    message = reply.get("message") if want_message else None
    if message:
        unsupported += check_grounding(str(message), facts, RULES[action.action_type])
    out = {"reason": str(reply.get("reason", "")), "cited_fields": cited, "message": message, "source": "llm",
           "checks": {"fields_ok": fields_ok, "numbers_ok": not unsupported, "unsupported_numbers": unsupported,
                      "unknown_fields": [c for c in cited if c not in facts]}}
    if not out["checks"]["numbers_ok"]:
        out["fallback"] = template(action)  # the UI shows the grounded template instead
    return out
