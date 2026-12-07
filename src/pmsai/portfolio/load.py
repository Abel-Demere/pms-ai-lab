"""Load BaleBeyt-format synthetic backups into the pms schema.

Input: JSON backups written by BaleBeyt's tools/test_data/generate_dataset.py (run
read-only by scripts/generate_pms_data.ps1), one per landlord.

The lab adds one documented layer on top, because the generator times every receipt with
independent random noise (so there is no per-lease payment habit to learn):

* Payment behaviour: each lease gets a hidden payer profile (punctual / occasional /
  chronic / deteriorating). Receipt dates are re-drawn from that profile, with a small
  year-end seasonal delay. A receipt whose new date falls after "today" has not arrived
  yet and is dropped, so habitual late payers carry real balances.
* Planted data-quality errors: ~0.8% duplicated receipts and ~1% expense amounts typed
  10x too large, recorded in pms.planted_anomaly so Part C's checks can be scored.

Profiles and anomalies are ground truth for evaluation only; they are never model
features and the LLM role cannot read them.

Usage:  python -m pmsai.portfolio.load
"""
from __future__ import annotations

import calendar
import json
import random
import time
import uuid
from collections import defaultdict
from datetime import date, timedelta

from .. import config, db

AS_OF = date(2026, 12, 7)
GRACE_DAYS = 3
LANDLORDS = [("a1", "Landlord A (synthetic)"), ("b2", "Landlord B (synthetic)"), ("c3", "Landlord C (synthetic)")]
PROFILES = (("punctual", 0.55), ("occasional", 0.25), ("chronic", 0.12), ("deteriorating", 0.08))
CATEGORY = {"Electricity bill": "Utilities", "Water bill": "Utilities", "Roof leak repair": "Repairs",
            "Door lock replacement": "Repairs", "Gate repair": "Repairs", "Toilet repair": "Repairs",
            "Sink repair": "Repairs", "Cleaning service fee": "Services", "Security guard salary": "Staff",
            "Advertising cost": "Marketing"}


def add_months(day: date, months: int) -> date:
    total = day.year * 12 + day.month - 1 + months
    year, month = divmod(total, 12)
    return date(year, month + 1, min(day.day, calendar.monthrange(year, month + 1)[1]))


def rent_due_date(start: date, end: date, due_day: int | None) -> date:
    """Same rule as BaleBeyt's rentDueDate: first due day on/after the period start."""
    if not due_day:
        return start

    def on(year, month):
        year, month = year + (month - 1) // 12, (month - 1) % 12 + 1
        return date(year, month, min(due_day, calendar.monthrange(year, month)[1]))

    due = on(start.year, start.month)
    if due < start:
        due = on(start.year, start.month + 1)
    last = end - timedelta(days=1)
    return (start if last < start else last) if due > last else due


def day(text: str | None) -> date | None:
    return date.fromisoformat(text[:10]) if text else None


def delay_days(rng: random.Random, profile: str, due: date) -> int:
    if profile == "punctual":
        late = rng.random() < 0.04
    elif profile == "occasional":
        late = rng.random() < 0.30
    elif profile == "chronic":
        late = rng.random() < 0.75
    else:  # deteriorating: punctual until the last five months, then mostly late
        late = rng.random() < (0.70 if due >= add_months(AS_OF, -5) else 0.05)
    delay = rng.randint(GRACE_DAYS + 1, 30) if late else rng.randint(-6, GRACE_DAYS)
    if due.month in (12, 1) and rng.random() < 0.3:  # year-end squeeze
        delay += rng.randint(1, 5)
    return delay


def load_landlord(tag: str, name: str, rows: dict, out: dict, rng: random.Random):
    data = json.loads((config.RAW / "pms" / f"landlord_{tag}.json").read_text(encoding="utf-8"))
    landlord = data["user_id"]
    out["landlord"].append((landlord, name))

    parents = {}
    for p in data["properties"]:
        pid = p["property_id"]
        parents[pid] = p["parent_id"]
        city = (p.get("property_address") or "").split(",")[-1].strip() or None
        out["property"].append((pid, landlord, p["parent_id"], p["property_name"], p["property_type"],
                                p.get("market_property_type"), city, p.get("property_area"),
                                None if p.get("bedroom_count") is None else int(p["bedroom_count"]),
                                None if p.get("bathroom_count") is None else int(p["bathroom_count"]),
                                p.get("listing_price"), p.get("listing_currency_code") or "ETB"))
        for o in p.get("owners") or []:
            out["property_owner"].append((pid, landlord, o["name"], o["ownershipPercentage"], o["isPrimary"]))
    for pid in parents:
        node, depth = pid, 0
        while node:
            out["property_path"].append((landlord, pid, node, depth))
            node, depth = parents.get(node), depth + 1

    for t in data["tenants"]:
        out["tenant"].append((t["tenant_id"], landlord, t["property_id"], t["tenant_first_name"],
                              t["tenant_last_name"], t["business_name"], t["tenant_email"]))

    agreements = {a["contract_id"]: a for a in data["agreements"]}
    last_paid_period = defaultdict(lambda: date.min)
    for p in data["payments"]:
        for item in json.loads(p["allocation_json"])["items"]:
            last_paid_period[p["agreement_id"]] = max(last_paid_period[p["agreement_id"]], day(item["due_date"]))
    leases = {}
    for c in data["contracts"]:
        a = agreements[c["contract_id"]]
        terms = json.loads(c["rental_terms_json"]) if c.get("rental_terms_json") else {}
        lease = dict(id=c["contract_id"], agreement=a["agreement_id"], start=day(c["contract_start_date"]),
                     end=day(c["contract_end_date"]), ended=day(c["contract_ended_on"]),
                     cycle=int(a["payment_cycle"]), rent=float(a["rent_price"]), due_day=terms.get("due_day"),
                     property=c["property_id"])
        # Lease-term variety: the generator centres every 24-month lease on "today", so none
        # ends soon. Shorten ~18% of running leases to the first period boundary 5-90 days
        # ahead (never cutting off a period that already has a receipt).
        if not lease["ended"] and lease["start"] <= AS_OF < lease["end"] and rng.random() < 0.18:
            n = 1
            while add_months(lease["start"], n * lease["cycle"]) <= AS_OF + timedelta(days=5):
                n += 1
            new_end = add_months(lease["start"], n * lease["cycle"])
            if new_end < lease["end"] and new_end <= AS_OF + timedelta(days=90) \
                    and last_paid_period[a["agreement_id"]] < new_end:
                lease["end"] = new_end
                out["stats"]["leases_shortened_to_end_within_90_days"] += 1
        leases[c["contract_id"]] = lease
        out["lease"].append((lease["id"], landlord, c["tenant_id"], c["property_id"], lease["start"], lease["end"],
                             lease["ended"], lease["cycle"], lease["rent"], lease["due_day"]))
        profile = rng.choices([p for p, _ in PROFILES], [w for _, w in PROFILES])[0]
        lease["profile"] = profile
        out["payer_profile"].append((lease["id"], profile))
        k, due_by_start = 0, {}
        while True:
            begin, finish = add_months(lease["start"], k * lease["cycle"]), add_months(lease["start"], (k + 1) * lease["cycle"])
            if begin >= lease["end"] or (lease["ended"] and begin > lease["ended"]):
                break
            due = rent_due_date(begin, finish, lease["due_day"])
            due_by_start[begin] = due
            out["rent_charge"].append((lease["id"], landlord, k, begin, finish, due, lease["rent"]))
            k += 1
        lease["due_by_start"] = due_by_start

    by_agreement = {l["agreement"]: l for l in leases.values()}
    for p in data["payments"]:
        lease = by_agreement[p["agreement_id"]]
        alloc = json.loads(p["allocation_json"])["items"]
        first = day(alloc[0]["due_date"])
        due = lease["due_by_start"][first]
        original = day(p["actual_payed_date"])
        if due > AS_OF:
            paid_on = original  # paid in advance; keep the generator's date
        else:
            paid_on = max(lease["start"], due + timedelta(days=delay_days(rng, lease["profile"], due)))
            if paid_on > AS_OF:
                out["stats"]["receipts_not_yet_arrived"] += 1
                continue
        out["payment"].append((p["payment_id"], landlord, lease["id"], lease["property"], paid_on,
                               float(p["paid_amount"]), p.get("payment_reference")))
        for item in alloc:
            out["payment_allocation"].append((p["payment_id"], landlord, lease["id"], day(item["due_date"]),
                                              float(item["amount"])))
        if rng.random() < 0.008:  # planted: the same receipt entered twice, unallocated
            dup = str(uuid.uuid5(uuid.NAMESPACE_URL, f"dup/{p['payment_id']}"))
            out["payment"].append((dup, landlord, lease["id"], lease["property"],
                                   min(AS_OF, paid_on + timedelta(days=rng.choice((0, 0, 1)))),
                                   float(p["paid_amount"]), p.get("payment_reference")))
            out["planted_anomaly"].append(("duplicate_payment", dup, landlord, f"copy of {p['payment_id']}"))

    for log in data["property_logs"]:
        opened, resolved = day(log["occurred_on"]), day(log["resolved_on"])
        if log["log_type"] == "expense":
            amount = float(log["amount"])
            if rng.random() < 0.01:  # planted: an extra zero typed
                amount *= 10
                out["planted_anomaly"].append(("expense_amount_typo", log["log_id"], landlord, "amount x10"))
            out["expense"].append((log["log_id"], landlord, log["property_id"], CATEGORY.get(log["title"], "Other"),
                                   log["title"], amount, opened, resolved))
        else:
            last_update = resolved or min(AS_OF, opened + timedelta(days=rng.randint(0, 40)))
            out["issue"].append((log["log_id"], landlord, log["property_id"], log["title"], opened, resolved,
                                 last_update))


COLUMNS = {
    "landlord": "landlord_id, display_name",
    "property": "property_id, landlord_id, parent_id, name, hierarchy_type, property_type, city, area_sqm, "
                "bedrooms, bathrooms, listing_rent_monthly, currency",
    "property_path": "landlord_id, property_id, ancestor_id, depth",
    "property_owner": "property_id, landlord_id, owner_name, ownership_pct, is_primary",
    "tenant": "tenant_id, landlord_id, property_id, first_name, last_name, business_name, email",
    "lease": "lease_id, landlord_id, tenant_id, property_id, start_date, end_date, ended_on, "
             "payment_cycle_months, rent_per_cycle, due_day",
    "payer_profile": "lease_id, profile",
    "rent_charge": "lease_id, landlord_id, period_no, period_start, period_end, due_date, amount_due",
    "payment": "payment_id, landlord_id, lease_id, property_id, paid_on, amount, reference",
    "payment_allocation": "payment_id, landlord_id, lease_id, period_start, amount",
    "expense": "expense_id, landlord_id, property_id, category, description, amount, occurred_on, resolved_on",
    "issue": "issue_id, landlord_id, property_id, title, opened_on, resolved_on, last_update_on",
    "planted_anomaly": "kind, record_id, landlord_id, note",
}


def main():
    started = time.perf_counter()
    rng = random.Random(2026)
    out = defaultdict(list)
    out["stats"] = defaultdict(int)
    for tag, name in LANDLORDS:
        load_landlord(tag, name, {}, out, rng)
    # Parents before children so the self-referencing foreign key holds during COPY.
    depth = {pid: d for _, pid, _, d in out["property_path"] if True}
    depth = defaultdict(int)
    for _, pid, _, d in out["property_path"]:
        depth[pid] = max(depth[pid], d)
    out["property"].sort(key=lambda r: depth[r[0]])
    with db.admin(vector=False) as conn:
        for name in ("01_schema.sql", "02_views.sql", "03_security.sql"):
            db.run_sql_file(conn, config.ROOT / "sql" / "portfolio" / name)
        with conn.cursor() as cur:
            cur.execute("INSERT INTO pms.lab_settings (as_of) VALUES (%s)", (AS_OF,))
            cur.execute(f"CREATE OR REPLACE FUNCTION ai.today() RETURNS date LANGUAGE sql IMMUTABLE AS "
                        f"$$ SELECT DATE '{AS_OF.isoformat()}' $$")
            for table, cols in COLUMNS.items():
                with cur.copy(f"COPY pms.{table} ({cols}) FROM STDIN") as copy:
                    for row in out[table]:
                        copy.write_row(row)
            cur.execute("ANALYZE")
        conn.commit()
        counts = {t: conn.execute(f"SELECT count(*) FROM pms.{t}").fetchone()[0] for t in COLUMNS}
    summary = {"as_of": AS_OF.isoformat(), "counts": counts, "behaviour_layer": dict(out["stats"]),
               "planted_anomalies": len(out["planted_anomaly"]), "seconds": round(time.perf_counter() - started, 1)}
    (config.RESULTS / "portfolio_load.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
