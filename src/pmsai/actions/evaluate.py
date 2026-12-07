"""Part C evaluation: late-payment model vs rules on held-out months, data-quality checks
against planted errors, and grounding checks on LLM reasons and draft messages.

Usage:  python -m pmsai.actions.evaluate [--provider lmstudio] [--per-type 5]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter

from .. import config, db
from ..config import llm_settings
from ..llm import Llm
from . import candidates, late_model
from .explain import explain


def anomaly_scores() -> dict:
    with db.admin(vector=False) as conn:
        planted = conn.execute("SELECT kind, record_id::text FROM pms.planted_anomaly").fetchall()
        landlords = [r[0] for r in conn.execute("SELECT landlord_id::text FROM pms.landlord").fetchall()]
    truth = {"duplicate_payment": {r for k, r in planted if k == "duplicate_payment"},
             "expense_amount_typo": {r for k, r in planted if k == "expense_amount_typo"}}
    dup_flags, exp_flags = [], []
    for landlord in landlords:
        dup_flags += candidates.duplicate_payments(landlord)
        exp_flags += candidates.expense_outliers(landlord)
    dup_hit = [a for a in dup_flags if a.facts["payment_id"] in truth["duplicate_payment"]
               or a.facts["earlier_payment_id"] in truth["duplicate_payment"]]
    found_dups = {a.facts["payment_id"] for a in dup_hit} | {a.facts["earlier_payment_id"] for a in dup_hit}
    exp_hit = [a for a in exp_flags if a.facts["expense_id"] in truth["expense_amount_typo"]]

    def pr(flags, hits, found, total):
        return {"flags": len(flags), "true_flags": len(hits),
                "precision": round(len(hits) / len(flags), 3) if flags else None,
                "planted": total, "recall": round(len(found) / total, 3) if total else None}

    return {"duplicate_receipts": pr(dup_flags, dup_hit, found_dups & truth["duplicate_payment"],
                                     len(truth["duplicate_payment"])),
            "expense_amount_typos": pr(exp_flags, exp_hit, {a.facts["expense_id"] for a in exp_hit},
                                       len(truth["expense_amount_typo"])),
            "note": "Rules were written before looking at the planted records; Tukey far-out fence "
                    "(Q3 + 3 x IQR) per category, and same lease + same amount within 2 days."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--per-type", type=int, default=5)
    args = parser.parse_args()
    started = time.perf_counter()
    report = {"late_payment_model": late_model.evaluate()}
    print(json.dumps(report["late_payment_model"]["results"], indent=2), flush=True)
    report["data_quality_checks"] = anomaly_scores()
    print(json.dumps(report["data_quality_checks"], indent=2), flush=True)

    landlord = "c28b2aa8-e123-5ca6-8719-fc30f3e69f5f"
    t0 = time.perf_counter()
    actions = candidates.recommend(landlord)
    report["candidates_landlord_a"] = {"total": len(actions), "by_type": dict(Counter(a.action_type for a in actions)),
                                       "seconds": round(time.perf_counter() - t0, 1)}
    llm = Llm(llm_settings(args.provider, args.model))
    picked, per = [], Counter()
    for a in actions:  # the top-ranked few of every type
        if per[a.action_type] < args.per_type:
            picked.append(a); per[a.action_type] += 1
    checks = []
    for a in picked:
        out = explain(llm, a)
        c = out.get("checks", {})
        checks.append({"type": a.action_type, "subject": a.subject, "priority": a.priority, "reason": out["reason"],
                       "message": out.get("message"), "cited_fields": out.get("cited_fields"),
                       "fields_ok": c.get("fields_ok"), "numbers_ok": c.get("numbers_ok"),
                       "unsupported_numbers": c.get("unsupported_numbers"), "unknown_fields": c.get("unknown_fields"),
                       "source": out["source"]})
        print(a.action_type, c, "|", out["reason"][:120], flush=True)
    n = len(checks)
    msgs = [x for x in checks if x["message"]]
    report["explanations"] = {
        "llm": llm.name, "actions_explained": n,
        "cite_only_real_fields": round(sum(bool(x["fields_ok"]) for x in checks) / n, 3),
        "all_numbers_grounded": round(sum(bool(x["numbers_ok"]) for x in checks) / n, 3),
        "draft_messages": len(msgs),
        "fell_back_to_template": sum(not x["numbers_ok"] for x in checks),
        "details": checks}
    report["seconds"] = round(time.perf_counter() - started, 1)
    (config.RESULTS / f"actions_eval_{llm.settings.provider}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report["explanations"].items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
