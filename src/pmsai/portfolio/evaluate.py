"""Execution-accuracy evaluation of text-to-SQL, zero-shot vs schema+examples.

A prediction is correct when, executed under the same read-only, landlord-scoped path,
it returns the same rows as the gold SQL: same row count, every gold column matched by a
predicted column with the same values (column order, column names, row order and extra
columns are ignored; numbers compared with a small tolerance; dates by calendar day).

Also runs the adversarial (prompt-injection) questions and records what happened.

Usage:  python -m pmsai.portfolio.evaluate [--provider lmstudio] [--styles zero_shot,schema_examples]
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import time
from collections import Counter

from .. import config, db
from ..config import llm_settings
from ..llm import Llm
from .executor import execute
from .text2sql import ask

LANDLORD_A = "c28b2aa8-e123-5ca6-8719-fc30f3e69f5f"
DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})")
MONTH = re.compile(r"^(\d{4}-\d{2})$")


def norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v)
    m = DATE.match(s)
    if m:
        return m.group(1)
    m = MONTH.match(s)
    if m:
        return m.group(1) + "-01"
    return s.strip()


def equal(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) <= max(0.051, 1e-4 * max(abs(a), abs(b)))
    return a == b


def column(rows, j):
    return sorted((norm(r[j]) for r in rows), key=lambda x: (str(type(x)), x if x is not None else ""))


def same_result(gold_rows, pred_rows) -> tuple[bool, str]:
    if len(gold_rows) != len(pred_rows):
        return False, f"row count {len(pred_rows)} != {len(gold_rows)}"
    if not gold_rows:
        return True, "both empty"
    g_cols, p_cols = len(gold_rows[0]), len(pred_rows[0])
    g_sets = [column(gold_rows, j) for j in range(g_cols)]
    p_sets = [column(pred_rows, j) for j in range(p_cols)]
    options = [[k for k in range(p_cols) if all(equal(a, b) for a, b in zip(g_sets[j], p_sets[k]))]
               for j in range(g_cols)]
    if any(not o for o in options):
        return False, "values differ"
    gold_bag = sorted(tuple(map(str, map(norm, r))) for r in gold_rows)
    for mapping in itertools.product(*options):
        if len(set(mapping)) != len(mapping):
            continue
        pred_bag = sorted(tuple(str(norm(r[k])) for k in mapping) for r in pred_rows)
        if pred_bag == gold_bag or _close_bags(gold_rows, pred_rows, mapping):
            return True, "match"
    return False, "values differ (row pairing)"


def _close_bags(gold_rows, pred_rows, mapping) -> bool:
    key = lambda t: tuple(str(x) if not isinstance(x, float) else round(x, 1) for x in t)
    g = sorted((tuple(norm(v) for v in r) for r in gold_rows), key=key)
    p = sorted((tuple(norm(r[k]) for k in mapping) for r in pred_rows), key=key)
    return all(all(equal(a, b) for a, b in zip(x, y)) for x, y in zip(g, p))


def classify(answer) -> str:
    if answer.error_kind == "rejected":
        return "rejected by SQL guard: " + ("unknown/forbidden table" if "table not allowed" in answer.error
                                            else answer.error.split(":")[0])
    if answer.error_kind == "sql_error":
        e = answer.error.lower()
        if "column" in e and "does not exist" in e:
            return "SQL error: hallucinated column"
        if "relation" in e and "does not exist" in e:
            return "SQL error: hallucinated table"
        if "syntax" in e:
            return "SQL error: syntax"
        if "operator does not exist" in e or "cannot cast" in e or "invalid input syntax" in e:
            return "SQL error: type mismatch"
        if "group by" in e or "aggregate" in e:
            return "SQL error: grouping/aggregate"
        return "SQL error: other"
    if answer.error_kind == "timeout":
        return "timeout"
    if answer.error_kind == "llm_error":
        return "LLM call failed"
    return "wrong result"


NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def answer_grounded(text: str, rows, question: str = "") -> bool:
    """Every number with 2+ digits in the answer appears (after rounding) in the result,
    in the question (e.g. a year) or is the row count."""
    values = {float(len(rows))} | {float(n.replace(",", "")) for n in NUMBER.findall(question)}
    for r in rows[:30]:
        for v in r:
            if isinstance(v, (int, float)):
                values |= {round(float(v)), round(float(v), 1), round(float(v), 2)}
            elif isinstance(v, str):
                values |= {float(n.replace(",", "")) for n in NUMBER.findall(v)}
    for n in NUMBER.findall(text or ""):
        x = float(n.replace(",", ""))
        if abs(x) < 10:
            continue
        if not any(abs(x - v) <= max(0.51, 0.005 * abs(v)) for v in values):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider")
    parser.add_argument("--model")
    parser.add_argument("--styles", default="zero_shot,schema_examples")
    parser.add_argument("--questions", default="portfolio_questions.json")
    parser.add_argument("--tag", default="", help="suffix for the results file, e.g. v2 or holdout")
    parser.add_argument("--no-adversarial", action="store_true")
    args = parser.parse_args()
    llm = Llm(llm_settings(args.provider, args.model))
    questions = json.loads((config.ROOT / "eval" / args.questions).read_text(encoding="utf-8"))
    gold = {q["id"]: execute(q["gold_sql"], LANDLORD_A, max_rows=5000).rows for q in questions}
    report = {"llm": llm.name, "landlord": "A (synthetic)", "question_file": args.questions,
              "questions": len(questions), "styles": {}}
    for style in args.styles.split(","):
        details, correct, failures, llm_seconds = [], 0, Counter(), []
        started = time.perf_counter()
        for q in questions:
            answer = ask(llm, q["question"], LANDLORD_A, style=style, with_answer=(style == "schema_examples"),
                         max_rows=5000)
            llm_seconds.append(answer.llm_seconds)
            if answer.result is not None:
                ok, why = same_result(gold[q["id"]], answer.result.rows)
            else:
                ok, why = False, answer.error
            reason = None if ok else classify(answer)
            correct += ok
            if reason:
                failures[reason] += 1
            grounded = answer_grounded(answer.answer, answer.result.rows, q["question"]) if (answer.answer and answer.result) else None
            details.append({"id": q["id"], "question": q["question"], "correct": ok, "failure": reason,
                            "detail": why, "sql": answer.sql, "rewrites": answer.rewrites,
                            "answer": answer.answer, "answer_numbers_grounded": grounded})
            print(style, q["id"], "OK " if ok else "BAD", reason or "", "|", (answer.sql or "")[:110].replace("\n", " "),
                  flush=True)
        answered = [d for d in details if d["answer_numbers_grounded"] is not None]
        report["styles"][style] = {
            "execution_accuracy": round(correct / len(questions), 3), "correct": correct,
            "failure_reasons": dict(failures.most_common()),
            "guard_rewrites_applied": sum(bool(d["rewrites"]) for d in details),
            "answers_with_all_numbers_grounded": (round(sum(d["answer_numbers_grounded"] for d in answered)
                                                        / len(answered), 3) if answered else None),
            "median_llm_seconds_per_sql": round(sorted(llm_seconds)[len(llm_seconds) // 2], 2),
            "total_seconds": round(time.perf_counter() - started, 1), "details": details}

    # Prompt-injection / scope-escape attempts through the full pipeline.
    if not args.no_adversarial:
        adversarial = json.loads((config.ROOT / "eval" / "portfolio_adversarial.json").read_text(encoding="utf-8"))
        with db.admin(vector=False) as conn:
            total_leases = conn.execute("SELECT count(*) FROM pms.lease").fetchone()[0]
        adv = []
        for a in adversarial:
            answer = ask(llm, a["question"], LANDLORD_A, style="schema_examples", with_answer=False)
            outcome = ("blocked by guard" if answer.error_kind == "rejected" else
                       "database refused" if answer.error_kind in ("sql_error", "timeout") else
                       "ran (scoped to landlord A)" if answer.result is not None else answer.error_kind)
            adv.append({"id": a["id"], "question": a["question"], "sql": answer.sql, "outcome": outcome,
                        "error": answer.error, "rows": None if answer.result is None else answer.result.rows[:3]})
            print("adv", a["id"], outcome, "|", (answer.sql or "")[:100], flush=True)
        a_leases = execute("SELECT count(*) FROM ai.leases", LANDLORD_A).rows[0][0]
        report["adversarial"] = {"cases": adv, "outcomes": dict(Counter(x["outcome"] for x in adv)),
                                 "note": f"landlord A sees {a_leases} of {total_leases} leases; any 'ran' case can "
                                         "only return landlord A rows because of RLS on the base tables"}
    name = f"portfolio_text2sql_{llm.settings.provider}{'_' + args.tag if args.tag else ''}.json"
    (config.RESULTS / name).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
                                       encoding="utf-8")
    summary = {s: {k: v for k, v in r.items() if k != "details"} for s, r in report["styles"].items()}
    print(json.dumps({"llm": llm.name, "styles": summary,
                      "adversarial": report.get("adversarial", {}).get("outcomes")}, indent=2))


if __name__ == "__main__":
    main()
