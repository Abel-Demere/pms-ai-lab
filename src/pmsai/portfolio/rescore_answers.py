"""Re-score plain-language answers with the strict number check, and measure the answer fix.

The first check skipped numbers below 10 and always accepted the row count, so a single-row
result of 120 answered as "1 tenant" (the row count) passed. This script:
1. re-runs the saved SQL of each earlier evaluation (same landlord, same fixed as-of date, so the
   rows are the ones the model saw) and applies the strict check to the saved answers;
2. phrases the same results again with the current answer prompt (row shown as a named value,
   "row_count" explained) and records how often the model's wording passes the strict check;
   when it fails, the app shows a deterministic readout instead.
SQL generation is not repeated, so only the answer step is measured.

Usage:  python -m pmsai.portfolio.rescore_answers
"""
from __future__ import annotations

import json
import time

from .. import config
from ..llm import Llm
from .evaluate import LANDLORD_A
from .executor import execute
from .text2sql import Answer, phrase_answer, unsupported_numbers

RUNS = {"v1": "portfolio_text2sql_lmstudio_v1.json", "v2": "portfolio_text2sql_lmstudio_v2.json",
        "holdout": "portfolio_text2sql_lmstudio_holdout.json"}
STYLE = "schema_examples"  # answers were only phrased for this prompt style


def main():
    llm = Llm()
    report = {"llm": llm.name, "style": STYLE, "runs": {}}
    for tag, name in RUNS.items():
        saved = json.loads((config.RESULTS / name).read_text(encoding="utf-8"))["styles"][STYLE]["details"]
        rows_out = []
        for d in saved:
            if not d.get("answer") or not d.get("sql"):
                continue
            try:
                result = execute(d["sql"], LANDLORD_A, max_rows=5000)
            except Exception:
                continue  # the saved SQL failed at the time too; no answer was phrased from rows
            old_bad = unsupported_numbers(d["answer"], result.rows, d["question"], result.truncated)
            entry = {"id": d["id"], "question": d["question"], "saved_answer": d["answer"],
                     "saved_lenient_grounded": d.get("answer_numbers_grounded"), "saved_strict_bad": old_bad}
            if tag != "v1":  # v1 was the earlier SQL prompt; re-phrasing its results adds nothing
                out = Answer(d["question"], sql=d["sql"], result=result)
                started = time.perf_counter()
                phrase_answer(llm, d["question"], out)
                entry.update(new_answer=out.answer, new_source=out.answer_source,
                             new_bad=out.unsupported_numbers, seconds=round(time.perf_counter() - started, 2))
            rows_out.append(entry)
            print(tag, d["id"], "saved", "ok " if not old_bad else f"BAD {old_bad}",
                  "| new", entry.get("new_source", "-"), entry.get("new_bad", ""), flush=True)
        n = len(rows_out)
        summary = {
            "answers": n,
            "saved_lenient_check": round(sum(bool(e["saved_lenient_grounded"]) for e in rows_out) / n, 3),
            "saved_strict_check": round(sum(not e["saved_strict_bad"] for e in rows_out) / n, 3),
        }
        if tag != "v1":
            summary["new_prompt_strict_check"] = round(sum(e["new_source"] == "llm" for e in rows_out) / n, 3)
            summary["new_prompt_readout_fallbacks"] = sum(e["new_source"] == "readout" for e in rows_out)
        report["runs"][tag] = {"summary": summary, "details": rows_out}
        print(tag, summary, flush=True)
    path = config.RESULTS / "portfolio_answer_grounding_strict.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
