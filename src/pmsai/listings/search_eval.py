"""Evaluate natural-language listing search on hand-labelled queries.

Measures: filter-extraction accuracy per field and per query, the share of returned
listings that satisfy the GOLD constraints (end-to-end correctness), explanation
grounding (every number in an explanation must exist in that listing's facts) and latency.

Usage:  python -m pmsai.listings.search_eval [--provider lmstudio]
"""
from __future__ import annotations

import argparse
import json
import re
import time

from .. import config
from ..config import llm_settings
from ..llm import Llm
from . import search

FIELDS = ["neighbourhood", "room_type", "max_price_eur", "min_price_eur", "min_guests", "min_bedrooms", "amenities"]


def same(field, got, want):
    if field == "amenities":
        norm = lambda xs: {re.sub(r"[^a-z ]", "", a.lower()).strip() for a in (xs or [])}
        g, w = norm(got), norm(want)
        # "fast wifi" -> "wifi" style variants count as the same requirement
        return all(any(x in y or y in x for y in g) for x in w) and all(any(x in y or y in x for y in w) for x in g)
    if isinstance(want, (int, float)) and got is not None:
        return abs(float(got) - float(want)) < 1e-6
    return got == want


def satisfies(row, gold) -> bool:
    if gold.get("neighbourhood") and row["neighbourhood"] != gold["neighbourhood"]:
        return False
    if gold.get("room_type") and row["room_type"] != gold["room_type"]:
        return False
    price = None if row["price_eur"] is None else float(row["price_eur"])
    if gold.get("max_price_eur") and (price is None or price > gold["max_price_eur"]):
        return False
    if gold.get("min_price_eur") and (price is None or price < gold["min_price_eur"]):
        return False
    if gold.get("min_guests") and (row["accommodates"] or 0) < gold["min_guests"]:
        return False
    if gold.get("min_bedrooms") and float(row["bedrooms"] or 0) < gold["min_bedrooms"]:
        return False
    for amenity in gold.get("amenities", []):
        pattern = search.py_pattern(amenity)
        if not any(pattern.search(a) for a in row["amenities"]):
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider")
    parser.add_argument("--model")
    args = parser.parse_args()
    llm = Llm(llm_settings(args.provider, args.model))
    cases = json.loads((config.ROOT / "eval" / "listing_search_queries.json").read_text(encoding="utf-8"))
    field_hits = {f: 0 for f in FIELDS}
    exact, sat, total_rows, grounded, explained, latencies, details = 0, 0, 0, 0, 0, [], []
    for case in cases:
        started = time.perf_counter()
        out = search.run(case["query"], llm)
        latencies.append(time.perf_counter() - started)
        got, gold = out["filters"], {**{f: None for f in FIELDS}, "amenities": [], **case["gold"]}
        ok_fields = {}
        for f in FIELDS:
            ok = same(f, got.get(f), gold.get(f)) or any(same(f, got.get(f), alt)
                                                         for alt in case.get("also_ok", {}).get(f, []))
            ok_fields[f] = ok
            field_hits[f] += ok
        exact += all(ok_fields.values())
        rows_ok = sum(satisfies(r, gold) for r in out["results"])
        sat += rows_ok
        total_rows += len(out["results"])
        grounded += sum(e["grounded"] for e in out["explanations"])
        explained += len(out["explanations"])
        details.append({"query": case["query"], "parsed": got, "wrong_fields": [f for f, v in ok_fields.items() if not v],
                        "results": len(out["results"]), "results_meeting_gold_constraints": rows_ok,
                        "ungrounded": [e for e in out["explanations"] if not e["grounded"]],
                        "warnings": out["warnings"], "seconds": round(latencies[-1], 2),
                        "top3": [r["name"] for r in out["results"][:3]],
                        "sample_explanation": out["explanations"][0]["explanation"] if out["explanations"] else None})
        print(json.dumps(details[-1], ensure_ascii=False, default=str)[:400], flush=True)
    n = len(cases)
    report = {"llm": llm.name, "queries": n,
              "filter_field_accuracy": {f: round(v / n, 3) for f, v in field_hits.items()},
              "queries_with_all_filters_correct": round(exact / n, 3),
              "results_meeting_gold_constraints": round(sat / max(total_rows, 1), 3),
              "results_returned": total_rows,
              "explanations_fully_grounded": round(grounded / max(explained, 1), 3),
              "median_seconds_per_query": round(sorted(latencies)[n // 2], 2), "details": details}
    name = f"listings_search_eval_{llm.settings.provider}.json"
    (config.RESULTS / name).write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n",
                                       encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2))


if __name__ == "__main__":
    main()
