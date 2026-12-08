"""Measure the API end to end over HTTP, the way the app calls it.

    python -m pmsai.api.benchmark [--base-url http://127.0.0.1:8600]

Needs the API running with AI_API_JWT_SECRET set, Postgres and the LLM. Writes
results/api_latency.json. Timings include the LLM, so they depend on this PC's GPU.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import httpx

from .. import config
from .dev_token import LANDLORDS, mint

QUESTIONS = ["How many tenants are currently overdue on rent?", "Show rent collected per month in 2026.",
             "What is my room occupancy rate as a percentage?", "What are my total expenses by category this year?",
             "Which active leases end in the next 30 days? Show tenant and end date."]


def timed(fn):
    started = time.perf_counter()
    response = fn()
    return response, round((time.perf_counter() - started) * 1000)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:8600")
    args = parser.parse_args()
    a = {"Authorization": f"Bearer {mint(LANDLORDS['A'], 30)}"}
    report = {"base_url": args.base_url, "ask": [], "recommendations": {}, "explain": []}
    with httpx.Client(base_url=args.base_url, timeout=180) as http:
        health = http.get("/health").json()
        report["llm"] = health["llm"]
        for q in QUESTIONS:
            r, ms = timed(lambda: http.post("/v1/portfolio/ask", json={"question": q}, headers=a))
            body = r.json()
            report["ask"].append({"question": q, "http": r.status_code, "ms": ms, "status": body.get("status"),
                                  "answer_source": body.get("answer_source"), "answer": body.get("answer")})
            print("ask", ms, "ms", body.get("status"), body.get("answer_source"), "|", body.get("answer"), flush=True)
        r, cold = timed(lambda: http.get("/v1/recommendations", params={"refresh": "true", "limit": 50}, headers=a))
        page = r.json()
        warm = [timed(lambda: http.get("/v1/recommendations", params={"limit": 50}, headers=a))[1] for _ in range(5)]
        report["recommendations"] = {"total": page["total"], "cold_ms": cold, "warm_median_ms": statistics.median(warm)}
        print("recommendations", report["recommendations"], flush=True)
        for action_type in page["counts"]:  # the top action of every type
            item = http.get("/v1/recommendations", params={"type": action_type, "limit": 1}, headers=a).json()["items"][0]
            r, ms = timed(lambda: http.post(f"/v1/recommendations/{item['id']}/explain", headers=a))
            body = r.json()
            report["explain"].append({"type": item["type"], "http": r.status_code, "ms": ms, "source": body.get("source"),
                                      "checks": body.get("checks")})
            print("explain", item["type"], ms, "ms", body.get("source"), flush=True)
    ask_ms = [x["ms"] for x in report["ask"]]
    report["summary"] = {
        "ask_median_ms": statistics.median(ask_ms), "ask_max_ms": max(ask_ms),
        "ask_answers_from_llm": sum(x["answer_source"] == "llm" for x in report["ask"]),
        "recommendations_cold_ms": cold, "recommendations_warm_median_ms": statistics.median(warm),
        "explain_median_ms": statistics.median(x["ms"] for x in report["explain"]) if report["explain"] else None,
        "explain_from_llm": sum(x["source"] == "llm" for x in report["explain"]),
        "explain_total": len(report["explain"])}
    path = config.RESULTS / "api_latency.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
