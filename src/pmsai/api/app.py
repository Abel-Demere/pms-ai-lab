"""HTTP API for BaleBeyt: Ask your portfolio (guarded text-to-SQL) and next-best actions.

Run:   .venv\\Scripts\\uvicorn pmsai.api.app:app --port 8600
Docs:  http://localhost:8600/docs   (OpenAPI schema at /openapi.json)

Every protected endpoint takes `Authorization: Bearer <token>`; the landlord comes from the
verified token (see auth.py) and every query runs as the read-only role with row-level security
scoped to that landlord. Request bodies reject unknown fields, so a client cannot pass a landlord id.

LLM calls are limited per landlord (AI_API_LLM_CALLS_PER_MINUTE) and across the server
(AI_API_LLM_CONCURRENCY), because one local GPU serves everyone. Draft messages are returned as
text for the landlord to edit; this API has no way to send anything.

The Airbnb listings part of the lab is not exposed here: it is public sample data, not BaleBeyt's.
"""
from __future__ import annotations

import hashlib
import logging
import threading
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal

import numpy as np
import psycopg
from fastapi import Depends, FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

from .. import config
from ..actions import candidates
from ..actions.explain import explain as explain_action
from ..llm import Llm
from ..portfolio.text2sql import ask as ask_portfolio
from .auth import Caller, auth_method, caller

log = logging.getLogger("pmsai.api")

app = FastAPI(
    title="pms-ai-lab API",
    version="0.1.0",
    description="Ask your portfolio and next-best actions for BaleBeyt landlords. All data is scoped to the "
                "landlord in the bearer token. Draft messages are never sent by this API.",
)

_cors = [o.strip() for o in (config.env("AI_API_CORS_ORIGINS", "") or "").split(",") if o.strip()]
if _cors:  # only needed for a browser client (Flutter web); mobile and desktop apps ignore CORS
    app.add_middleware(CORSMiddleware, allow_origins=_cors, allow_methods=["GET", "POST"],
                       allow_headers=["Authorization", "Content-Type"])


@app.middleware("http")
async def request_log(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - started) * 1000
    response.headers["X-Request-ID"] = request_id
    # Questions and tokens are not logged; only what is needed to trace a slow or failed call.
    log.info("%s %s %s %d %.0fms", request_id, request.method, request.url.path, response.status_code, ms)
    return response


# --------------------------------------------------------------------------- LLM access and limits
_llm: Llm | None = None
_llm_lock = threading.Lock()


def get_llm() -> Llm:
    global _llm
    with _llm_lock:
        if _llm is None:
            _llm = Llm()
    return _llm


class RateLimiter:
    """Sliding one-minute window per landlord, in memory (one server process)."""

    def __init__(self, per_minute: int):
        self.per_minute = per_minute
        self.calls: dict[str, deque] = {}
        self.lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self.lock:
            calls = self.calls.setdefault(key, deque())
            while calls and now - calls[0] >= 60:
                calls.popleft()
            if len(calls) >= self.per_minute:
                retry = int(60 - (now - calls[0])) + 1
                raise HTTPException(429, "Too many AI requests; try again shortly",
                                    headers={"Retry-After": str(retry)})
            calls.append(now)


limiter = RateLimiter(int(config.env("AI_API_LLM_CALLS_PER_MINUTE", "20")))
_llm_slots = threading.BoundedSemaphore(int(config.env("AI_API_LLM_CONCURRENCY", "2")))
LLM_WAIT_SECONDS = float(config.env("AI_API_LLM_WAIT_SECONDS", "30"))


@contextmanager
def llm_slot(who: Caller):
    limiter.check(who.landlord_id)
    if not _llm_slots.acquire(timeout=LLM_WAIT_SECONDS):
        raise HTTPException(503, "The AI model is busy; try again shortly", headers={"Retry-After": "10"})
    try:
        yield
    finally:
        _llm_slots.release()


def jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return value


# --------------------------------------------------------------------------- health
class Health(BaseModel):
    status: Literal["ok", "degraded"]
    database: bool
    auth: str
    llm: str


@app.get("/health", response_model=Health, tags=["meta"])
def health() -> Health:
    try:
        with psycopg.connect(config.READONLY_DATABASE_URL, connect_timeout=2):
            database = True
    except Exception:
        database = False
    method = auth_method()
    ok = database and method != "not configured"
    return Health(status="ok" if ok else "degraded", database=database, auth=method, llm=get_llm().name)


# --------------------------------------------------------------------------- Ask your portfolio
class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=500, examples=["How many tenants are overdue on rent?"])
    prompt_style: Literal["schema_examples", "zero_shot"] = "schema_examples"
    max_rows: int = Field(200, ge=1, le=200)


class AskResponse(BaseModel):
    status: Literal["ok", "rejected", "sql_error", "timeout"] = Field(
        description="ok: answered; rejected: the SQL guard refused the generated query; "
                    "sql_error / timeout: the query failed or ran too long")
    answer: str | None = None
    answer_source: Literal["llm", "readout"] | None = Field(
        None, description="readout when the model's wording contained a number not in the result; the answer "
                          "is then a plain readout of the rows")
    sql: str | None = Field(None, description="The SQL that ran (after guard rewrites), shown so it can be checked")
    columns: list[str] = []
    rows: list[list[Any]] = []
    truncated: bool = False
    guard_rewrites: list[str] = []
    error: str | None = None
    llm_seconds: float = 0.0


@app.post("/v1/portfolio/ask", response_model=AskResponse, tags=["portfolio"])
def ask(body: AskRequest, who: Caller = Depends(caller), llm: Llm = Depends(get_llm)) -> AskResponse:
    with llm_slot(who):
        out = ask_portfolio(llm, body.question, who.landlord_id, style=body.prompt_style, max_rows=body.max_rows)
    if out.error_kind == "llm_error":
        raise HTTPException(503, "The AI model is unavailable; try again later")
    result = out.result
    return AskResponse(status=out.error_kind or "ok", answer=out.answer, answer_source=out.answer_source,
                       sql=result.sql if result else out.sql,
                       columns=result.columns if result else [],
                       rows=jsonable([list(r) for r in result.rows]) if result else [],
                       truncated=result.truncated if result else False,
                       guard_rewrites=out.rewrites, error=out.error, llm_seconds=round(out.llm_seconds, 2))


# --------------------------------------------------------------------------- next-best actions
def action_id(a: candidates.Action) -> str:
    """Stable id from the action type and the record ids behind it (plus the due date for reminders)."""
    keys = sorted((k, str(v)) for k, v in a.facts.items() if k.endswith("_id") or k == "due_date")
    raw = a.action_type + "|" + "|".join(f"{k}={v}" for k, v in keys)
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


@dataclass
class _Entry:
    monotonic: float
    computed_at: datetime
    actions: list[candidates.Action]
    by_id: dict[str, candidates.Action]


class ActionCache:
    """Candidates take a few seconds per landlord (seven SQL rules plus the model), so the list is
    computed once and reused for AI_API_ACTIONS_TTL_SECONDS. A per-landlord lock stops concurrent
    requests from computing the same list twice."""

    def __init__(self, ttl_seconds: int):
        self.ttl = ttl_seconds
        self.entries: dict[str, _Entry] = {}
        self.locks: dict[str, threading.Lock] = {}
        self.guard = threading.Lock()

    def get(self, landlord: str, refresh: bool = False) -> tuple[_Entry, bool]:
        with self.guard:
            lock = self.locks.setdefault(landlord, threading.Lock())
        with lock:
            entry = self.entries.get(landlord)
            if entry and not refresh and time.monotonic() - entry.monotonic < self.ttl:
                return entry, True
            actions = candidates.recommend(landlord)
            entry = _Entry(time.monotonic(), datetime.now(timezone.utc), actions,
                           {action_id(a): a for a in actions})
            self.entries[landlord] = entry
            return entry, False


actions_cache = ActionCache(int(config.env("AI_API_ACTIONS_TTL_SECONDS", "300")))
ActionType = Literal[tuple(candidates.TYPE_LABEL)]  # type: ignore[valid-type]


class ActionOut(BaseModel):
    id: str
    type: ActionType
    label: str
    subject: str
    rule: str
    priority: float
    urgency: float
    impact_etb: float
    facts: dict[str, Any]
    model: dict[str, Any] = Field(description="Late-payment model output and reason codes (reminders only)")


class ActionsPage(BaseModel):
    total: int
    counts: dict[str, int]
    items: list[ActionOut]
    computed_at: datetime
    cached: bool


def _out(a: candidates.Action) -> ActionOut:
    return ActionOut(id=action_id(a), type=a.action_type, label=a.label, subject=a.subject,
                     rule=candidates.RULES[a.action_type], priority=a.priority, urgency=round(a.urgency, 3),
                     impact_etb=round(float(a.impact_etb), 2), facts=jsonable(a.facts), model=jsonable(a.model))


@app.get("/v1/recommendations", response_model=ActionsPage, tags=["recommendations"])
def recommendations(types: list[ActionType] | None = Query(None, alias="type"),
                    limit: int = Query(50, ge=1, le=200), offset: int = Query(0, ge=0),
                    refresh: bool = False, who: Caller = Depends(caller)) -> ActionsPage:
    if refresh:
        limiter.check(who.landlord_id)  # a refresh recomputes every rule, so it counts against the limit
    entry, cached = actions_cache.get(who.landlord_id, refresh=refresh)
    chosen = [a for a in entry.actions if not types or a.action_type in types]
    counts: dict[str, int] = {}
    for a in entry.actions:
        counts[a.action_type] = counts.get(a.action_type, 0) + 1
    return ActionsPage(total=len(chosen), counts=counts, items=[_out(a) for a in chosen[offset:offset + limit]],
                       computed_at=entry.computed_at, cached=cached)


class Explanation(BaseModel):
    action_id: str
    reason: str
    message: str | None = Field(None, description="Editable draft for the landlord; never sent by this API")
    source: Literal["llm", "template"] = Field(
        description="template when the model was unavailable or its text failed the grounding checks")
    cited_fields: list[str]
    checks: dict[str, Any]
    sent: Literal[False] = False


@app.post("/v1/recommendations/{action_id}/explain", response_model=Explanation, tags=["recommendations"])
def explain(action_id: str = Path(pattern="^[0-9a-f]{16}$"), who: Caller = Depends(caller),
            llm: Llm = Depends(get_llm)) -> Explanation:
    entry, _ = actions_cache.get(who.landlord_id)
    action = entry.by_id.get(action_id)
    if action is None:  # also what another landlord's id looks like: nothing is revealed about it
        raise HTTPException(404, "No such action for this landlord; refresh the list")
    with llm_slot(who):
        out = explain_action(llm, action)
    shown = out.get("fallback") or out
    checks = dict(out.get("checks", {}))
    if out.get("llm_error"):
        checks["llm_error"] = "model unavailable"
    return Explanation(action_id=action_id, reason=shown["reason"], message=shown.get("message"),
                       source=shown["source"], cited_fields=out.get("cited_fields", []), checks=jsonable(checks))
