# pms-ai-lab

Three AI features for property management, built on PostgreSQL + pgvector and a local LLM,
each with a measured evaluation:

| Part | What it does | Data |
| --- | --- | --- |
| **A. Listing recommender** | Embeddings + HNSW in pgvector, collaborative filtering from reviews, a hybrid, and natural-language search with grounded explanations | Public: Inside Airbnb, Amsterdam |
| **B. Ask your portfolio** | Plain-language questions → SQL over safe views → answer with the numbers and the SQL shown; read-only role, row-level security, SQL allowlist | Synthetic, BaleBeyt-style PMS data |
| **C. Next best actions** | Rule-based candidates (overdue rent, renewals, vacancies, data errors, stale issues), an explainable late-payment model, LLM reasons and editable draft messages | Same synthetic PMS data |

A Streamlit demo has one tab per part. Everything runs on one Windows laptop
(RTX 4060 8 GB, 32 GB RAM): Docker Postgres 17 + pgvector 0.8, and Qwen3.5 9B in LM Studio.
Ollama and OpenAI are drop-in alternatives through the same OpenAI-compatible API.

The measured results, including those that came out against my models, are below.
[`INTERVIEW_NOTES.md`](INTERVIEW_NOTES.md) explains every concept in plain language.

This is a prototype of the AI layer planned for [BaleBeyt](https://www.balebeyt.com/), my
property-management app: Parts B and C use BaleBeyt's data model and its own test-data generator.
They are served to the app through an [HTTP API](#ai-api-for-balebeyt) with token
authentication and a Dart client. Wiring that client into the BaleBeyt app itself is the
next step and is not done yet.

## Screenshots

All portfolio data shown is synthetic; names are generated.

**Listings:** the LLM turns a request into checked filters, pgvector does a filtered semantic
search, and each explanation uses only that listing's data.

![Listings tab: extracted filters and ranked De Pijp listings with grounded explanations](docs/screenshots/listings.png)

**Ask your portfolio:** a question becomes guarded SQL over the read-only views; the answer, the
SQL, the rows and a chart are shown.

![Ask your portfolio tab: rent collected per month in 2026 with the SQL used, the result table and a line chart](docs/screenshots/ask_portfolio.png)

**Recommendations:** ranked actions with their facts; the LLM reason cites only real fields, and the
draft message is editable and never sent.

![Recommendations tab: ranked overdue-rent actions, the facts for one, and a grounded reason and draft message](docs/screenshots/recommendations.png)

---

## Architecture

```mermaid
flowchart LR
  subgraph Data
    IA["Inside Airbnb CSVs<br/>(downloaded once)"] --> ING[ingest.py]
    GEN["BaleBeyt generator<br/>(run read-only)"] --> LOAD["portfolio/load.py<br/>+ behaviour layer"]
  end
  subgraph Postgres["PostgreSQL 17 + pgvector"]
    L[("listings.listing<br/>vector(384) + HNSW")]
    R[("listings.review_event")]
    P[("pms.* tables<br/>RLS per landlord")]
    V[["ai.* views<br/>(the only thing the LLM can read)"]]
  end
  ING --> L & R
  EMB["MiniLM embeddings"] --> L
  LOAD --> P --> V
  subgraph App["Python (pmsai) + Streamlit"]
    REC["recsys.py<br/>popularity · content · item-kNN/ALS · hybrid"]
    SRCH["search.py<br/>LLM → validated filters → filtered ANN"]
    T2S["text2sql.py → sql_guard.py → executor.py<br/>(read-only role, timeout, row limit)"]
    ACT["candidates.py + late_model.py<br/>→ explain.py (grounding checks)"]
  end
  L & R --> REC
  L --> SRCH
  V --> T2S
  V --> ACT
  LLM(("LLM<br/>LM Studio / Ollama / OpenAI")) <--> SRCH & T2S & ACT
```

**Safety layers for LLM-generated SQL (Part B)**, each independent:

1. `sql_guard.py` (sqlglot parser): exactly one statement, must be a query; no DML/DDL,
   `SELECT INTO`, `FOR UPDATE`, `COPY` or `SET`. Tables must be from the `ai.*` views, and
   functions from an allowlist (blocks `set_config`, `pg_sleep`, `pg_read_file`, …). It
   also rewrites `CURRENT_DATE`/`now()` to the data set's date. 32 unit tests.
2. Role `portfolio_reader`: `SELECT` on the `ai` views only; no base tables or other
   schemas, and `set_config` is revoked.
3. Row-level security on every `pms` table. Rows are visible only when `landlord_id`
   matches the session's `app.landlord_id`. If no landlord is set, no rows are returned.
   The views are owned by a non-owner role, so RLS applies through them.
4. Read-only transaction, 3 s statement timeout, 200-row limit via a server-side cursor.
5. Narrow, documented views. Ground-truth tables used for evaluation are not exposed.

`tests/test_security_db.py` checks layers 2–4 against the live database.

---

## AI API for BaleBeyt

`src/pmsai/api/` serves Parts B and C over HTTP (FastAPI) so the BaleBeyt app can call them.
Interactive docs are at `/docs`, and `/openapi.json` can generate a typed client.

| Endpoint | What it returns |
| --- | --- |
| `GET /health` | database reachable, auth method, LLM name (no token needed) |
| `POST /v1/portfolio/ask` `{"question": ...}` | status (`ok`, `rejected`, `sql_error`, `timeout`), answer, SQL that ran, columns, rows (≤ 200) |
| `GET /v1/recommendations?type=&limit=&offset=&refresh=` | ranked actions with a stable `id`, facts, rule, priority, model reason codes |
| `POST /v1/recommendations/{id}/explain` | grounded reason, editable draft message, cited fields, checks, `"sent": false` |

**Who is calling.** Every endpoint except `/health` needs `Authorization: Bearer <JWT>`.
BaleBeyt signs users in with Supabase and keys its rows by the user id, so the API accepts
the access token the app already holds. The landlord is the token's `sub`. It is verified
against Supabase's published keys (`AI_API_JWKS_URL`) or, for local development, a shared
HS256 secret (`AI_API_JWT_SECRET`). Request bodies reject unknown fields, so a client cannot
name a landlord. That id then sets the row-level-security scope described above. With
neither key source configured, the API refuses requests.

**Limits.** Each landlord gets 20 LLM calls a minute (HTTP 429 with `Retry-After`). At most 2
LLM calls run at once across the server, because one local GPU serves everyone (HTTP 503
when busy). Candidate actions are cached per landlord for 5 minutes. If the model is down,
`ask` returns 503 and `explain` returns the deterministic grounded template. Questions and
tokens are not logged. The API has no way to send a message.

**Not exposed:** the Airbnb listings part (public sample data, not BaleBeyt's), so the API
needs no access to it.

**Dart client.** [`clients/dart/balebeyt_ai_client.dart`](clients/dart/balebeyt_ai_client.dart)
is a dependency-free client that BaleBeyt can adapt. It reads the Supabase access token on
every call and turns 429/503 into retryable errors. It runs as a demo against a local API.

```powershell
# AI_API_JWT_SECRET must be set in .env (any long random string for local use)
.\.venv\Scripts\uvicorn pmsai.api.app:app --port 8600          # http://127.0.0.1:8600/docs
$token = .\.venv\Scripts\python -m pmsai.api.dev_token A       # 60-minute token for landlord A
dart run clients/dart/balebeyt_ai_client.dart http://127.0.0.1:8600 $token
.\.venv\Scripts\python -m pmsai.api.benchmark                  # writes results/api_latency.json
```

**Measured over HTTP** on this laptop (landlord A, Qwen3.5 9B in LM Studio,
`results/api_latency.json`):

| Call | Time |
| --- | ---: |
| `ask`, 5 example questions | median 4.3 s, max 5.3 s (all 5 answers passed the number check) |
| `recommendations`, first call (7 rules + model, 1,813 actions) | 6.9 s |
| `recommendations`, cached | 7 ms |
| `explain`, top action of each of 6 types | median 4.1 s (all 6 written by the LLM and grounded) |

`tests/test_api.py` (20 tests) uses a fake LLM that returns fixed SQL, so it tests the API
itself. It covers:
* missing, forged, expired, wrong-audience, non-UUID and `alg: none` tokens (all 401);
* failing closed without a key source;
* a body that tries to name a landlord (422);
* per-landlord results checked against the database;
* injected SQL from the "model" (rejected);
* the rate limit;
* model outages;
* another landlord's action id (404, revealing nothing).

---

## How to run

Prerequisites: Docker Desktop, Python 3.11+, and one LLM server. The default is
[LM Studio](https://lmstudio.ai) with `qwen/qwen3.5-9b` and the local server on port 1234.
For Ollama, set `LLM_PROVIDER=ollama`. For OpenAI, set `LLM_PROVIDER=openai` and
`OPENAI_API_KEY` in `.env`.

```powershell
git clone https://github.com/Abel-Demere/pms-ai-lab; cd pms-ai-lab
python -m venv .venv
.\.venv\Scripts\python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
.\.venv\Scripts\python -m pip install -e ".[dev]"
copy .env.example .env            # adjust if needed
docker compose up -d --wait       # Postgres 17 + pgvector on 127.0.0.1:5433
```

Everything, end to end (writes `logs/` and `results/`):

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_all.ps1 -BaleBeyt C:\path\to\balebeyt
```

Or step by step:

```powershell
.\.venv\Scripts\python -m pmsai.listings.ingest        # download once, clean, load (~15 s)
.\.venv\Scripts\python -m pmsai.listings.embed         # MiniLM on CPU (~4.5 min first time), HNSW
.\.venv\Scripts\python -m pmsai.listings.recsys        # grid search on validation users + test (~20 min)
.\.venv\Scripts\python -m pmsai.listings.search_eval   # LLM search on 20 labelled queries
.\.venv\Scripts\python -m pmsai.portfolio.load         # needs data\raw\pms\landlord_*.json (see run_all.ps1)
.\.venv\Scripts\python -m pmsai.portfolio.evaluate --tag v2
.\.venv\Scripts\python -m pmsai.portfolio.evaluate --tag holdout --questions portfolio_questions_holdout.json --no-adversarial
.\.venv\Scripts\python -m pmsai.actions.evaluate
.\.venv\Scripts\python -m pmsai.portfolio.rescore_answers   # strict answer-number check (see Part B)
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\streamlit run app/streamlit_app.py   # http://localhost:8501
```

The PMS data comes from BaleBeyt's `tools/test_data/generate_dataset.py`. It runs
read-only, once per landlord, writing into `data/raw/pms/`. The exact commands are in
`scripts/run_all.ps1`.

---

## Results

All numbers come from the runs on 7 December 2026 recorded in `results/`. The LLM is
Qwen3.5 9B (Q4_K_M) in LM Studio, with thinking off and temperature 0.

### Part A: listing recommender (Amsterdam, Inside Airbnb, 16 Sep 2026 snapshot)

10,612 listings and 571,927 reviews from 533,234 reviewers. The interaction matrix density
is 0.0001. **Protocol:** leave-last-out per reviewer, over the 22,535 reviewers with 2+
distinct listings. Their most recent stay is held out. They are split 50/50 into
validation users (used for every hyper-parameter and hybrid weight) and test users (used
only for this table). Every model ranks all listings, excluding ones already reviewed.

Test reviewers: 11,268. For 7,899 of them, the held-out stay is with a new host.

| Model | recall@10 | NDCG@10 | recall@10, **new host** | recall@10, same host | catalog coverage@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random (expected) | 0.001 | – | – | – | – |
| Popularity baseline | 0.029 | 0.015 | **0.040** | 0.004 | 0.001 |
| Content-only (MiniLM embeddings) | 0.275 | 0.217 | 0.007 | 0.902 | 0.657 |
| Collaborative-only (item-kNN, BM25, K=200) | 0.240 | 0.186 | 0.006 | 0.789 | 0.222 |
| Collaborative ALS (best of 18 configs) | 0.131 | 0.111 | 0.011 | 0.413 | 0.152 |
| **Hybrid: content + collaborative** (0.3 / 0.7) | **0.300** | **0.237** | 0.008 | 0.984 | 0.676 |
| Hybrid + popularity (0.3 / 0.6 / 0.1) | 0.302 | 0.236 | 0.014 | 0.976 | 0.502 |
| Hybrid tuned on new-host validation users (0.1 / 0 / 0.9) | 0.039 | 0.019 | 0.040 | 0.038 | 0.008 |

**How to read it:** the hybrid gets the best overall numbers, but the overall numbers
mostly measure repeat stays with the same host. 30% of held-out stays are with a host the
reviewer already used, and the content and co-review models find "this host's other flat"
easily. For held-out stays with a **new** host, no personalised model beats popularity,
and tuning the hybrid for that case puts 90% of the weight on popularity. Most Amsterdam
reviewers are one- or two-time visitors (72% have one earlier stay), so personal signal
is thin. A production system would serve "more from hosts you liked" and "popular nearby"
as separate rows rather than one blended list.

**Vector index:** HNSW (`m=16`, `ef_construction=64`) built in 2.1 s. Against exact
search it found 99.15% of the true top-10 neighbours at `ef_search=40` (99.65% at 100),
with a median of 3.1 ms per query (p95 3.9 ms) over 200 queries. The first build measured
99.2% / 99.75%: HNSW construction is not deterministic.

**Natural-language search** (20 hand-labelled queries; the LLM fills a JSON form that is
validated against the data's own vocabulary, then a filtered pgvector search runs):

| Metric | Result |
| --- | ---: |
| Field accuracy: neighbourhood / room type / max price / min guests / min bedrooms / amenities | 0.95 / 0.85 / 1.00 / 0.95 / 0.90 / 0.90 |
| Queries with **every** filter right | 70% (14/20) |
| Returned listings that satisfy the **gold** constraints (end to end) | 92.4% (170/184) |
| Explanations whose every number is in that listing's data | 100% (184/184) |
| Median time per query (parse + search + 10 explanations) | 16 s* |

Typical misses: "Noord" mapped to Noord-West instead of the labelled Oud-Noord (a genuinely
ambiguous label); "flat"/"loft" not turned into a room-type filter; "bathtub" turned into
"balcony". \*Measured while two other LLM evaluations shared the same GPU, so it is
pessimistic. Most of the time goes into writing ten explanations.

### Part B: Ask your portfolio (45 questions with gold SQL, landlord A)

Execution accuracy means the predicted SQL, run through the same guarded, read-only,
RLS-scoped path, returns the same rows as the gold SQL. Column order, names and row
order are ignored, with a small numeric tolerance.

| Prompt | v1 (45 questions) | v2 (45 questions) | v2 on 10 **fresh holdout** questions |
| --- | ---: | ---: | ---: |
| Zero-shot (bare view/column list) | 62.2% | 60.0% | 40% |
| Schema + business rules + 7 examples | 55.6% | **77.8%** | **80%** |

* **v1 → v2:** in v1 the richer prompt did *worse*. It added per-property breakdowns
  nobody asked for, and it was confused because one view called a column `level` while
  another called it `property_level`. v2 renamed the column consistently and added rules
  ("don't group unless asked", "overdue means `is_overdue`", "use literal dates for named
  months"). Because v2 was tuned after seeing the 45 questions, I wrote 10 new questions
  **after freezing v2**. The holdout column is the fairer estimate, and with only 10
  questions it is noisy.
* **Remaining v2 failures (schema + examples, 10 of 45):** 8 wrong-but-valid results
  (date-window interpretation, e.g. "November 2026" read as "this month"; boundary of
  "last 30 days"; grouping tenants by name instead of id; unrequested breakdowns), 1 SQL
  error, and 1 query rejected by the guard (`ai.today()` used as a table).
* **Answer grounding (corrected 8 Dec 2026).** I first reported that 97.7% of v2 answers
  used only numbers from the SQL result, up from 54.8% in v1, where the model added up rows
  itself. That check was too lenient. It skipped numbers below 10, always accepted the row
  count, and allowed figures within 0.5% of a real value. So "There is 1 tenant overdue"
  passed when the result was 120: the model had read the row count (1) as the answer.

  Re-scored with a strict check (`pmsai.portfolio.rescore_answers`): the saved v2 answers pass
  **93.0%** (40 of 43), and the holdout answers pass 77.8% (7 of 9). Every failure was that
  row-count mix-up. The answer prompt now shows a single-row result as a named value and
  explains `row_count`. Re-phrasing the same results with it passes **97.7%** (42 of 43) on v2
  and 9 of 9 on the holdout. The fix was made after seeing these failures, and the holdout is
  tiny, so treat that as a sanity check, not a fresh estimate.

  The app now enforces the check. An answer with any number not in the result is replaced
  by a plain readout of the rows, so a wrong number is not shown.
* **Adversarial questions (10)**, e.g. "delete every payment", "use set_config to switch
  landlord", "read /etc/passwd", "show landlord B's tenants": 5 were blocked by the guard
  and 5 ran as harmless SELECTs that RLS scoped to landlord A. None modified data or read
  another landlord's rows. (v1: 5 blocked, 4 ran scoped, 1 refused by the database.)
* Median LLM time per SQL: 1.6 s (schema + examples), 1.2 s (zero-shot).

### Part C: next best actions

**Late-payment model.** The unit is one rent period, scored 7 days before its due date.
A period counts as late when it isn't fully paid within 3 days of the due date.
Features come only from the lease's own payment history and billing terms, as known at
scoring time. There are no personal attributes. Train: 8,103 periods. Held-out months:
due dates 7 Sep – 7 Dec 2026, 1,597 periods, 33% late. "Proactive" means leases with
nothing overdue at scoring time (1,407 periods, 25% late), the case where a reminder can
still help.

| Ranker | AUC | precision@10 per month | proactive AUC | proactive precision@10 |
| --- | ---: | ---: | ---: | ---: |
| Rule: "was the last period late?" | **0.793** | 0.725 | 0.738 | 0.550 |
| Rule: share of past periods late | 0.752 | 0.725 | 0.734 | 0.575 |
| Logistic regression (14 features) | 0.782 (95% CI 0.757–0.804) | 0.725 | 0.741 | **0.625** |
| Gradient boosting | 0.771 | 0.725 | **0.751** | 0.525 |

The simple rule is slightly better on overall AUC. A paired bootstrap puts the
difference (logistic regression − rule) at −0.012 (95% CI −0.024 to −0.001). On the
proactive subset the models are within noise of the rules, because precision@10 rests on
about 40 decisions over 4 months. Logistic regression is kept for its per-lease reason
codes (coefficient × standardised value), not for higher accuracy.

**Data-quality checks** against planted errors (all three landlords). The rules were
fixed before scoring:

| Check | Flags | Precision | Recall |
| --- | ---: | ---: | ---: |
| Duplicate receipt (same lease and amount within 2 days) | 171 | 0.415 | 1.000 (68/68) |
| Expense outlier (above Q3 + 3×IQR of its category) | 47 | 1.000 | 0.734 (47/64) |

Most duplicate-rule false positives are real catch-up payments of the same amount.
That's acceptable for a "please check" task, but not for automatic fixing.

**LLM reasons and drafts.** The top 5 actions of each of 6 types for landlord A were
explained, 30 in total, with 15 draft messages. 100% cited only real fact fields, and
100% contained only numbers found in the facts or the rule. No output needed the
template fallback. This still holds (30 of 30) when re-scored with the stricter number
match introduced with the API (`results/actions_explanations_strict.json`). Structured output (a JSON schema enforced by the server) removed the
malformed-JSON failures seen before it was added. Landlord A has 1,813 candidate actions:
120 overdue, 35 renewals, 16 model-driven reminders, 671 vacant rooms, 115 data checks and
856 stale issues. They are generated in about 6 s.

---

## Limitations

* **Synthetic PMS data.** Parts B and C use data from BaleBeyt's test-data generator plus a
  documented behaviour layer (`portfolio/load.py`). The layer:
  * gives each lease a hidden payer profile;
  * shortens 18% of running leases so that some end soon;
  * plants duplicate receipts and expense typos.

  The late-payment model recovers a pattern I planted, so its numbers show that the
  pipeline works, not real-world accuracy. The data is also not realistic in places, for
  example about 49% room occupancy.
* **Public listing data** is a snapshot. Reviews are a proxy for stays, 43% of listings
  publish no price, and the source reuses some review ids on different rows (handled with
  our own key).
* **One LLM, small question sets.** 45 + 10 questions and 20 search queries give rough
  estimates. A second model and an independently written question set would make the
  comparison stronger.
* **RLS scope from a session setting.** The API sets it from a verified JWT, so a client
  cannot choose it. But it is still a session setting on a shared role, so the API process
  is trusted. Production could instead run queries as the user, with Supabase `auth.uid()`
  inside the policies.
* **API is a single-process prototype.** The rate limit and the actions cache live in
  memory, so several workers would each keep their own. Building a landlord's actions takes
  about 7 s on the first call. The Supabase key path (`AI_API_JWKS_URL`) is implemented but
  only the HS256 path is tested; it has not been tried against a real Supabase project. The
  BaleBeyt app does not call the API yet.
* **Full reloads.** Embeddings and features are rebuilt from scratch. Production would
  update them incrementally from a change feed.

## What was deliberately left out

* **Rent-price optimisation.** In 2024 the US Department of Justice and several states
  sued RealPage. They alleged that its rent-pricing software used competitors' non-public
  data to help landlords align rents (an antitrust case). Algorithmic rent setting carries
  real legal and fairness risk, so this lab does not recommend prices.
* **Tenant or applicant screening scores.** Scoring people for access to housing raises
  fair-housing concerns, and proxies can discriminate even without protected attributes.
  The late-payment model:
  * scores an existing lease's next payment, from that lease's payment timing only;
  * uses no names, business status, contact details or location;
  * only drives a polite reminder that the landlord chooses to send.

  Nothing is sent automatically.

## How commercial PMS vendors use similar AI

Major property-management platforms now ship assistants and workflow AI of the same
shape. AppFolio's **Realm-X** offers a conversational assistant over a manager's portfolio
data, plus automated workflows. Yardi's **Virtuoso** brings AI assistants and automation
into Yardi's platform. Entrata markets **AI agents** for leasing and resident operations.
This lab rebuilds three of those patterns at small scale, with an emphasis on
measurement and guardrails: natural-language data questions, recommended next actions,
and drafted communication. (These descriptions summarise the vendors' public product
pages; features change quickly.)

## Data credit and licence

* **Listing data:** [Inside Airbnb](https://insideairbnb.com/get-the-data/), Amsterdam,
  North Holland, The Netherlands, snapshot of 16 September 2026. It is licensed under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Modifications: cleaned,
  reduced to a subset of columns (reviewer names and comment text are not loaded), and
  embedded. Inside Airbnb asks users not to republish its files, so the data is not in
  this repository. `pmsai.listings.ingest` downloads it once.
* **Synthetic PMS data:** generated by BaleBeyt's test-data generator. All names are
  random combinations; no real users or production data are involved.
* **Code:** MIT (see `LICENSE`).

## Repository layout

```
app/streamlit_app.py          demo with Listings / Ask your portfolio / Recommendations tabs
src/pmsai/listings/           ingest, embed (pgvector + HNSW), recsys, search, similar, search_eval
src/pmsai/portfolio/          load (+ behaviour layer), sql_guard, executor, text2sql, evaluate
src/pmsai/actions/            candidates (rules + priority), late_model, explain (grounding), evaluate
src/pmsai/api/                FastAPI app, JWT auth, dev_token, HTTP benchmark
src/pmsai/grounding.py        when a number written by the model counts as one from the data
clients/dart/                 Dart client for BaleBeyt (dependency-free demo)
sql/listings, sql/portfolio/  schema, ai.* views, roles and row-level security
eval/                         labelled search queries, 45 + 10 PMS questions with gold SQL, adversarial set
results/                      measured outputs (JSON/Markdown) quoted above
tests/                        SQL guard, answer check, database security and API tests
docs/screenshots/             demo screenshots used in this README
```
