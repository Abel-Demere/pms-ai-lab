"""Natural-language listing search: LLM -> validated filters -> filtered pgvector search
-> grounded one-line explanations.

The LLM never writes SQL here. It only fills a small JSON form; every value is checked
against the database's own vocabulary before it reaches a parameterised query.
"""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache

from .. import db
from ..llm import Llm, parse_json
from .embed import encode

ROOM_TYPES = ["Entire home/apt", "Private room", "Hotel room", "Shared room"]

PARSE_SYSTEM = """You turn an accommodation search request for Amsterdam into a JSON object.
Keys (use null when the request does not say):
- "neighbourhood": one value copied exactly from NEIGHBOURHOODS, or null
- "room_type": one of "Entire home/apt", "Private room", "Hotel room", "Shared room", or null
- "max_price_eur": number, nightly budget upper limit
- "min_price_eur": number
- "min_guests": integer, how many people must fit
- "min_bedrooms": integer
- "amenities": list of short amenity names that are REQUIRED (e.g. "wifi", "washer", "balcony", "parking", "workspace", "elevator", "air conditioning", "kitchen", "pets allowed"), [] if none
- "semantic_query": a short description of the feel/style wanted, for similarity search
Return only the JSON object."""

EXPLAIN_SYSTEM = """You explain search results to a guest. For each listing write ONE short sentence
(max 25 words) saying why it fits the request. Use ONLY the facts given for that listing; never
invent prices, ratings, distances or amenities. If price is "not published", do not state a price.
Return a JSON object mapping each listing_id (as a string) to its sentence."""


@dataclass
class Filters:
    neighbourhood: str | None = None
    room_type: str | None = None
    max_price_eur: float | None = None
    min_price_eur: float | None = None
    min_guests: int | None = None
    min_bedrooms: int | None = None
    amenities: list[str] = field(default_factory=list)
    semantic_query: str = ""
    warnings: list[str] = field(default_factory=list)

    def as_dict(self):
        return {k: v for k, v in self.__dict__.items() if k != "warnings"}


@lru_cache(maxsize=1)
def neighbourhoods() -> tuple[str, ...]:
    with db.admin(vector=False) as conn:
        return tuple(r[0] for r in conn.execute(
            "SELECT DISTINCT neighbourhood FROM listings.listing ORDER BY 1").fetchall())


def _match(value, allowed, label, warnings):
    if value in (None, ""):
        return None
    lookup = {a.lower(): a for a in allowed}
    if str(value).lower() in lookup:
        return lookup[str(value).lower()]
    close = difflib.get_close_matches(str(value).lower(), list(lookup), n=1, cutoff=0.75)
    if close:
        return lookup[close[0]]
    warnings.append(f"Ignored unknown {label} {value!r}")
    return None


def _num(value, label, warnings, integer=False):
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        warnings.append(f"Ignored non-numeric {label} {value!r}")
        return None
    if number <= 0 or number > 100000:
        warnings.append(f"Ignored out-of-range {label} {value!r}")
        return None
    return int(number) if integer else number


def validate(raw: dict, query: str) -> Filters:
    w: list[str] = []
    amenities = raw.get("amenities") or []
    if not isinstance(amenities, list):
        amenities = [amenities]
    amenities = [re.sub(r"[^a-z0-9 /-]", "", str(a).lower()).strip() for a in amenities][:6]
    return Filters(
        neighbourhood=_match(raw.get("neighbourhood"), neighbourhoods(), "neighbourhood", w),
        room_type=_match(raw.get("room_type"), ROOM_TYPES, "room type", w),
        max_price_eur=_num(raw.get("max_price_eur"), "max price", w),
        min_price_eur=_num(raw.get("min_price_eur"), "min price", w),
        min_guests=_num(raw.get("min_guests"), "guests", w, integer=True),
        min_bedrooms=_num(raw.get("min_bedrooms"), "bedrooms", w, integer=True),
        amenities=[a for a in amenities if a],
        semantic_query=str(raw.get("semantic_query") or query)[:300],
        warnings=w)


def parse_query(llm: Llm | None, query: str) -> Filters:
    if llm is None:
        return Filters(semantic_query=query, warnings=["LLM unavailable: semantic search only"])
    user = f"NEIGHBOURHOODS: {json.dumps(neighbourhoods())}\n\nREQUEST: {query}"
    try:
        reply = llm.chat(PARSE_SYSTEM, user, max_tokens=300)
        return validate(parse_json(reply.text), query)
    except Exception as error:  # model down or unparseable reply: degrade, never fail
        return Filters(semantic_query=query, warnings=[f"Could not parse filters ({error.__class__.__name__}); "
                                                       "semantic search only"])


# Word-boundary regexes (PostgreSQL ~* and Python re agree on these): '\mwasher' must not
# match "Dishwasher". Unknown amenities fall back to a word-start match on their own text.
AMENITY_PATTERNS = {"wifi": r"wi-?fi", "washer": r"\mwasher", "dishwasher": r"dishwasher",
                    "workspace": r"workspace", "parking": r"parking", "free parking": r"free (street )?parking",
                    "air conditioning": r"air conditioning", "pets allowed": r"pets allowed",
                    "elevator": r"elevator", "balcony": r"balcony|patio", "canal view": r"canal view",
                    "bathtub": r"bathtub", "kitchen": r"kitchen", "self check-in": r"self check-in"}


def amenity_pattern(name: str) -> str:
    return AMENITY_PATTERNS.get(name, r"\m" + re.escape(name))


def py_pattern(name: str) -> re.Pattern:
    return re.compile(amenity_pattern(name).replace(r"\m", r"\b"), re.I)


def search(filters: Filters, k: int = 10) -> list[dict]:
    where, params = ["embedding IS NOT NULL"], []
    if filters.neighbourhood:
        where.append("neighbourhood = %s"); params.append(filters.neighbourhood)
    if filters.room_type:
        where.append("room_type = %s"); params.append(filters.room_type)
    if filters.max_price_eur:
        where.append("price_eur <= %s"); params.append(filters.max_price_eur)
    if filters.min_price_eur:
        where.append("price_eur >= %s"); params.append(filters.min_price_eur)
    if filters.min_guests:
        where.append("accommodates >= %s"); params.append(filters.min_guests)
    if filters.min_bedrooms:
        where.append("bedrooms >= %s"); params.append(filters.min_bedrooms)
    for amenity in filters.amenities:
        where.append("EXISTS (SELECT 1 FROM unnest(amenities) a WHERE a ~* %s)")
        params.append(amenity_pattern(amenity))
    qvec = encode([filters.semantic_query])[0]
    sql = f"""SELECT listing_id, name, neighbourhood, room_type, property_type, accommodates, bedrooms,
                     price_eur, review_scores_rating, number_of_reviews, amenities, description, listing_url,
                     1 - (embedding <=> %s) AS similarity
              FROM listings.listing WHERE {' AND '.join(where)}
              ORDER BY embedding <=> %s LIMIT %s"""
    with db.admin() as conn, conn.cursor() as cur:
        # pgvector 0.8 iterative scan: keep walking the HNSW graph until enough rows pass the filters.
        cur.execute("SET hnsw.iterative_scan = relaxed_order")
        cur.execute("SET hnsw.ef_search = 100")
        cur.execute(sql, [qvec, *params, qvec, k])
        cols = [d.name for d in cur.description]
        rows = [dict(zip(cols, r)) for r in cur.fetchall()]
    rows.sort(key=lambda r: -r["similarity"])  # relaxed_order may return slightly out of order
    patterns = [py_pattern(f) for f in filters.amenities]
    for r in rows:
        r["matched_amenities"] = [a for a in r["amenities"] if any(p.search(a) for p in patterns)][:5]
    return rows


def facts(row: dict) -> dict:
    return {"listing_id": str(row["listing_id"]), "name": row["name"], "neighbourhood": row["neighbourhood"],
            "room_type": row["room_type"], "sleeps": row["accommodates"],
            "bedrooms": None if row["bedrooms"] is None else float(row["bedrooms"]),
            "price_per_night_eur": "not published" if row["price_eur"] is None else float(row["price_eur"]),
            "rating": None if row["review_scores_rating"] is None else float(row["review_scores_rating"]),
            "reviews": row["number_of_reviews"], "matched_amenities": row["matched_amenities"],
            "description": (row["description"] or "")[:300]}


NUMBER = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)")


def grounding(explanation: str, fact: dict, query: str) -> tuple[bool, list[str]]:
    """Every number in the explanation must appear in the listing's facts or in the query."""
    source = json.dumps(fact, ensure_ascii=False) + " " + query
    known = {n.replace(",", ".") for n in NUMBER.findall(source)}
    known |= {str(int(float(n))) for n in known if float(n).is_integer()}
    known |= {f"{float(n):g}" for n in known}
    unsupported = [n for n in NUMBER.findall(explanation)
                   if n.replace(",", ".") not in known and f"{float(n.replace(',', '.')):g}" not in known]
    return not unsupported, unsupported


def explain(llm: Llm | None, query: str, rows: list[dict]) -> list[dict]:
    fact_list = [facts(r) for r in rows]
    texts = {}
    if llm is not None and rows:
        try:
            reply = llm.chat(EXPLAIN_SYSTEM, f"REQUEST: {query}\n\nLISTINGS:\n{json.dumps(fact_list, ensure_ascii=False)}",
                             max_tokens=900)
            texts = {str(k): str(v) for k, v in parse_json(reply.text).items()}
        except Exception:
            texts = {}
    out = []
    for fact in fact_list:
        text = texts.get(fact["listing_id"])
        if not text:  # template fallback: grounded by construction
            price = fact["price_per_night_eur"]
            text = (f"{fact['room_type']} in {fact['neighbourhood']} for up to {fact['sleeps']} guests"
                    + (f", €{price:g}/night" if isinstance(price, float) else "") + ".")
        ok, unsupported = grounding(text, fact, query)
        out.append({"listing_id": fact["listing_id"], "explanation": text, "grounded": ok,
                    "unsupported_numbers": unsupported})
    return out


def run(query: str, llm: Llm | None, k: int = 10) -> dict:
    filters = parse_query(llm, query)
    rows = search(filters, k)
    return {"filters": filters.as_dict(), "warnings": filters.warnings, "results": rows,
            "explanations": explain(llm, query, rows)}
