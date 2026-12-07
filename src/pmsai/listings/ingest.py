"""Download (once), clean and load Inside Airbnb Amsterdam into PostgreSQL.

Usage:  python -m pmsai.listings.ingest
"""
from __future__ import annotations

import html
import json
import re
import time

import numpy as np
import pandas as pd
import requests

from .. import config, db

FILES = {"listings.csv.gz": "data/listings.csv.gz",
         "reviews.csv.gz": "data/reviews.csv.gz",
         "neighbourhoods.geojson": "visualisations/neighbourhoods.geojson"}
TAG = re.compile(r"<[^>]+>")


def raw_dir():
    return config.RAW / config.AIRBNB_CITY / config.AIRBNB_SNAPSHOT


def download() -> None:
    """Inside Airbnb asks users to download once, not on every run."""
    target = raw_dir()
    target.mkdir(parents=True, exist_ok=True)
    for name, path in FILES.items():
        out = target / name
        if out.exists() and out.stat().st_size > 0:
            continue
        print(f"Downloading {name}…", flush=True)
        with requests.get(f"{config.AIRBNB_BASE}/{path}", stream=True, timeout=120) as r:
            r.raise_for_status()
            tmp = out.with_suffix(out.suffix + ".part")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
            tmp.rename(out)


def clean_text(value) -> str:
    if not isinstance(value, str):
        return ""
    return re.sub(r"\s+", " ", html.unescape(TAG.sub(" ", value))).strip()


def parse_bath(text) -> tuple[float | None, bool | None]:
    if not isinstance(text, str):
        return None, None
    lower = text.lower()
    shared = "shared" in lower
    if "half" in lower:
        return 0.5, shared
    match = re.search(r"(\d+(?:\.\d+)?)", lower)
    return (float(match.group(1)) if match else None), shared


def build_doc(row) -> str:
    """The text that represents a listing for embeddings: what a guest would read."""
    amenities = ", ".join(row.amenities[:25])
    beds = f"{row.bedrooms:g} bedroom(s)" if pd.notna(row.bedrooms) else ""
    parts = [row["name"], f"{row.room_type} ({row.property_type}) in {row.neighbourhood}, Amsterdam.",
             f"Sleeps {row.accommodates}. {beds}.", f"Amenities: {amenities}.",
             row.description[:700]]
    return " ".join(p for p in parts if p)


def load_listings() -> pd.DataFrame:
    src = pd.read_csv(raw_dir() / "listings.csv.gz", low_memory=False)
    df = pd.DataFrame({
        "listing_id": src["id"].astype("int64"),
        "name": src["name"].map(clean_text),
        "host_id": src["host_id"].astype("int64"),
        "host_listings_count": src["calculated_host_listings_count"].astype("Int64"),
        "description": src["description"].map(clean_text),
        "neighbourhood": src["neighbourhood_cleansed"].astype(str),
        "room_type": src["room_type"].astype(str),
        "property_type": src["property_type"].astype(str),
        "accommodates": src["accommodates"].astype("Int64"),
        "bedrooms": src["bedrooms"], "beds": src["beds"],
        "price_eur": pd.to_numeric(src["price"].astype(str).str.replace(r"[$,]", "", regex=True),
                                   errors="coerce"),
        "minimum_nights": src["minimum_nights"].astype("Int64"),
        "amenities": src["amenities"].map(lambda s: json.loads(s) if isinstance(s, str) else []),
        "review_scores_rating": src["review_scores_rating"],
        "number_of_reviews": src["number_of_reviews"].astype("Int64"),
        "host_is_superhost": src["host_is_superhost"].map({"t": True, "f": False}),
        "latitude": src["latitude"], "longitude": src["longitude"],
        "listing_url": src["listing_url"],
    })
    baths = src["bathrooms_text"].map(parse_bath)
    df["bathrooms"] = [b[0] for b in baths]
    df["shared_bath"] = [b[1] for b in baths]
    # Outlier guard: a handful of listings carry placeholder prices (e.g. 9,999+/night).
    df.loc[(df.price_eur <= 0) | (df.price_eur > 5000), "price_eur"] = np.nan
    df["name"] = df["name"].where(df["name"] != "", "Untitled listing")
    df["doc"] = df.apply(build_doc, axis=1)
    return df


def load_reviews(listing_ids: set[int]) -> pd.DataFrame:
    src = pd.read_csv(raw_dir() / "reviews.csv.gz", usecols=["listing_id", "id", "date", "reviewer_id"])
    src = src.dropna()
    src = src[src.listing_id.isin(listing_ids)]
    return pd.DataFrame({"review_id": src["id"].astype("int64"), "listing_id": src["listing_id"].astype("int64"),
                         "reviewer_id": src["reviewer_id"].astype("int64"),
                         "review_date": pd.to_datetime(src["date"]).dt.date})


def main() -> None:
    started = time.perf_counter()
    download()
    listings = load_listings()
    reviews = load_reviews(set(listings.listing_id))
    cols = ["listing_id", "name", "host_id", "host_listings_count", "description", "neighbourhood", "room_type", "property_type",
            "accommodates", "bedrooms", "beds", "bathrooms", "shared_bath", "price_eur", "minimum_nights",
            "amenities", "review_scores_rating", "number_of_reviews", "host_is_superhost",
            "latitude", "longitude", "listing_url", "doc"]
    with db.admin(vector=False) as conn:
        db.run_sql_file(conn, config.ROOT / "sql" / "listings" / "01_schema.sql")
        with conn.cursor() as cur:
            with cur.copy(f"COPY listings.listing ({', '.join(cols)}) FROM STDIN") as copy:
                for row in listings[cols].itertuples(index=False):
                    copy.write_row([None if (not isinstance(v, list) and pd.isna(v)) else
                                    (int(v) if isinstance(v, (np.integer,)) else v) for v in row])
            with cur.copy("COPY listings.review_event (review_id, listing_id, reviewer_id, review_date) FROM STDIN") as copy:
                for row in reviews.itertuples(index=False):
                    copy.write_row(row)
            cur.execute("ANALYZE listings.listing; ANALYZE listings.review_event;")
        conn.commit()
    print(f"Loaded {len(listings):,} listings and {len(reviews):,} review events "
          f"in {time.perf_counter() - started:.1f}s")


if __name__ == "__main__":
    main()
