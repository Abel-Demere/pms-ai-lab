"""Embed every listing with an open-source sentence model, store in pgvector,
build an HNSW index and measure its recall against exact search.

Usage:  python -m pmsai.listings.embed
"""
from __future__ import annotations

import json
import time

import numpy as np

from .. import config, db

_MODEL = None


def model():
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(config.EMBEDDING_MODEL, device="cpu")
    return _MODEL


def encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    return model().encode(texts, batch_size=batch_size, normalize_embeddings=True,
                          show_progress_bar=False, convert_to_numpy=True).astype(np.float32)


def hnsw_check(conn, ids: np.ndarray, emb: np.ndarray, queries: int = 200, k: int = 10) -> dict:
    """Recall@k of the HNSW index versus exact (brute-force) cosine search, plus latency."""
    rng = np.random.default_rng(7)
    picks = rng.choice(len(ids), size=queries, replace=False)
    results = {}
    with conn.cursor() as cur:
        for ef in (40, 100):
            cur.execute(f"SET hnsw.ef_search = {ef}")
            hits, times = 0, []
            for i in picks:
                exact = set(ids[np.argsort(-(emb @ emb[i]))[:k]].tolist())
                started = time.perf_counter()
                cur.execute("SELECT listing_id FROM listings.listing ORDER BY embedding <=> %s LIMIT %s",
                            (emb[i], k))
                approx = {r[0] for r in cur.fetchall()}
                times.append((time.perf_counter() - started) * 1000)
                hits += len(exact & approx)
            results[f"ef_search_{ef}"] = {"recall_at_10_vs_exact": round(hits / (queries * k), 4),
                                          "median_ms": round(float(np.median(times)), 2),
                                          "p95_ms": round(float(np.percentile(times, 95)), 2)}
        cur.execute("EXPLAIN SELECT listing_id FROM listings.listing ORDER BY embedding <=> %s LIMIT 10",
                    (emb[0],))
        results["plan_uses_hnsw"] = any("listing_embedding_hnsw" in r[0] for r in cur.fetchall())
    return results


def main() -> None:
    started = time.perf_counter()
    with db.admin() as conn:
        rows = conn.execute("SELECT listing_id, doc FROM listings.listing ORDER BY listing_id").fetchall()
        ids = np.array([r[0] for r in rows], dtype=np.int64)
        cached_ids, cached_emb = config.MODELS / "listing_ids.npy", config.MODELS / "listing_emb.npy"
        if cached_ids.exists() and np.array_equal(np.load(cached_ids), ids):
            print("Reusing cached embeddings (delete data/models/listing_*.npy to re-embed)", flush=True)
            emb, embed_seconds = np.load(cached_emb), None
            prior = config.RESULTS / "listings_embedding.json"
            if prior.exists():
                embed_seconds = json.loads(prior.read_text()).get("embed_seconds_cpu")
        else:
            print(f"Embedding {len(ids):,} listings with {config.EMBEDDING_MODEL}…", flush=True)
            t0 = time.perf_counter()
            emb = encode([r[1] for r in rows])
            embed_seconds = round(time.perf_counter() - t0, 1)
            config.MODELS.mkdir(parents=True, exist_ok=True)
            np.save(cached_ids, ids)
            np.save(cached_emb, emb)
        with conn.cursor() as cur:
            cur.execute("DROP INDEX IF EXISTS listings.listing_embedding_hnsw")
            cur.execute("CREATE TEMP TABLE emb_load (listing_id bigint, embedding vector(384))")
            with cur.copy("COPY emb_load FROM STDIN WITH (FORMAT BINARY)") as copy:
                copy.set_types(["int8", "vector"])
                for i, v in zip(ids, emb):
                    copy.write_row([int(i), v])
            cur.execute("UPDATE listings.listing l SET embedding = e.embedding FROM emb_load e "
                        "WHERE e.listing_id = l.listing_id")
            t0 = time.perf_counter()
            cur.execute("CREATE INDEX listing_embedding_hnsw ON listings.listing "
                        "USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)")
            index_seconds = time.perf_counter() - t0
            cur.execute("ANALYZE listings.listing")
        conn.commit()
        check = hnsw_check(conn, ids, emb)
    report = {"model": config.EMBEDDING_MODEL, "listings": int(len(ids)), "dimensions": int(emb.shape[1]),
              "embed_seconds_cpu": embed_seconds, "hnsw_build_seconds": round(index_seconds, 2),
              "hnsw_params": {"m": 16, "ef_construction": 64}, "hnsw_vs_exact": check,
              "total_seconds": round(time.perf_counter() - started, 1)}
    config.RESULTS.mkdir(exist_ok=True)
    (config.RESULTS / "listings_embedding.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
