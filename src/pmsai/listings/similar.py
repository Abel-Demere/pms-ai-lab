"""'More like this' for one listing: content neighbours from pgvector (HNSW) blended with
item-kNN co-review neighbours, using the content/collaborative weights picked on validation
users. (Item-to-item blending reuses the user-level weights; it is not separately evaluated.)"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import scipy.sparse as sp

from .. import config, db


@lru_cache(maxsize=1)
def _collab():
    data = np.load(config.MODELS / "recsys.npz")
    sim = sp.load_npz(config.MODELS / "itemknn_similarity.npz").tocsr()
    ids = data["item_ids"]
    w = data["weights_two"]
    return ids, {int(v): i for i, v in enumerate(ids)}, sim, float(w[0]), float(w[1])


def _z(d: dict) -> dict:
    if not d:
        return {}
    v = np.array(list(d.values()), dtype=float)
    sd = v.std() or 1.0
    return {k: (x - v.mean()) / sd for k, x in d.items()}


def similar(listing_id: int, k: int = 8) -> list[dict]:
    ids, index, sim, w_content, w_collab = _collab()
    with db.admin() as conn, conn.cursor() as cur:
        cur.execute("SET hnsw.ef_search = 100")
        cur.execute("""SELECT n.listing_id, 1 - (n.embedding <=> s.embedding) AS cos
                       FROM listings.listing s, LATERAL (SELECT listing_id, embedding FROM listings.listing
                                                         ORDER BY embedding <=> s.embedding LIMIT 60) n
                       WHERE s.listing_id = %s AND n.listing_id <> s.listing_id""", (listing_id,))
        content = {r[0]: float(r[1]) for r in cur.fetchall()}
        collab = {}
        if listing_id in index:
            row = sim.getrow(index[listing_id])
            top = np.argsort(-row.data)[:60]
            collab = {int(ids[row.indices[j]]): float(row.data[j]) for j in top if ids[row.indices[j]] != listing_id}
        zc, zf = _z(content), _z(collab)
        floor_c = min(zc.values(), default=0) - 1
        floor_f = min(zf.values(), default=0) - 1
        scores = {i: w_content * zc.get(i, floor_c) + w_collab * zf.get(i, floor_f) for i in set(zc) | set(zf)}
        best = sorted(scores, key=lambda i: -scores[i])[:k]
        cur.execute("""SELECT listing_id, name, neighbourhood, room_type, accommodates, price_eur,
                              review_scores_rating, host_id, listing_url
                       FROM listings.listing WHERE listing_id = ANY(%s)""", (best,))
        cols = [d.name for d in cur.description]
        rows = {r[0]: dict(zip(cols, r)) for r in cur.fetchall()}
    return [{**rows[i], "score": round(scores[i], 3), "content_cos": round(content.get(i, float("nan")), 3),
             "co_review_sim": round(collab.get(i, 0.0), 3)} for i in best if i in rows]
