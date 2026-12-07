"""Popularity, content-based, collaborative (ALS / item-kNN) and hybrid recommenders,
evaluated with leave-last-out per reviewer.

Protocol
--------
* Interactions are implicit feedback: reviewer X reviewed listing Y (a review means a stay).
* Evaluation users are reviewers with at least 2 distinct listings. For each, the listing of
  their most recent review is held out; everything earlier stays in training.
* Evaluation users are split 50/50 (seeded) into VALIDATION users, used to pick
  hyper-parameters and hybrid weights, and TEST users, used only for the reported numbers.
* Every model ranks all ~10.6k listings; listings the user already reviewed are excluded.
* recall@10 = share of users whose held-out listing is in the top 10.
  NDCG@10 = average of 1/log2(rank+1) when the held-out listing is at rank <= 10, else 0.

Usage:  python -m pmsai.listings.recsys
"""
from __future__ import annotations

import itertools
import json
import os
import time
from dataclasses import dataclass

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # implicit's ALS runs its own threads

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .. import config, db

K = 10
SEED = 42


@dataclass
class Split:
    item_ids: np.ndarray            # listing_id per item index
    train: sp.csr_matrix            # users x items, 1 = reviewed (training part)
    user_ids: np.ndarray            # reviewer_id per user index
    val_users: np.ndarray           # user indices
    val_target: np.ndarray          # held-out item index per val user
    test_users: np.ndarray
    test_target: np.ndarray
    stats: dict
    item_host: np.ndarray = None   # host_id per item index


def load_split() -> Split:
    ids = np.load(config.MODELS / "listing_ids.npy")
    index = {int(v): i for i, v in enumerate(ids)}
    with db.admin(vector=False) as conn:
        hosts = dict(conn.execute("SELECT listing_id, host_id FROM listings.listing").fetchall())
        events = pd.DataFrame(conn.execute(
            "SELECT reviewer_id, listing_id, review_date, event_id FROM listings.review_event").fetchall(),
            columns=["reviewer_id", "listing_id", "review_date", "event_id"])
    events["item"] = events.listing_id.map(index)
    # One row per (reviewer, listing): the latest review of that pair decides its order.
    pairs = (events.sort_values(["review_date", "event_id"])
             .drop_duplicates(["reviewer_id", "item"], keep="last"))
    pairs["order"] = pairs.groupby("reviewer_id").cumcount(ascending=False)  # 0 = most recent
    counts = pairs.groupby("reviewer_id").item.transform("size")
    user_codes, user_ids = pd.factorize(pairs.reviewer_id)
    pairs["user"] = user_codes
    holdout = pairs[(pairs.order == 0) & (counts >= 2)]
    train = pairs.drop(holdout.index)
    matrix = sp.csr_matrix((np.ones(len(train), dtype=np.float32), (train.user, train.item)),
                           shape=(len(user_ids), len(ids)))
    rng = np.random.default_rng(SEED)
    eval_users = holdout.user.to_numpy()
    targets = holdout.item.to_numpy()
    perm = rng.permutation(len(eval_users))
    half = len(perm) // 2
    val, test = perm[:half], perm[half:]
    history = np.asarray(matrix[eval_users].sum(axis=1)).ravel()
    stats = {"review_events": int(len(events)), "distinct_reviewer_listing_pairs": int(len(pairs)),
             "reviewers": int(len(user_ids)), "listings": int(len(ids)),
             "eval_reviewers_with_2plus_listings": int(len(eval_users)),
             "validation_users": int(len(val)), "test_users": int(len(test)),
             "train_interactions": int(matrix.nnz),
             "eval_users_with_1_training_listing": int((history == 1).sum()),
             "matrix_density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1]))}
    item_host = np.array([hosts[int(i)] for i in ids], dtype=np.int64)
    same_host = np.array([item_host[t] in set(item_host[matrix[u].indices]) for u, t in zip(eval_users, targets)])
    stats["eval_holdouts_from_a_host_already_in_history"] = round(float(same_host.mean()), 3)
    return Split(ids, matrix, np.asarray(user_ids), eval_users[val], targets[val],
                 eval_users[test], targets[test], stats, item_host)


# ---------------------------------------------------------------- scorers
# Each scorer maps a batch of user indices to a dense (batch x items) score matrix.

class Popularity:
    name = "popularity"

    def fit(self, train):
        self.pop = np.asarray((train > 0).sum(axis=0)).ravel().astype(np.float32)
        return self

    def scores(self, train, users):
        return np.tile(self.pop, (len(users), 1))


class Content:
    """User profile = mean embedding of the listings they reviewed; score = cosine."""
    name = "content"

    def __init__(self, emb: np.ndarray):
        self.emb = emb

    def fit(self, train):
        return self

    def scores(self, train, users):
        rows = train[users]
        profile = rows @ self.emb
        profile /= np.maximum(np.linalg.norm(profile, axis=1, keepdims=True), 1e-9)
        return profile @ self.emb.T


class Als:
    name = "collaborative_als"

    def __init__(self, factors=64, regularization=0.05, alpha=10.0, iterations=20):
        self.params = dict(factors=factors, regularization=regularization, alpha=alpha, iterations=iterations)

    def fit(self, train):
        from implicit.cpu.als import AlternatingLeastSquares
        self.model = AlternatingLeastSquares(random_state=SEED, **self.params)
        self.model.fit(train, show_progress=False)
        return self

    def scores(self, train, users):
        return self.model.user_factors[users] @ self.model.item_factors.T

    def item_vectors(self):
        return self.model.item_factors


class ItemKnn:
    name = "collaborative_itemknn"

    def __init__(self, kind="cosine", k=100):
        self.params = dict(kind=kind, k=k)

    def fit(self, train):
        from implicit.nearest_neighbours import BM25Recommender, CosineRecommender
        cls = CosineRecommender if self.params["kind"] == "cosine" else BM25Recommender
        self.model = cls(K=self.params["k"])
        self.model.fit(train, show_progress=False)
        self.sim = self.model.similarity.tocsr().astype(np.float32)
        return self

    def scores(self, train, users):
        return np.asarray((train[users] @ self.sim).todense())


def zscore(m: np.ndarray) -> np.ndarray:
    mu = m.mean(axis=1, keepdims=True)
    sd = m.std(axis=1, keepdims=True)
    return (m - mu) / np.maximum(sd, 1e-9)


# ---------------------------------------------------------------- evaluation

def rank_metrics(scores: np.ndarray, train_rows: sp.csr_matrix, targets: np.ndarray):
    """Exclude seen items, return (hit@K, ndcg@K, top-K item indices) per user."""
    scores = scores.astype(np.float32, copy=True)
    r, c = train_rows.nonzero()
    scores[r, c] = -np.inf
    top = np.argpartition(-scores, K, axis=1)[:, :K]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    top = np.take_along_axis(top, order, axis=1)
    match = top == targets[:, None]
    hit = match.any(axis=1)
    rank = np.where(hit, match.argmax(axis=1) + 1, 0)
    ndcg = np.where(hit, 1.0 / np.log2(np.maximum(rank, 1) + 1), 0.0)
    return hit, ndcg, top


def evaluate(score_fn, split: Split, users, targets, batch=2000):
    hits, ndcgs, tops = [], [], []
    for s in range(0, len(users), batch):
        u, t = users[s:s + batch], targets[s:s + batch]
        h, n, top = rank_metrics(score_fn(u), split.train[u], t)
        hits.append(h), ndcgs.append(n), tops.append(top)
    hit, ndcg, top = np.concatenate(hits), np.concatenate(ndcgs), np.concatenate(tops)
    return hit, ndcg, top


def summary(hit, ndcg, top, n_items, history, new_host=None):
    out = {"recall_at_10": round(float(hit.mean()), 4), "ndcg_at_10": round(float(ndcg.mean()), 4),
           "catalog_coverage_at_10": round(len(np.unique(top)) / n_items, 4), "users": int(len(hit))}
    one = history == 1
    out["recall_at_10_users_with_1_training_listing"] = round(float(hit[one].mean()), 4) if one.any() else None
    out["recall_at_10_users_with_2plus_training_listings"] = round(float(hit[~one].mean()), 4) if (~one).any() else None
    if new_host is not None:
        # Held-out listing from a host the reviewer has NOT stayed with before: the harder,
        # more honest generalisation case (same-host repeat stays flatter every model).
        out["recall_at_10_new_host"] = round(float(hit[new_host].mean()), 4)
        out["ndcg_at_10_new_host"] = round(float(ndcg[new_host].mean()), 4)
        out["recall_at_10_same_host"] = round(float(hit[~new_host].mean()), 4)
    return out


def hybrid_scores(parts: dict, weights: dict):
    return sum(w * parts[name] for name, w in weights.items() if w)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-tuning", action="store_true",
                        help="reuse hyper-parameters and hybrid weights chosen on validation users in the last run")
    args = parser.parse_args()
    prior = None
    if args.reuse_tuning and (config.RESULTS / "listings_recsys.json").exists():
        prior = json.loads((config.RESULTS / "listings_recsys.json").read_text())
    started = time.perf_counter()
    split = load_split()
    emb = np.load(config.MODELS / "listing_emb.npy")
    print(json.dumps(split.stats, indent=2), flush=True)
    n_items = len(split.item_ids)
    val_hist = np.asarray(split.train[split.val_users].sum(axis=1)).ravel()
    test_hist = np.asarray(split.train[split.test_users].sum(axis=1)).ravel()

    def val_recall(model):
        hit, ndcg, _ = evaluate(lambda u: model.scores(split.train, u), split, split.val_users, split.val_target)
        return float(ndcg.mean()), float(hit.mean())

    tuning = {}
    pop = Popularity().fit(split.train)
    content = Content(emb).fit(split.train)

    # ---- ALS grid (validation users only)
    best_als, best_als_score = None, (-1, -1)
    als_grid = []
    if prior:
        p = prior["best_als_params"]
        best_als = Als(p["factors"], p["regularization"], p["alpha"], p["iterations"]).fit(split.train)
        best_als_score = val_recall(best_als)
        als_grid = prior["tuning"]["als_grid"]
    for factors, reg, alpha in ([] if prior else itertools.product((32, 64, 128), (0.01, 0.1), (1.0, 10.0, 40.0))):
        t0 = time.perf_counter()
        model = Als(factors, reg, alpha).fit(split.train)
        score = val_recall(model)
        als_grid.append({**model.params, "val_ndcg_at_10": round(score[0], 4), "val_recall_at_10": round(score[1], 4),
                         "fit_seconds": round(time.perf_counter() - t0, 1)})
        print("ALS", als_grid[-1], flush=True)
        if score > best_als_score:
            best_als, best_als_score = model, score
    tuning["als_grid"] = als_grid

    # ---- item-kNN grid
    best_knn, best_knn_score = None, (-1, -1)
    knn_grid = []
    if prior:
        p = prior["best_itemknn_params"]
        best_knn = ItemKnn(p["kind"], p["k"]).fit(split.train)
        best_knn_score = val_recall(best_knn)
        knn_grid = prior["tuning"]["itemknn_grid"]
    for kind, k in ([] if prior else itertools.product(("cosine", "bm25"), (50, 200))):
        model = ItemKnn(kind, k).fit(split.train)
        score = val_recall(model)
        knn_grid.append({**model.params, "val_ndcg_at_10": round(score[0], 4), "val_recall_at_10": round(score[1], 4)})
        print("ItemKNN", knn_grid[-1], flush=True)
        if score > best_knn_score:
            best_knn, best_knn_score = model, score
    tuning["itemknn_grid"] = knn_grid
    collab = best_als if best_als_score >= best_knn_score else best_knn
    tuning["collaborative_choice"] = collab.name

    # ---- hybrid weights: z-scored content + collaborative + log-popularity, grid on validation
    log_pop = np.log1p(pop.pop)
    if prior:
        weights, weights_two = prior["tuning"]["hybrid_weights"], prior["tuning"]["hybrid_content_collab_weights"]
        tuning.update({k: prior["tuning"][k] for k in ("hybrid_weights", "hybrid_val_ndcg_at_10",
                                                       "hybrid_content_collab_weights")})
        tuning["reused_from_previous_run"] = True
    combos = [(a / 10, b / 10, round(1 - a / 10 - b / 10, 1)) for a in range(11) for b in range(11 - a)]
    acc = np.zeros(len(combos))
    for s in ([] if prior else range(0, len(split.val_users), 2000)):
        u, t = split.val_users[s:s + 2000], split.val_target[s:s + 2000]
        parts = {"content": zscore(content.scores(split.train, u)),
                 "collab": zscore(collab.scores(split.train, u)),
                 "pop": zscore(np.tile(log_pop, (len(u), 1)))}
        rows = split.train[u]
        for i, (wc, wf, wp) in enumerate(combos):
            _, ndcg, _ = rank_metrics(hybrid_scores(parts, {"content": wc, "collab": wf, "pop": wp}), rows, t)
            acc[i] += ndcg.sum()
    if not prior:
        best = combos[int(acc.argmax())]
        weights = {"content": best[0], "collab": best[1], "pop": best[2]}
        tuning["hybrid_weights"] = weights
        tuning["hybrid_val_ndcg_at_10"] = round(float(acc.max() / len(split.val_users)), 4)
        # The "content + collaborative only" hybrid the brief asks for, popularity weight fixed at 0.
        two = [(i, c) for i, c in enumerate(combos) if c[2] == 0]
        best_two = max(two, key=lambda ic: acc[ic[0]])[1]
        weights_two = {"content": best_two[0], "collab": best_two[1], "pop": 0.0}
        tuning["hybrid_content_collab_weights"] = weights_two
    print("hybrid", weights, weights_two, flush=True)

    # ---- extra: hybrid weights tuned only on validation users whose held-out host is new
    # (the "discovery" case, where same-host repeat stays cannot help).
    val_new = np.array([split.item_host[t] not in set(split.item_host[split.train[u].indices])
                        for u, t in zip(split.val_users, split.val_target)])
    vu, vt = split.val_users[val_new], split.val_target[val_new]
    acc_new = np.zeros(len(combos))
    for s in range(0, len(vu), 2000):
        u, t = vu[s:s + 2000], vt[s:s + 2000]
        parts = {"content": zscore(content.scores(split.train, u)), "collab": zscore(collab.scores(split.train, u)),
                 "pop": zscore(np.tile(log_pop, (len(u), 1)))}
        rows_u = split.train[u]
        for i, (wc, wf, wp) in enumerate(combos):
            _, ndcg, _ = rank_metrics(hybrid_scores(parts, {"content": wc, "collab": wf, "pop": wp}), rows_u, t)
            acc_new[i] += ndcg.sum()
    best_new = combos[int(acc_new.argmax())]
    weights_new = {"content": best_new[0], "collab": best_new[1], "pop": best_new[2]}
    tuning["hybrid_weights_tuned_on_new_host_validation_users"] = weights_new
    print("hybrid (new-host tuned)", weights_new, flush=True)

    # ---- final numbers on TEST users only
    log_pop_tile = lambda u: zscore(np.tile(log_pop, (len(u), 1)))

    def hybrid_fn(w):
        return lambda u: hybrid_scores({"content": zscore(content.scores(split.train, u)),
                                        "collab": zscore(collab.scores(split.train, u)),
                                        "pop": log_pop_tile(u)}, w)

    rows = {
        "Popularity baseline": lambda u: pop.scores(split.train, u),
        "Content-only (MiniLM embeddings)": lambda u: content.scores(split.train, u),
        f"Collaborative-only ({'ALS' if collab is best_als else 'item-kNN'})": lambda u: collab.scores(split.train, u),
        "Hybrid: content + collaborative": hybrid_fn(weights_two),
        "Hybrid: content + collaborative + popularity": hybrid_fn(weights),
        "Hybrid tuned for new hosts (content + collaborative + popularity)": hybrid_fn(weights_new),
    }
    other = best_knn if collab is best_als else best_als
    rows[f"(alt) Collaborative {'item-kNN' if other is best_knn else 'ALS'}"] = lambda u: other.scores(split.train, u)
    new_host = np.array([split.item_host[t] not in set(split.item_host[split.train[u].indices])
                         for u, t in zip(split.test_users, split.test_target)])
    results = {}
    for label, fn in rows.items():
        hit, ndcg, top = evaluate(fn, split, split.test_users, split.test_target)
        results[label] = summary(hit, ndcg, top, n_items, test_hist, new_host)
        print(label, results[label], flush=True)

    # random baseline as a floor: expected recall@10 = 10 / (items - seen)
    results["Random (expected)"] = {"recall_at_10": round(K / n_items, 4)}

    # ---- persist what the demo needs
    np.savez(config.MODELS / "recsys.npz", item_ids=split.item_ids, popularity=pop.pop,
             als_item_vectors=best_als.item_vectors(), weights_two=np.array([weights_two["content"], weights_two["collab"]]))
    sp.save_npz(config.MODELS / "itemknn_similarity.npz", best_knn.sim.tocsr())
    report = {"protocol": "leave-last-out per reviewer; 50/50 validation/test users; all listings ranked; seen excluded",
              "data": split.stats, "tuning": tuning, "test_results": results,
              "best_als_params": best_als.params, "best_itemknn_params": best_knn.params,
              "seconds": round(time.perf_counter() - started, 1)}
    (config.RESULTS / "listings_recsys.json").write_text(json.dumps(report, indent=2) + "\n")
    f = lambda v: "-" if v is None else f"{v:.3f}"
    lines = [f"Test reviewers: {len(split.test_users):,} ({int(new_host.sum()):,} whose held-out stay is with a new host)", "",
             "| Model | recall@10 | NDCG@10 | recall@10, new host | NDCG@10, new host | recall@10, same host | catalog coverage@10 | recall@10, 1 training listing |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, r in results.items():
        lines.append(f"| {label} | {f(r['recall_at_10'])} | {f(r.get('ndcg_at_10'))} | {f(r.get('recall_at_10_new_host'))} | "
                     f"{f(r.get('ndcg_at_10_new_host'))} | {f(r.get('recall_at_10_same_host'))} | "
                     f"{f(r.get('catalog_coverage_at_10'))} | {f(r.get('recall_at_10_users_with_1_training_listing'))} |")
    (config.RESULTS / "listings_recsys.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Done in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()
