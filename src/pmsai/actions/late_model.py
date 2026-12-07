"""Late-payment model: how likely is a lease's next rent period to be paid late?

Unit of prediction: one rent period of an existing lease, scored 7 days before its due date.
Label: late = not fully paid by due_date + 3 grace days.
Features: only that lease's own payment history *as known at scoring time* (no tenant
names, business status, contact details, location or any personal attribute), plus the
lease's billing terms.

Leakage guard: an earlier period counts only if its outcome was observable at scoring time
(paid before then, or already past its grace period while unpaid).

Split by time: the last 3 months of due dates before the data's "today" are held out.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .. import config, db

GRACE = 3
LEAD_DAYS = 7
FEATURES = ["prior_periods", "late_share", "mean_delay", "last_delay", "last_late", "late_last3",
            "max_delay", "open_prior_periods", "late_share_recent_minus_all", "months_into_lease",
            "cycle_months", "log_rent", "year_end_due", "custom_due_day"]


def load_periods(landlord_id: str | None = None) -> pd.DataFrame:
    """One row per (lease, rent period) with when it was fully paid (NULL if never).
    Internal service query (admin connection, explicit landlord filter), not LLM SQL."""
    sql = """
    WITH alloc AS (
        SELECT a.lease_id, a.period_start, p.paid_on, a.amount,
               sum(a.amount) OVER (PARTITION BY a.lease_id, a.period_start ORDER BY p.paid_on, p.payment_id) AS cum
        FROM pms.payment_allocation a JOIN pms.payment p ON p.payment_id = a.payment_id
    )
    SELECT c.landlord_id, c.lease_id, c.period_no, c.period_start, c.due_date, c.amount_due,
           l.start_date, l.end_date, l.ended_on, l.payment_cycle_months, l.due_day,
           (SELECT min(x.paid_on) FROM alloc x WHERE x.lease_id = c.lease_id AND x.period_start = c.period_start
              AND x.cum >= c.amount_due) AS fully_paid_on,
           (SELECT settings.as_of FROM pms.lab_settings settings) AS as_of
    FROM pms.rent_charge c JOIN pms.lease l ON l.lease_id = c.lease_id
    WHERE (l.ended_on IS NULL OR c.period_start <= l.ended_on)
      AND (%(landlord)s::uuid IS NULL OR c.landlord_id = %(landlord)s::uuid)
    ORDER BY c.lease_id, c.period_start"""
    with db.admin(vector=False) as conn:
        cur = conn.execute(sql, {"landlord": landlord_id})
        df = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])
    for col in ("period_start", "due_date", "start_date", "end_date", "ended_on", "fully_paid_on", "as_of"):
        df[col] = pd.to_datetime(df[col])
    df["amount_due"] = df.amount_due.astype(float)
    return df


def build_examples(periods: pd.DataFrame, include_future: bool = False) -> pd.DataFrame:
    """Feature rows. With include_future, also scores upcoming periods (label unknown)."""
    as_of = periods.as_of.iloc[0]
    rows = []
    for lease_id, g in periods.groupby("lease_id", sort=False):
        g = g.sort_values("due_date")
        due = g.due_date.to_numpy()
        paid = g.fully_paid_on.to_numpy()
        for i in range(len(g)):
            score_at = due[i] - np.timedelta64(LEAD_DAYS, "D")
            observed = due[i] + np.timedelta64(GRACE, "D") < np.datetime64(as_of)
            if score_at > np.datetime64(as_of) or (not observed and not include_future):
                continue
            if not observed and due[i] > np.datetime64(as_of) + np.timedelta64(30, "D"):
                continue
            delays, lates, open_count = [], [], 0
            for j in range(i):
                grace_end = due[j] + np.timedelta64(GRACE, "D")
                if not pd.isna(paid[j]) and paid[j] <= score_at:
                    d = (paid[j] - due[j]) / np.timedelta64(1, "D")
                    delays.append(float(d)); lates.append(d > GRACE)
                elif grace_end < score_at:  # known to be late (still unpaid at scoring time)
                    d = (score_at - due[j]) / np.timedelta64(1, "D")
                    delays.append(float(d)); lates.append(True); open_count += 1
            if not delays:
                continue
            row = g.iloc[i]
            d_arr, l_arr = np.clip(delays, -15, 90), np.array(lates, dtype=float)
            label = None
            if observed:
                label = int(pd.isna(paid[i]) or (paid[i] - due[i]) / np.timedelta64(1, "D") > GRACE)
            rows.append({
                "landlord_id": row.landlord_id, "lease_id": lease_id, "period_start": row.period_start,
                "due_date": row.due_date, "amount_due": row.amount_due, "late": label,
                "prior_periods": len(delays), "late_share": l_arr.mean(), "mean_delay": d_arr.mean(),
                "last_delay": d_arr[-1], "last_late": l_arr[-1], "late_last3": l_arr[-3:].sum(),
                "max_delay": d_arr.max(), "open_prior_periods": open_count,
                "late_share_recent_minus_all": l_arr[-3:].mean() - l_arr.mean(),
                "months_into_lease": (row.due_date - row.start_date).days / 30.4,
                "cycle_months": row.payment_cycle_months, "log_rent": np.log1p(row.amount_due / row.payment_cycle_months),
                "year_end_due": int(row.due_date.month in (12, 1)), "custom_due_day": int(not pd.isna(row.due_day))})
    return pd.DataFrame(rows)


@dataclass
class Fitted:
    lr: object
    gbm: object
    cutoff: pd.Timestamp


def split(examples: pd.DataFrame, as_of: pd.Timestamp, test_months: int = 3):
    cutoff = as_of - pd.DateOffset(months=test_months)
    labelled = examples[examples.late.notna()].copy()
    labelled["late"] = labelled.late.astype(int)
    # Training rows must have had their outcome observable before the test window starts.
    train = labelled[labelled.due_date + pd.Timedelta(days=GRACE) < cutoff]
    test = labelled[labelled.due_date >= cutoff]
    return train, test, cutoff


def fit(train: pd.DataFrame):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))
    lr.fit(train[FEATURES], train.late)
    gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, random_state=7)
    gbm.fit(train[FEATURES], train.late)
    return lr, gbm


def reason_codes(lr, row: pd.Series, top: int = 3) -> list[dict]:
    """Per-lease explanation from the logistic model: coefficient x standardised value."""
    scaler, model = lr.named_steps["standardscaler"], lr.named_steps["logisticregression"]
    z = (row[FEATURES].to_numpy(dtype=float) - scaler.mean_) / scaler.scale_
    contrib = z * model.coef_[0]
    order = np.argsort(-contrib)[:top]
    return [{"feature": FEATURES[i], "value": round(float(row[FEATURES[i]]), 2),
             "contribution": round(float(contrib[i]), 3)} for i in order if contrib[i] > 0]


def precision_at_k_by_month(test: pd.DataFrame, score: np.ndarray, k: int = 10) -> float:
    df = test.assign(score=score, month=test.due_date.dt.to_period("M"))
    values = []
    for _, g in df.groupby("month"):
        top = g.sort_values("score", ascending=False).head(k)
        values.append(top.late.mean())
    return float(np.mean(values))


def evaluate() -> dict:
    from sklearn.metrics import roc_auc_score
    periods = load_periods()
    as_of = periods.as_of.iloc[0]
    examples = build_examples(periods)
    train, test, cutoff = split(examples, as_of)
    lr, gbm = fit(train)
    scores = {
        "Rules: late last period (yes/no)": test.last_late.to_numpy() + 1e-3 * test.late_share.to_numpy(),
        "Rules: share of past periods paid late": test.late_share.to_numpy(),
        "Logistic regression": lr.predict_proba(test[FEATURES])[:, 1],
        "Gradient boosting": gbm.predict_proba(test[FEATURES])[:, 1],
    }
    # "Proactive" subset: leases with nothing overdue at scoring time. Those already overdue
    # get an overdue follow-up anyway; the model's real job is to flag the rest early.
    proactive = (test.open_prior_periods == 0).to_numpy()
    rows = {}
    for name, s in scores.items():
        sub = test[proactive]
        rows[name] = {"auc": round(float(roc_auc_score(test.late, s)), 3),
                      "precision_at_10_per_month": round(precision_at_k_by_month(test, s, 10), 3),
                      "proactive_auc": round(float(roc_auc_score(sub.late, s[proactive])), 3),
                      "proactive_precision_at_10_per_month": round(precision_at_k_by_month(sub, s[proactive], 10), 3)}
    # Paired bootstrap: is logistic regression's AUC really different from the best rule?
    rng = np.random.default_rng(11)
    y, base, model = test.late.to_numpy(), scores["Rules: late last period (yes/no)"], scores["Logistic regression"]
    diffs, aucs = [], []
    for _ in range(1000):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        a_model, a_base = roc_auc_score(y[idx], model[idx]), roc_auc_score(y[idx], base[idx])
        diffs.append(a_model - a_base); aucs.append(a_model)
    rows["Logistic regression"]["auc_95ci"] = [round(float(np.percentile(aucs, 2.5)), 3),
                                               round(float(np.percentile(aucs, 97.5)), 3)]
    bootstrap = {"lr_minus_rule_auc_mean": round(float(np.mean(diffs)), 3),
                 "lr_minus_rule_auc_95ci": [round(float(np.percentile(diffs, 2.5)), 3),
                                            round(float(np.percentile(diffs, 97.5)), 3)]}
    coef = lr.named_steps["logisticregression"].coef_[0]
    report = {
        "unit": "one rent period, scored 7 days before due; late = not fully paid by due + 3 days",
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "test_window": f"due dates {cutoff.date()} to {as_of.date()}",
        "test_late_rate": round(float(test.late.mean()), 3), "train_late_rate": round(float(train.late.mean()), 3),
        "proactive_test_rows": int(proactive.sum()),
        "proactive_test_late_rate": round(float(test[proactive].late.mean()), 3),
        "test_months": int(test.due_date.dt.to_period("M").nunique()),
        "results": rows,
        "paired_bootstrap_all_test_rows": bootstrap,
        "logistic_coefficients_standardised": {f: round(float(c), 3) for f, c in sorted(zip(FEATURES, coef), key=lambda x: -abs(x[1]))},
        "features_used": FEATURES,
        "features_excluded_on_purpose": ["tenant name", "business/individual", "email/phone", "city/neighbourhood",
                                         "any demographic or personal attribute"],
    }
    config.MODELS.mkdir(parents=True, exist_ok=True)
    import joblib
    lr_all, gbm_all = fit(examples[examples.late.notna()].astype({"late": int}))  # refit on all labelled for live use
    joblib.dump({"lr": lr_all, "gbm": gbm_all, "features": FEATURES}, config.MODELS / "late_model.joblib")
    return report


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
