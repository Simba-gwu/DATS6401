"""Train and evaluate the next-day high/low demand classifier.

Run from the repository root (needs only files that are committed to git):

    python final_project/server/train_model.py

Input
    final_project/data/processed/daily_trips.parquet   (prepared by the Phase 1 pipeline)

Output (final_project/server/model/)
    demand_model.joblib    the fitted Random Forest and its feature order
    model_metadata.json    version, demand thresholds, splits, hyper-parameters, metrics
    evaluation.json        held-out ROC curves, confusion matrices, calibration bins,
                           feature importance and per-day held-out predictions

Design (all decisions are fixed before looking at the test period):

* One row = one calendar day x one rider category (member or casual).
* Target: was the day's trip count (all bike types) at or above that category's
  demand threshold? The threshold is the MEDIAN daily trip count of that category in
  the TRAINING period only.
* Features are known before the day being predicted (see features.py).
* Chronological split, never shuffled:
    train       2024-01-08 .. 2025-06-30   (starts on day 8 so that every lag exists)
    validation  2025-07-01 .. 2025-12-31   (model selection)
    test        2026-01-01 .. 2026-10-31   (reported once, never used for choices)
* Every fitted step (thresholds, scaler, encoder, models) uses training rows only.
* The Random Forest's settings are chosen by validation log loss and are compared
  with three baselines: majority class, yesterday-persistence and logistic regression.
"""
from __future__ import annotations

import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_LABELS, FEATURES, build_feature_row  # noqa: E402

BASE = Path(__file__).resolve().parent
DATA = BASE.parent / "data" / "processed" / "daily_trips.parquet"
OUT = BASE / "model"
MODEL_VERSION_BASE = "nextday-demand-rf-1.0.0"
SEED = 42
SPLITS = {
    "train": ("2024-01-08", "2025-06-30"),
    "validation": ("2025-07-01", "2025-12-31"),
    "test": ("2026-01-01", "2026-10-31"),
}
DECISION_PROBABILITY = 0.5
RF_GRID = [dict(max_depth=d, min_samples_leaf=l, max_features=f)
           for d in (3, 5, 8, None) for l in (1, 5, 15, 30) for f in ("sqrt", 0.5, 1.0)]


# ------------------------------------------------------------------ data
def load_panel() -> pd.DataFrame:
    raw = pd.read_parquet(DATA, columns=["date", "member_casual", "trips"])
    raw["date"] = pd.to_datetime(raw["date"]).dt.normalize()
    daily = raw.groupby(["date", "member_casual"])["trips"].sum().unstack("member_casual").sort_index()
    full = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    missing = full.difference(daily.index)
    if len(missing):
        raise SystemExit(f"daily_trips has {len(missing)} missing calendar days; lags would be wrong: {missing[:5]}")
    rows = []
    for cat in ("member", "casual"):
        s = daily[cat].astype(float)
        part = pd.DataFrame({
            "date": s.index,
            "rider_category": cat,
            "trips": s.values,
            "prev_day_trips": s.shift(1).values,
            "prev_7day_avg_trips": s.shift(1).rolling(7).mean().values,   # D-7 .. D-1
            "same_weekday_last_week_trips": s.shift(7).values,
        })
        rows.append(part)
    panel = pd.concat(rows, ignore_index=True).dropna().reset_index(drop=True)
    feats = [build_feature_row(d.date(), c, a, b, w) for d, c, a, b, w in zip(
        panel["date"], panel["rider_category"], panel["prev_day_trips"],
        panel["prev_7day_avg_trips"], panel["same_weekday_last_week_trips"])]
    panel = pd.concat([panel[["date", "rider_category", "trips"]], pd.DataFrame(feats)], axis=1)
    panel["split"] = None
    for name, (a, b) in SPLITS.items():
        panel.loc[panel["date"].between(a, b), "split"] = name
    return panel.dropna(subset=["split"]).reset_index(drop=True)


# ------------------------------------------------------------------ metrics
def metrics(y, p, hard=None) -> dict:
    """Classification metrics with 'high demand' as the positive class."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    pred = (p >= DECISION_PROBABILITY).astype(int) if hard is None else np.asarray(hard).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {
        "n": int(len(y)),
        "observed_high_share": round(float(y.mean()), 4),
        "predicted_high_share": round(float(pred.mean()), 4),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else None,
        "brier": float(brier_score_loss(y, np.clip(p, 0, 1))) if hard is None else float((pred != y).mean()),
        "log_loss": float(log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1])) if hard is None else None,
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    return out


def calibration(y, p, n_bins=10) -> dict:
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    bins, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        mean_p, obs = float(p[m].mean()), float(y[m].mean())
        ece += m.sum() / len(y) * abs(mean_p - obs)
        bins.append({"bin_low": round(edges[b], 2), "bin_high": round(edges[b + 1], 2), "n": int(m.sum()),
                     "mean_predicted": round(mean_p, 4), "observed_high_share": round(obs, 4)})
    return {"bins": bins, "expected_calibration_error": round(float(ece), 4)}


def roc_points(y, p, max_points=200) -> dict:
    fpr, tpr, _ = roc_curve(y, p)
    if len(fpr) > max_points:  # thin for transport, keep the ends
        keep = np.unique(np.r_[0, np.linspace(0, len(fpr) - 1, max_points).round().astype(int), len(fpr) - 1])
        fpr, tpr = fpr[keep], tpr[keep]
    return {"fpr": [round(float(v), 4) for v in fpr], "tpr": [round(float(v), 4) for v in tpr]}


def rnd(d):
    if isinstance(d, dict):
        return {k: rnd(v) for k, v in d.items()}
    if isinstance(d, list):
        return [rnd(v) for v in d]
    if isinstance(d, float):
        return round(d, 4)
    return d


# ------------------------------------------------------------------ main
def main() -> None:
    panel = load_panel()
    tr, va, te = (panel[panel["split"] == s].copy() for s in ("train", "validation", "test"))

    # Demand threshold: training-period median per rider category (training rows only).
    thresholds = tr.groupby("rider_category")["trips"].median().to_dict()
    for df in (panel, tr, va, te):
        df["high"] = (df["trips"] >= df["rider_category"].map(thresholds)).astype(int)

    X = {k: df[FEATURES] for k, df in (("train", tr), ("validation", va), ("test", te))}
    Y = {k: df["high"].values for k, df in (("train", tr), ("validation", va), ("test", te))}
    thr_row = {k: df["rider_category"].map(thresholds).values for k, df in
               (("train", tr), ("validation", va), ("test", te))}

    # ---- Random Forest: choose settings on validation log loss
    search = []
    for params in RF_GRID:
        rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1, **params)
        rf.fit(X["train"], Y["train"])
        pv = rf.predict_proba(X["validation"])[:, 1]
        search.append({**{k: (v if v is not None else "None") for k, v in params.items()},
                       "val_log_loss": float(log_loss(Y["validation"], np.clip(pv, 1e-6, 1 - 1e-6), labels=[0, 1])),
                       "val_roc_auc": float(roc_auc_score(Y["validation"], pv))})
    search_df = pd.DataFrame(search).sort_values(["val_log_loss", "val_roc_auc"], ascending=[True, False])
    best = search_df.iloc[0]
    best_params = {"max_depth": None if best["max_depth"] == "None" else int(best["max_depth"]),
                   "min_samples_leaf": int(best["min_samples_leaf"]),
                   "max_features": best["max_features"] if best["max_features"] == "sqrt" else float(best["max_features"])}
    rf = RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1, **best_params)
    rf.fit(X["train"], Y["train"])

    # ---- Baselines (fitted on training rows only)
    majority = DummyClassifier(strategy="prior").fit(X["train"], Y["train"])
    logit = Pipeline([
        ("prep", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["day_of_week", "month"]),
            ("num", StandardScaler(), [f for f in FEATURES if f not in ("day_of_week", "month")]),
        ])),
        ("clf", LogisticRegression(max_iter=5000)),
    ]).fit(X["train"], Y["train"])

    def scores(split):
        x = X[split]
        prev_ratio = x["prev_day_trips"].values / thr_row[split]
        return {
            "random_forest": (rf.predict_proba(x)[:, 1], None),
            "logistic_regression": (logit.predict_proba(x)[:, 1], None),
            # Persistence: "tomorrow is high if yesterday was high". Its ROC uses yesterday's
            # trips relative to the threshold as the score; it outputs no probability.
            "persistence": (prev_ratio, (prev_ratio >= 1).astype(int)),
            "majority_class": (majority.predict_proba(x)[:, 1], majority.predict(x)),
        }

    results, curves = {}, {}
    for split in ("train", "validation", "test"):
        results[split] = {}
        for name, (p, hard) in scores(split).items():
            results[split][name] = metrics(Y[split], p, hard)
        if split == "test":
            curves = {name: roc_points(Y[split], p) for name, (p, _) in scores(split).items()
                      if name != "majority_class"}

    # Per-category test metrics for the Random Forest
    p_test = rf.predict_proba(X["test"])[:, 1]
    p_val = rf.predict_proba(X["validation"])[:, 1]
    by_cat = {}
    for split, df, p in (("validation", va, p_val), ("test", te, p_test)):
        by_cat[split] = {}
        for cat in ("member", "casual"):
            m = (df["rider_category"] == cat).values
            by_cat[split][cat] = metrics(df["high"].values[m], p[m])

    # Feature importance: permutation on the held-out test rows (ROC-AUC drop) + impurity
    perm = permutation_importance(rf, X["test"], Y["test"], scoring="roc_auc", n_repeats=30, random_state=SEED)
    importance = sorted([{
        "feature": f, "label": FEATURE_LABELS[f],
        "permutation_mean": float(perm.importances_mean[i]), "permutation_std": float(perm.importances_std[i]),
        "impurity": float(rf.feature_importances_[i]),
    } for i, f in enumerate(FEATURES)], key=lambda r: -r["permutation_mean"])

    # Per-day held-out predictions (validation + test) for the client's timeline chart
    held = pd.concat([va.assign(p_high=p_val), te.assign(p_high=p_test)])
    held_rows = [{"date": d.strftime("%Y-%m-%d"), "rider_category": c, "split": s, "trips": int(t),
                  "observed_high": int(h), "p_high": round(float(p), 4)}
                 for d, c, s, t, h, p in zip(held["date"], held["rider_category"], held["split"],
                                             held["trips"], held["high"], held["p_high"])]

    # ---- Save
    OUT.mkdir(parents=True, exist_ok=True)
    data_hash = hashlib.sha256(DATA.read_bytes()).hexdigest()[:12]
    version = f"{MODEL_VERSION_BASE}+data.{data_hash}"
    joblib.dump({"model": rf, "features": FEATURES, "model_version": version}, OUT / "demand_model.joblib",
                compress=3)

    split_info = {}
    for name, df in (("train", tr), ("validation", va), ("test", te)):
        split_info[name] = {"start": SPLITS[name][0], "end": SPLITS[name][1], "rows": int(len(df)),
                            "days": int(df["date"].nunique()),
                            "high_share": {c: round(float(df.loc[df.rider_category == c, "high"].mean()), 4)
                                           for c in ("member", "casual")}}
    meta = {
        "model_version": version,
        "model_type": "RandomForestClassifier",
        "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "training_data": {"file": "final_project/data/processed/daily_trips.parquet", "sha256_prefix": data_hash,
                          "first_date": str(panel["date"].min().date()), "last_date": str(panel["date"].max().date())},
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
        "target": {
            "name": "high_demand",
            "definition": ("A day is 'high demand' for a rider category when that category's trips that day "
                           "(all bike types, rides attributed to their start date) are at or above the "
                           "category's median daily trips in the training period (2024-01-08 to 2025-06-30)."),
            "thresholds": {c: {"value": float(v), "units": f"trips per day ({c} riders, all bike types)"}
                           for c, v in thresholds.items()},
        },
        "decision_rule": f"Classify as high demand when the predicted probability of high demand is >= {DECISION_PROBABILITY}.",
        "decision_probability": DECISION_PROBABILITY,
        "features": [{"name": f, "label": FEATURE_LABELS[f]} for f in FEATURES],
        "splits": split_info,
        "hyperparameters": {"n_estimators": 500, "random_state": SEED, **best_params,
                            "selected_by": "lowest validation log loss over a 48-setting grid"},
        "metrics": rnd(results),
        "metrics_by_category": rnd(by_cat),
        "valid_input_range": {"date_min": "2024-01-08", "date_max": "2027-12-31",
                              "max_trips": 100000},
        "limitations": [
            "No weather input. Rain, heat, snow and storms move daily ridership strongly, and the model cannot see them.",
            "The model learns from 2024 to mid-2025. Ridership patterns changed later (casual trips in 2026 were well below 2024), so the probability can be miscalibrated for later periods.",
            "Thresholds are fixed medians from the training period, so the share of 'high' days differs between periods.",
            "Trips are counted, not people. Member and casual are payment categories, not trip purposes.",
            "Probabilities come from the share of trees voting 'high'; check the calibration chart before reading them as exact frequencies.",
            "Predictions describe association with past patterns, not causes.",
        ],
    }
    evaluation = {
        "model_version": version,
        "held_out_split": "test",
        "roc_curves_test": curves,
        "calibration": {"validation": calibration(Y["validation"], p_val), "test": calibration(Y["test"], p_test)},
        "feature_importance": rnd(importance),
        "hyperparameter_search": rnd(search_df.head(10).to_dict(orient="records")),
        "held_out_predictions": held_rows,
    }
    (OUT / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (OUT / "evaluation.json").write_text(json.dumps(evaluation), encoding="utf-8")

    # ---- Console summary
    print(f"Model version: {version}")
    print("Thresholds (training median, trips/day):", {k: float(v) for k, v in thresholds.items()})
    for s, info in split_info.items():
        print(f"  {s:<10} {info['start']} .. {info['end']}  rows={info['rows']}  high share={info['high_share']}")
    print("Chosen RF settings:", best_params)
    cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "brier", "log_loss"]
    for split in ("validation", "test"):
        print(f"\n{split.upper()}")
        print(pd.DataFrame({k: {c: v[c] for c in cols} for k, v in results[split].items()}).T.round(3).to_string())
    print("\nRF test by category:")
    print(pd.DataFrame({c: {k: v[k] for k in cols + ['observed_high_share']} for c, v in by_cat["test"].items()}).T.round(3).to_string())
    print("\nTest calibration ECE:", evaluation["calibration"]["test"]["expected_calibration_error"])
    print("Permutation importance (test ROC-AUC drop):")
    for r in importance:
        print(f"  {r['feature']:<30} {r['permutation_mean']:.4f} ± {r['permutation_std']:.4f}")


if __name__ == "__main__":
    main()
