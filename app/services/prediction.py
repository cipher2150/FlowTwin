"""Predict SLA breach and remaining time for open cases, with SHAP explanations.

Training rows are *prefixes* of completed cases (the case as it looked after each event), so the model
learns from the same partial information it will see for open cases. SHAP values come from XGBoost's
built-in TreeSHAP (pred_contribs=True), identical to the `shap` package's TreeExplainer.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, mean_absolute_error, roc_auc_score

from app.services import kpis
from app.services.insights import fmt_days, fmt_inr, fmt_value

log = logging.getLogger(__name__)
MIN_CASES = 30
BASE_FEATURES = ["elapsed_days", "events_so_far", "rework_so_far", "last_activity", "month_end_start"]
END_SHARE = 0.05  # an activity that ends at least 5% of cases counts as an end activity


class ModelError(ValueError):
    """The log cannot support a model; the message is shown to the user."""


def prefix_features(df: pd.DataFrame, categorical: list[str], numeric: list[str]) -> pd.DataFrame:
    """One row per event: the state of its case right after that event."""
    g = df.groupby("case_id", sort=False)
    start = g["timestamp"].transform("min")
    feats = pd.DataFrame({
        "case_id": df["case_id"],
        "timestamp": df["timestamp"],
        "elapsed_days": (df["timestamp"] - start).dt.total_seconds() / 86400,
        "events_so_far": g.cumcount() + 1,
        "rework_so_far": df.groupby(["case_id", "activity"]).cumcount().gt(0).groupby(df["case_id"]).cumsum(),
        "last_activity": df["activity"],
        "month_end_start": (start.dt.day > start.dt.days_in_month - 5).astype(int),
    })
    for col in [*categorical, *numeric, "sla_days"]:
        if col in df.columns:
            feats[col] = df[col]
    return feats


def _encode(feats: pd.DataFrame, model: dict) -> pd.DataFrame:
    X = feats.reindex(columns=model["features"]).copy()
    for col, cats in model["categories"].items():
        X[col] = pd.Categorical(X[col], categories=cats)  # unseen values become missing
    for col in X.columns.difference(list(model["categories"])):
        X[col] = pd.to_numeric(X[col], errors="coerce")
    return X


def train(df: pd.DataFrame, cases: pd.DataFrame, source: str, seed: int = 42) -> dict:
    """Train breach classifier + remaining-time regressor on prefixes of completed cases."""
    if len(cases) < MIN_CASES or cases["breached"].nunique() < 2:
        raise ModelError(f"We need at least {MIN_CASES} completed cases, including both on-time and late ones, "
                         "to train a model. This log has too few.")
    categorical, numeric = kpis.attribute_columns(df)
    feats = prefix_features(df, categorical, numeric)
    feats = feats[feats.groupby("case_id").cumcount(ascending=False) > 0]  # the full case is not a prefix
    feats = feats.merge(cases[["case_id", "end", "breached"]], on="case_id")
    feats["remaining_days"] = (feats["end"] - feats["timestamp"]).dt.total_seconds() / 86400

    features = [c for c in feats.columns if c in BASE_FEATURES or c in categorical or c in numeric or c == "sla_days"]
    cat_cols = ["last_activity", *[c for c in categorical if c in features]]
    model = {"features": features, "categories": {c: sorted(feats[c].dropna().astype(str).unique()) for c in cat_cols},
             "source": source, "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
    X = _encode(feats, model)

    rng = np.random.default_rng(seed)
    case_ids = feats["case_id"].unique()
    test_ids = set(rng.choice(case_ids, size=max(1, len(case_ids) // 5), replace=False))
    test = feats["case_id"].isin(test_ids).to_numpy()
    params = {"n_estimators": 250, "max_depth": 4, "learning_rate": 0.06, "subsample": 0.9,
              "tree_method": "hist", "enable_categorical": True, "random_state": seed, "n_jobs": 2}
    clf = xgb.XGBClassifier(**params, eval_metric="logloss").fit(X[~test], feats["breached"][~test])
    reg = xgb.XGBRegressor(**params).fit(X[~test], feats["remaining_days"][~test])

    y_true = feats["breached"][test]
    proba = clf.predict_proba(X[test])[:, 1]
    model.update(clf=clf, reg=reg, metrics={
        "auc": float(roc_auc_score(y_true, proba)) if y_true.nunique() > 1 else None,
        "f1": float(f1_score(y_true, proba >= 0.5)),
        "mae_days": float(mean_absolute_error(feats["remaining_days"][test], reg.predict(X[test]))),
        "train_cases": int(len(case_ids) - len(test_ids)),
        "test_cases": len(test_ids),
    })
    log.info("Trained model on %s: %s", source, model["metrics"])
    return model


def split_open_cases(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Split a log into (completed, open) events: open cases stop at an unusual last activity.

    shortcut: end activities are guessed as those ending >= 5% of cases; upgrade to a user-chosen
    end activity if logs with many rare endings show up.
    """
    last = df.groupby("case_id", sort=False)["activity"].last()
    shares = last.value_counts(normalize=True)
    ends = list(shares.index[shares >= END_SHARE])
    open_ids = last.index[~last.isin(ends)]
    is_open = df["case_id"].isin(open_ids)
    return df[~is_open], df[is_open], ends


def _reason(feature: str, value) -> str:
    if pd.isna(value):
        return f"unknown {feature.replace('_', ' ')}"
    match feature:
        case "elapsed_days":
            return f"already open {fmt_days(value)}"
        case "events_so_far":
            return f"{int(value)} steps so far"
        case "rework_so_far":
            return f"{int(value)} rework loop{'s' if value != 1 else ''} so far"
        case "last_activity":
            return f"currently at '{value}'"
        case "month_end_start":
            return "started in the month-end rush" if value else "started mid-month"
        case "sla_days":
            return f"SLA of {value:g} days"
        case "order_value":
            return f"order value {fmt_inr(value)}"
    return f"{feature.replace('_', ' ')} {fmt_value(feature, value) if isinstance(value, int | float | np.number) else value}"


def score_open_cases(model: dict, open_df: pd.DataFrame) -> pd.DataFrame:
    """Risk, predicted remaining time and top-3 SHAP reasons for each open case, riskiest first."""
    categorical = [c for c in model["categories"] if c != "last_activity"]
    numeric = [c for c in model["features"] if c not in model["categories"] and c not in BASE_FEATURES]
    feats = prefix_features(open_df, categorical, numeric).groupby("case_id", sort=False).tail(1)
    X = _encode(feats, model)
    risk = model["clf"].predict_proba(X)[:, 1]
    contrib = model["clf"].get_booster().predict(xgb.DMatrix(X, enable_categorical=True), pred_contribs=True)[:, :-1]
    reasons = []
    for row, c, p in zip(feats.reindex(columns=model["features"]).itertuples(index=False), contrib, risk, strict=True):
        order = np.argsort(-c if p >= 0.5 else c)[:3]  # features pushing towards the predicted outcome
        picked = [_reason(model["features"][i], row[i]) for i in order if (c[i] > 0) == (p >= 0.5) and abs(c[i]) > 0.02]
        lead = "High risk because" if p >= 0.7 else "Medium risk because" if p >= 0.4 else "Low risk because"
        reasons.append(f"{lead}: {', '.join(picked)}." if picked else "No single factor stands out.")
    out = pd.DataFrame({
        "case_id": feats["case_id"].to_numpy(),
        "last_activity": feats["last_activity"].to_numpy(),
        "elapsed_days": feats["elapsed_days"].to_numpy(),
        "risk": risk,
        "remaining_days": np.clip(model["reg"].predict(X), 0, None),
        "explanation": reasons,
    })
    out["level"] = np.select([out["risk"] >= 0.7, out["risk"] >= 0.4], ["high", "medium"], "low")
    return out.sort_values("risk", ascending=False).reset_index(drop=True)
