"""Reference implementation of the paper's *proposed* pre-play classifier (Section 2.4).

IMPORTANT: this cannot be run on ``doomscroll_dataset.csv`` - that file has no label, no
stated intention and no video-level features.  It expects the NEXT dataset version:
one row per user-video impression with the columns listed in ``SCHEMA`` below.

Design choices taken from the paper
  * baselines: majority-class predictor, logistic regression, random forest, gradient boosting
  * preprocessing is fitted on training data only (it lives inside the sklearn Pipeline)
  * ``user_id`` / ``impression_id`` are never features; ``user_id`` is the CV grouping key
  * protocol A: GroupKFold            -> performance on UNSEEN users (cold start)
  * protocol B: chronological split   -> performance for RETURNING users (personalisation)
  * threshold is chosen on a validation split (max precision s.t. a minimum recall and a
    minimum number of positive predictions), never assumed to be 0.5 and never tuned on test
  * metrics: precision (primary), recall, F1, average precision, Brier score, confusion matrix
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SCHEMA = {
    "id": ["user_id", "impression_id"],
    "time": "impression_ts",                       # sortable timestamp (ISO string or number)
    "label": "y",                                  # 1 = continued past declared stop, 0 = stopped
    "content_numeric": ["video_duration_s", "cut_density_per_min", "avg_shot_length_s",
                        "scene_change_per_min", "motion_intensity", "audio_energy",
                        "speech_rate_wpm", "has_speech", "has_music", "open_loop_flag"],
    "context_numeric": ["start_hour", "sessions_today"],
    "context_categorical": ["app_category", "day_of_week"],
}
NUMERIC = SCHEMA["content_numeric"] + SCHEMA["context_numeric"]
CATEGORICAL = SCHEMA["context_categorical"]


def validate(df: pd.DataFrame) -> None:
    required = SCHEMA["id"] + [SCHEMA["time"], SCHEMA["label"]] + NUMERIC + CATEGORICAL
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "This is not an impression-level dataset. Missing columns: "
            f"{missing}\nThe session-level doomscroll_dataset.csv cannot train the pre-play "
            "classifier (no label / intention / video features). See `python -m doomscroll run`.")
    if not set(df[SCHEMA["label"]].dropna().unique()) <= {0, 1}:
        raise ValueError("label column 'y' must be binary (0/1)")


def candidate_models(seed: int = 0) -> dict:
    return {
        "majority_baseline": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=2000),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                n_jobs=-1, random_state=seed),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=seed),
    }


def make_pipeline(model) -> Pipeline:
    pre = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    return Pipeline([("pre", pre), ("model", model)])


def cost_threshold(c_fp: float, c_fn: float) -> float:
    """Predict positive when p > C_FP / (C_FP + C_FN)   (paper, Section 2.4)."""
    return c_fp / (c_fp + c_fn)


def pick_threshold(y_val, p_val, min_recall: float = 0.20, min_positive_predictions: int = 10,
                   fallback: float = 0.5) -> float:
    """Highest-precision threshold on validation data subject to a recall floor and a minimum
    number of positive predictions (so one lucky example cannot define the operating point)."""
    y_val, p_val = np.asarray(y_val), np.asarray(p_val)
    if len(np.unique(y_val)) < 2 or np.ptp(p_val) == 0:
        return fallback
    prec, rec, thr = precision_recall_curve(y_val, p_val)
    prec, rec = prec[:-1], rec[:-1]
    n_pos_pred = np.array([(p_val >= t).sum() for t in thr])
    ok = (rec >= min_recall) & (n_pos_pred >= min_positive_predictions)
    if not ok.any():
        return fallback
    best = np.flatnonzero(ok & (prec >= prec[ok].max() - 1e-12))
    return float(thr[best[0]])  # lowest threshold among ties -> most recall at equal precision


def score(y_true, p, threshold: float) -> dict:
    y_true = np.asarray(y_true)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "average_precision": average_precision_score(y_true, p) if y_true.min() != y_true.max() else np.nan,
        "brier": brier_score_loss(y_true, p),
        "threshold": threshold, "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_test": int(len(y_true)), "positive_rate": float(y_true.mean()),
        "warnings_per_100_impressions": 100.0 * float(pred.mean()),
    }


def _fit_eval(model, tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, min_recall: float) -> dict:
    y = SCHEMA["label"]
    pipe = make_pipeline(model).fit(tr[NUMERIC + CATEGORICAL], tr[y])
    thr = pick_threshold(va[y], pipe.predict_proba(va[NUMERIC + CATEGORICAL])[:, 1], min_recall)
    return score(te[y], pipe.predict_proba(te[NUMERIC + CATEGORICAL])[:, 1], thr)


def grouped_folds(df: pd.DataFrame, n_splits: int = 5):
    """Yield (train_idx, test_idx); every user's rows land entirely in train OR test."""
    yield from GroupKFold(n_splits=n_splits).split(df, groups=df["user_id"])


def grouped_cv(df: pd.DataFrame, n_splits: int = 5, min_recall: float = 0.20, seed: int = 0) -> pd.DataFrame:
    """Protocol A - unseen users. All rows of a user stay in one fold (GroupKFold); an inner
    grouped split of the training users supplies the validation set for threshold selection."""
    validate(df)
    rows = []
    for name, model in candidate_models(seed).items():
        for k, (tr_i, te_i) in enumerate(grouped_folds(df, n_splits)):
            tr, te = df.iloc[tr_i], df.iloc[te_i]
            inner = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + k)
            a, b = next(inner.split(tr, groups=tr["user_id"]))
            rows.append({"protocol": "grouped_kfold", "model": name, "fold": k,
                         **_fit_eval(model, tr.iloc[a], tr.iloc[b], te, min_recall)})
    return pd.DataFrame(rows)


def chronological_split(df: pd.DataFrame, test_frac: float = 0.30, val_frac: float = 0.20):
    """Per user: earliest impressions -> train, next block -> validation (threshold), latest
    block -> test.  Within every user, train < validation < test in time."""
    d = df.copy()
    d["_t"] = pd.to_datetime(d[SCHEMA["time"]], errors="coerce")
    if d["_t"].isna().any():            # numeric timestamps
        d["_t"] = pd.to_numeric(d[SCHEMA["time"]])
    d = d.sort_values(["user_id", "_t"])
    rank = d.groupby("user_id").cumcount() / d.groupby("user_id")["user_id"].transform("size")
    te = d[rank >= 1 - test_frac]
    rest = d[rank < 1 - test_frac]
    r2 = rank[rest.index] / (1 - test_frac)
    return rest[r2 < 1 - val_frac], rest[r2 >= 1 - val_frac], te


def chronological_within_user(df: pd.DataFrame, test_frac: float = 0.30, val_frac: float = 0.20,
                              min_recall: float = 0.20, seed: int = 0) -> pd.DataFrame:
    """Protocol B - returning users (see ``chronological_split``)."""
    validate(df)
    tr, va, te = chronological_split(df, test_frac, val_frac)
    rows = []
    for name, model in candidate_models(seed).items():
        rows.append({"protocol": "chronological_within_user", "model": name, "fold": 0,
                     **_fit_eval(model, tr, va, te, min_recall)})
    return pd.DataFrame(rows)


def summarise(metrics: pd.DataFrame) -> pd.DataFrame:
    cols = ["precision", "recall", "f1", "average_precision", "brier",
            "warnings_per_100_impressions"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        agg = metrics.groupby(["protocol", "model"])[cols].agg(["mean", "std"]).round(3)
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()


def reliability_table(y_true, p, bins: int = 10) -> pd.DataFrame:
    """Calibration check: mean predicted probability vs observed frequency per bin."""
    d = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(p)})
    d["bin"] = pd.cut(d["p"], np.linspace(0, 1, bins + 1), include_lowest=True)
    out = d.groupby("bin", observed=True).agg(n=("y", "size"), mean_predicted=("p", "mean"),
                                              observed_rate=("y", "mean"))
    return out.round(3).reset_index()
