"""Section 2.2 / 3.1 of the paper: structure, completeness and identifier audit."""
from __future__ import annotations

import pandas as pd

from .targets import COLUMNS


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing expected columns: {missing}")
    return df


def run_audit(df: pd.DataFrame) -> dict:
    per_user = df.groupby("user_id").size()
    return {
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "columns": list(df.columns),
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing_cells": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "session_id_unique": bool(df["session_id"].is_unique),
        "n_users": int(df["user_id"].nunique()),
        "n_apps": int(df["app"].nunique()),
        "n_categories": int(df["app_category"].nunique()),
        "rows_per_user_min": int(per_user.min()),
        "rows_per_user_max": int(per_user.max()),
        "rows_per_user_mean": float(per_user.mean()),
        "sessions_per_category": {k: int(v) for k, v in df["app_category"].value_counts().items()},
    }
