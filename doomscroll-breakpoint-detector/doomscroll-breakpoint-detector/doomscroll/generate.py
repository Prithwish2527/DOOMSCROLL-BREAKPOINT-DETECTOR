"""Synthetic stand-in for ``doomscroll_dataset.csv``.

The original CSV described in the paper was not available when this repo was built, so this
module generates a dataset with the *same schema* and with summary statistics calibrated to the
values the paper reports (row/user counts, duration distribution, per-category summaries, the
late-night split and the Pearson correlation matrix).  It is NOT the participants' data and
must not be used to draw behavioural conclusions.  If you have the original file, put it at
``data/doomscroll_dataset.csv`` (or pass ``--data``) and everything else runs unchanged.

Everything is deterministic given ``SEED``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm

from .targets import (APPS, BY_CATEGORY, CATEGORIES, COLUMNS, CORR, DURATION, LATE_NIGHT,
                      STRUCTURE)

SEED = 20260129
Q_LEVELS = np.array([0.0, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99, 1.0])
USER_ICC = 0.40  # strength of the per-user latent effect on session length (repeated measures)

# Output of tools/calibrate_generator.py (re-run that script to refresh these).
GROUP_OF = {"short_video": "high", "social": "high", "news": "high",
            "browser": "low", "productivity": "low", "messaging": "low"}

CALIBRATED = {
    "group_knots": {
        "high": [0.5, 2.0948, 6.9379, 13.013, 29.9929, 47.0985, 56.2051, 69.2971, 98.4274],
        "low": [0.5, 2.0542, 6.0132, 10.8418, 16.8348, 30.9964, 47.7655, 69.4751, 94.8739],
    },
    "cat_scale": {"social": 1, "browser": 1, "short_video": 1.2239, "news": 1.1089, "productivity": 0.9422, "messaging": 0.9565},
    "late_scale": 0.9394,
    "late_shift": 0.5123,
}

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
LATE_HOURS = [23, 0, 1, 2, 3, 4]


def _rows_per_user(rng: np.random.Generator) -> np.ndarray:
    n_users, n_rows = STRUCTURE["n_users"], STRUCTURE["n_rows"]
    lo, hi = STRUCTURE["rows_per_user_min"], STRUCTURE["rows_per_user_max"]
    counts = np.clip(np.round(rng.normal(20, 6.2, n_users)), lo, hi).astype(int)
    counts[np.argmin(counts)] = lo          # make sure the paper's min and max are attained
    counts[np.argmax(counts)] = hi
    pinned = {int(np.argmin(counts)), int(np.argmax(counts))}
    free = np.array([i for i in range(n_users) if i not in pinned])
    while counts.sum() != n_rows:
        i = rng.choice(free)
        if counts.sum() < n_rows and counts[i] < hi - 1:
            counts[i] += 1
        elif counts.sum() > n_rows and counts[i] > lo + 1:
            counts[i] -= 1
    return counts


def draw_structure(seed: int = SEED) -> dict:
    """Everything except session duration and the behavioural measures."""
    rng = np.random.default_rng(seed)
    n = STRUCTURE["n_rows"]
    n_users = STRUCTURE["n_users"]

    counts = _rows_per_user(rng)
    user_idx = rng.permutation(np.repeat(np.arange(n_users), counts))
    user_effect = rng.normal(size=n_users)
    night_pref = rng.normal(size=n_users)
    age_by_user = np.clip(np.round(16 + rng.gamma(2.6, 5.6, n_users)), 16, 65).astype(int)

    cats = np.array([c for c in CATEGORIES for _ in range(BY_CATEGORY[c]["sessions"])])
    cats = rng.permutation(cats)

    w = np.exp(0.8 * night_pref[user_idx])
    late_idx = rng.choice(n, size=LATE_NIGHT["n"], replace=False, p=w / w.sum())
    late = np.zeros(n, dtype=bool)
    late[late_idx] = True

    app = np.empty(n, dtype=object)
    for c in CATEGORIES:
        m = cats == c
        app[m] = rng.choice(APPS[c], size=m.sum(), p=[0.55, 0.45])

    day_p = np.array([0.13, 0.13, 0.13, 0.14, 0.15, 0.17, 0.15])
    day = rng.choice(DAYS, size=n, p=day_p / day_p.sum())

    day_hours = np.arange(5, 23)
    hw = np.array([1, 2, 4, 5, 3, 2, 3, 4, 4, 3, 2, 2, 3, 4, 5, 6, 6, 4], dtype=float)
    hour = np.where(
        late,
        rng.choice(LATE_HOURS, size=n, p=[0.22, 0.28, 0.22, 0.14, 0.09, 0.05]),
        rng.choice(day_hours, size=n, p=hw / hw.sum()),
    )

    sessions_today = np.clip(1 + rng.poisson(1.6, n), 1, 10)
    eps = rng.normal(size=n)
    u = norm.cdf(np.sqrt(USER_ICC) * user_effect[user_idx] + np.sqrt(1 - USER_ICC) * eps)

    return dict(n=n, user_idx=user_idx, age=age_by_user[user_idx], cats=cats, app=app, day=day,
                hour=hour, late=late, sessions_today=sessions_today, u=u, seed=seed)


def raw_durations(struct: dict, params: dict) -> np.ndarray:
    """Continuous (un-rounded) durations, clipped to the paper's observed range."""
    base = np.empty(struct["n"])
    cats = struct["cats"]
    # late-night sessions: nudge the latent quantile upward (changes shape, not just scale)
    u = np.where(struct["late"], 1 - (1 - struct["u"]) ** (1 + params["late_shift"]), struct["u"])
    for g, knots in params["group_knots"].items():
        m = np.array([GROUP_OF[c] == g for c in cats])
        base[m] = PchipInterpolator(Q_LEVELS, np.asarray(knots, dtype=float))(u[m])
    cat_scale = np.array([params["cat_scale"][c] for c in cats])
    late_scale = np.where(struct["late"], params["late_scale"], 1.0)
    return np.clip(base * cat_scale * late_scale, 1, 116)


def _latent(d: np.ndarray, seed: int, R: np.ndarray) -> np.ndarray:
    """Columns with *exact* sample correlation ``R`` against standardised duration ``d`` and
    each other: noise is regressed off ``d``, orthonormalised, then coloured with the Cholesky
    factor of the conditional covariance."""
    n = len(d)
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(n, 4))
    noise -= noise.mean(0)
    noise -= np.outer(d, d @ noise / (d @ d))
    Q, _ = np.linalg.qr(noise)
    Q *= np.sqrt(n)
    r = R[0, 1:]
    L = np.linalg.cholesky(R[1:, 1:] - np.outer(r, r))
    return np.outer(d, r) + Q @ L.T


def _to_units(Z: np.ndarray, cats: np.ndarray) -> np.ndarray:
    """Map latent columns to plausible physical units (location/scale are arbitrary choices
    that leave Pearson correlations unchanged; only the clipping floors perturb them)."""
    events = 15.5 + 5.2 * Z[:, 0]
    msg = cats == "messaging"
    events[msg] = 0.35 * (events[msg] - events[msg].mean()) + BY_CATEGORY["messaging"]["scrolls"]
    for c in CATEGORIES:  # per-category means from Table 2 (messaging scrolls far less)
        if c != "messaging":
            m = cats == c
            events[m] += BY_CATEGORY[c]["scrolls"] - events[m].mean()
    return np.column_stack([
        np.clip(events, 0.5, None),
        np.clip(620 + 190 * Z[:, 1], 40, None),        # px / s
        np.clip(3.4 + 0.80 * Z[:, 2], 0.15, None),     # seconds
        np.clip(0.12 + 0.35 * Z[:, 3], -1.0, 2.5),     # relative change in scroll rate
    ])


def _behaviour(duration: np.ndarray, cats: np.ndarray, seed: int) -> pd.DataFrame:
    """Four behavioural measures whose Pearson correlations with duration (and each other)
    reproduce Figure 3 of the paper.  The scrolls/min column is re-centred per category
    (Table 2), which perturbs its correlations slightly, so its latent targets are corrected
    by a short fixed-point iteration."""
    target = np.asarray(CORR, dtype=float)
    d = (duration - duration.mean()) / duration.std()
    R = target.copy()
    out = None
    for _ in range(8):
        out = _to_units(_latent(d, seed + 1, R), cats)
        X = np.column_stack([duration, out])
        err = target - np.corrcoef(X, rowvar=False)
        if np.abs(err).max() < 0.002:
            break
        R[0, 1] += err[0, 1]; R[1, 0] = R[0, 1]
        for j in (2, 3, 4):
            R[1, j] += err[1, j]; R[j, 1] = R[1, j]
    return pd.DataFrame(out, columns=["scroll_events_per_min", "avg_scroll_speed_px_s",
                                      "avg_pause_between_scrolls_s", "scroll_rate_trend"])


def build_dataframe(seed: int = SEED, params: dict | None = None) -> pd.DataFrame:
    params = params or CALIBRATED
    s = draw_structure(seed)
    dur = np.clip(np.round(raw_durations(s, params)), 1, 116).astype(int)
    dur[np.argmax(dur)] = DURATION["max"]  # anchor the tail at the paper's reported maximum (116)
    beh = _behaviour(dur.astype(float), s["cats"], seed)

    df = pd.DataFrame({
        "session_id": [f"S{i + 1:05d}" for i in range(s["n"])],
        "user_id": [f"U{i + 1:03d}" for i in s["user_idx"]],
        "age": s["age"],
        "app": s["app"],
        "app_category": s["cats"],
        "day_of_week": s["day"],
        "start_hour": s["hour"].astype(int),
        "is_late_night": s["late"].astype(int),
        "session_duration_min": dur,
        "scroll_events_per_min": beh["scroll_events_per_min"].round(2),
        "avg_scroll_speed_px_s": beh["avg_scroll_speed_px_s"].round(1),
        "avg_pause_between_scrolls_s": beh["avg_pause_between_scrolls_s"].round(2),
        "scroll_rate_trend": beh["scroll_rate_trend"].round(3),
        "sessions_today": s["sessions_today"].astype(int),
    })
    return df[COLUMNS]


def main(out: str = "data/doomscroll_dataset.csv", seed: int = SEED) -> pd.DataFrame:
    import os
    df = build_dataframe(seed)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {out}: {df.shape[0]} rows x {df.shape[1]} cols (SYNTHETIC, seed={seed})")
    return df


if __name__ == "__main__":
    main()
