"""SIMULATED impression-level data, used ONLY to smoke-test ``modeling.py``.

The labels come from a hidden logistic rule that this module invents.  Scores computed on
this data say nothing about real viewers and must never be reported as model performance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BANNER = ("SIMULATED DATA - pipeline smoke test only. Not evidence of real-world performance.")


def simulate_impressions(n_users: int = 150, per_user: int = 80, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = n_users * per_user
    user = np.repeat(np.arange(n_users), per_user)
    u_effect = rng.normal(0, 0.6, n_users)[user]

    cut = rng.gamma(4, 3, n)                       # cuts / min
    motion = rng.beta(2, 3, n)
    audio = rng.beta(3, 2, n)
    open_loop = rng.binomial(1, 0.25, n)
    hour = rng.integers(0, 24, n)
    late = ((hour >= 23) | (hour <= 4)).astype(int)
    logit = (-2.4 + 0.07 * (cut - 12) + 1.2 * motion + 0.9 * open_loop + 0.5 * late
             + 0.5 * audio + u_effect)
    y = rng.binomial(1, 1 / (1 + np.exp(-logit)))

    ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(
        np.tile(np.arange(per_user), n_users) * 7 + rng.integers(0, 6, n), unit="h")
    return pd.DataFrame({
        "user_id": [f"U{i:03d}" for i in user],
        "impression_id": [f"I{i:06d}" for i in range(n)],
        "impression_ts": ts.astype(str),
        "video_duration_s": rng.gamma(6, 5, n),
        "cut_density_per_min": cut,
        "avg_shot_length_s": 60 / np.maximum(cut, 1),
        "scene_change_per_min": cut * rng.uniform(0.4, 0.8, n),
        "motion_intensity": motion,
        "audio_energy": audio,
        "speech_rate_wpm": rng.normal(140, 30, n).clip(0),
        "has_speech": rng.binomial(1, 0.7, n),
        "has_music": rng.binomial(1, 0.6, n),
        "open_loop_flag": open_loop,
        "start_hour": hour,
        "sessions_today": rng.integers(1, 8, n),
        "app_category": rng.choice(["short_video", "social", "news"], n, p=[0.5, 0.35, 0.15]),
        "day_of_week": rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], n),
        "y": y,
    })
