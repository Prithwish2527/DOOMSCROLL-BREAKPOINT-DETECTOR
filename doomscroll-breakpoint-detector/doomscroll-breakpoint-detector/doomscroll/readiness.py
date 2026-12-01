"""Section 2.3 / 3.5 of the paper: can this file train the proposed *pre-play* classifier?

The answer for the CSV described in the paper is "no": it has no target label, no stated
stopping intention and no video-level features, and most behavioural columns are only known
during or after a session (temporal leakage).  This module makes that check explicit and
repeatable, so it will start passing as soon as a richer dataset is supplied.
"""
from __future__ import annotations

import pandas as pd

TARGET_NAMES = {"y", "label", "target", "hooked", "is_hooked", "overrun", "hook_label",
                "continued_past_intent", "continued_past_stop"}
INTENT_HINTS = ("declared_stop", "planned_stop", "stopping_intention", "intended_stop",
                "planned_duration", "intent")
VIDEO_HINTS = ("video_id", "video_duration", "cut_", "shot_length", "scene_change", "motion",
               "audio_", "speech", "transcript", "caption", "visual", "open_loop")

# role, available before a video starts?, note
COLUMN_ROLES = {
    "session_id": ("identifier", False, "Record key; never a predictor."),
    "user_id": ("identifier", False, "Use as the grouping key for GroupKFold, not as a feature."),
    "age": ("demographic context", True, "Present before playback, but justify use and audit fairness."),
    "app": ("app context", True, "Known before playback."),
    "app_category": ("app context", True, "Known before playback."),
    "day_of_week": ("temporal context", True, "Known before playback."),
    "start_hour": ("temporal context", True, "Known before playback."),
    "is_late_night": ("temporal context", True, "Derivation undocumented in the paper."),
    "session_duration_min": ("in-session / outcome-like", False,
                             "Only known when the session ends: leaks the outcome."),
    "scroll_events_per_min": ("in-session behaviour", False, "Measured during the session."),
    "avg_scroll_speed_px_s": ("in-session behaviour", False, "Measured during the session."),
    "avg_pause_between_scrolls_s": ("in-session behaviour", False, "Measured during the session."),
    "scroll_rate_trend": ("in-session behaviour", False, "Computed over the session."),
    "sessions_today": ("usage context", True, "Usable only if it counts sessions *before* this one."),
}

NEXT_STEPS = [
    "Unit of analysis = user-video impression (not session).",
    "Record a stopping intention (planned stop time/duration) BEFORE the session starts.",
    "Log video_id and the timestamp each video is presented; log the actual exit time.",
    "Define the label up front: y=1 if the user continues past the declared stop after this "
    "video (fixed grace interval + attribution rule), else y=0.",
    "Add pre-play content features: duration, cut density, shot length, scene changes, motion, "
    "audio energy, speech rate, speech/music flags, transcript/caption cues, open-loop flags.",
    "Evaluate with GroupKFold (unseen users) and, separately, a chronological within-user split.",
]


def _any_col(df: pd.DataFrame, hints: tuple) -> list[str]:
    return [c for c in df.columns if any(h in c.lower() for h in hints)]


def assess(df: pd.DataFrame) -> dict:
    cols = set(df.columns)
    target_cols = sorted(cols & TARGET_NAMES)
    intent_cols = _any_col(df, INTENT_HINTS)
    video_cols = _any_col(df, VIDEO_HINTS)

    roles = []
    for c in df.columns:
        role, pre_play, note = COLUMN_ROLES.get(c, ("unknown", None, "Not covered by the audit."))
        roles.append({"column": c, "role": role, "available_pre_play": pre_play, "note": note})

    leaky = [r["column"] for r in roles if r["available_pre_play"] is False
             and r["role"] != "identifier"]
    usable = [r["column"] for r in roles if r["available_pre_play"] is True]

    checks = {
        "has_binary_target_label": bool(target_cols),
        "has_declared_stopping_intention": bool(intent_cols),
        "has_video_level_features": bool(video_cols),
    }
    ready = all(checks.values())
    return {
        "checks": checks,
        "target_columns_found": target_cols,
        "intent_columns_found": intent_cols,
        "video_columns_found": video_cols,
        "leaky_for_pre_play": leaky,
        "usable_pre_play_context": usable,
        "column_roles": roles,
        "repeated_users": bool(df["user_id"].duplicated().any()) if "user_id" in df else None,
        "ready_for_supervised_pre_play_model": ready,
        "verdict": ("READY: label, intention and video-level features are present."
                    if ready else
                    "NOT READY: no supervised pre-play classifier can be validly trained on this file. "
                    "This is a data-readiness finding, not a model failure."),
        "next_data_collection_steps": NEXT_STEPS,
    }
