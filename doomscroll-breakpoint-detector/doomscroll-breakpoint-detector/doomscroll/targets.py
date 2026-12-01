"""Summary statistics reported in the research paper (Sarkar, 2026).

These are used for two things only:
  1. calibrating the synthetic stand-in dataset (see ``tools/calibrate_generator.py``), and
  2. printing a "paper vs. this run" comparison so a reader can see how closely
     the outputs reproduce the published tables.

Nothing here is a model result: the paper reports no classifier performance.
"""

CATEGORIES = ["short_video", "social", "news", "browser", "productivity", "messaging"]

APPS = {
    "short_video": ["TikTok", "YouTube Shorts"],
    "social": ["Instagram", "X"],
    "news": ["Google News", "Inshorts"],
    "browser": ["Chrome", "Safari"],
    "productivity": ["Gmail", "Notion"],
    "messaging": ["WhatsApp", "Telegram"],
}

COLUMNS = [
    "session_id", "user_id", "age", "app", "app_category", "day_of_week",
    "start_hour", "is_late_night", "session_duration_min", "scroll_events_per_min",
    "avg_scroll_speed_px_s", "avg_pause_between_scrolls_s", "scroll_rate_trend",
    "sessions_today",
]

# Table 1 / Section 3.1
STRUCTURE = {
    "n_rows": 6000, "n_cols": 14, "n_users": 300, "n_apps": 12, "n_categories": 6,
    "rows_per_user_min": 7, "rows_per_user_max": 37, "rows_per_user_mean": 20.0,
    "missing_cells": 0, "duplicate_rows": 0,
}

# Section 3.2
DURATION = {"mean": 21.39, "std": 19.39, "median": 14, "p75": 31, "p90": 51, "p95": 62,
            "min": 1, "max": 116}

# Table 2 (+ quartiles read off Figure 2)
BY_CATEGORY = {
    "short_video":  {"sessions": 1486, "mean": 25.32, "median": 17, "scrolls": 17.15, "q1": 8, "q3": 40},
    "social":       {"sessions": 1978, "mean": 22.27, "median": 14, "scrolls": 16.58, "q1": 8, "q3": 34},
    "news":         {"sessions": 1009, "mean": 23.15, "median": 15, "scrolls": 16.73, "q1": 8, "q3": 34},
    "browser":      {"sessions": 529,  "mean": 15.11, "median": 11, "scrolls": 15.08, "q1": 6, "q3": 17},
    "productivity": {"sessions": 517,  "mean": 14.88, "median": 11, "scrolls": 15.28, "q1": 6, "q3": 17},
    "messaging":    {"sessions": 481,  "mean": 15.85, "median": 11, "scrolls": 5.52,  "q1": 6, "q3": 18},
}

# Section 3.3
LATE_NIGHT = {"n": 873, "share": 0.1455, "mean_late": 28.06, "median_late": 21,
              "mean_other": 20.26, "median_other": 13, "mean_diff": 7.80}

# Figure 3 (all ten pairwise values; first row/column also stated in Section 3.4)
CORR_VARS = ["session_duration_min", "scroll_events_per_min", "avg_scroll_speed_px_s",
             "avg_pause_between_scrolls_s", "scroll_rate_trend"]
CORR = [
    [1.000, 0.539, 0.757, -0.731, 0.692],
    [0.539, 1.000, 0.620, -0.600, 0.630],
    [0.757, 0.620, 1.000, -0.830, 0.720],
    [-0.731, -0.600, -0.830, 1.000, -0.700],
    [0.692, 0.630, 0.720, -0.700, 1.000],
]
