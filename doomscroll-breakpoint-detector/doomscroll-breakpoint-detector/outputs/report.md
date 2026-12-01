# Doomscroll Breakpoint Detector: run report

Data: `data/doomscroll_dataset.csv (SYNTHETIC stand-in, seed 20260129; see docs/DATA_CARD.md)`

## 1. Dataset audit

- 6,000 rows x 14 columns; 300 users; 12 apps; 6 categories
- Missing cells: 0; exact duplicate rows: 0; session_id unique: True
- Rows per user: 7-37 (mean 20.0)

## 2. Session duration

Mean 21.36 min (SD 19.58), median 14, P75 32, P90 51, P95 61, range 1-116.

| app_category   |   sessions |   mean_duration_min |   median_duration_min |   q1_duration_min |   q3_duration_min |   mean_scrolls_per_min |
|:---------------|-----------:|--------------------:|----------------------:|------------------:|------------------:|-----------------------:|
| short_video    |       1486 |               25.43 |                    16 |                 9 |                38 |                  17.15 |
| social         |       1978 |               22.17 |                    15 |                 8 |                34 |                  16.58 |
| news           |       1009 |               23.06 |                    15 |                 8 |                35 |                  16.73 |
| browser        |        529 |               15.04 |                    12 |                 7 |                17 |                  15.08 |
| productivity   |        517 |               14.91 |                    10 |                 5 |                17 |                  15.28 |
| messaging      |        481 |               15.8  |                    11 |                 6 |                18 |                   5.52 |

Late-night sessions: 873 (14.55%); mean 28.12 vs 20.21 min (difference 7.91). Descriptive only; users contribute repeated rows, so no p-values are reported.

![sessions by category](figures/fig1_sessions_by_category.png)
![duration by category](figures/fig2_duration_by_category.png)
![correlations](figures/fig3_correlation_matrix.png)

## 3. Supervised-learning readiness

**NOT READY: no supervised pre-play classifier can be validly trained on this file. This is a data-readiness finding, not a model failure.**

| Check | Result |
|---|---|
| has_binary_target_label | NO |
| has_declared_stopping_intention | NO |
| has_video_level_features | NO |

Columns that would leak information into a pre-play model: `session_duration_min, scroll_events_per_min, avg_scroll_speed_px_s, avg_pause_between_scrolls_s, scroll_rate_trend`.

Next data-collection steps:

1. Unit of analysis = user-video impression (not session).
2. Record a stopping intention (planned stop time/duration) BEFORE the session starts.
3. Log video_id and the timestamp each video is presented; log the actual exit time.
4. Define the label up front: y=1 if the user continues past the declared stop after this video (fixed grace interval + attribution rule), else y=0.
5. Add pre-play content features: duration, cut density, shot length, scene changes, motion, audio energy, speech rate, speech/music flags, transcript/caption cues, open-loop flags.
6. Evaluate with GroupKFold (unseen users) and, separately, a chronological within-user split.

No classifier was trained and no predictive performance is claimed.

## 4. Paper vs. this run

56 of 56 reported statistics are within tolerance.

Full list: `tables/paper_vs_this_run.csv`.
