# Data card: `data/doomscroll_dataset.csv`

## Provenance: read this first

**The file in this repository is synthetic.** The research paper analyses a 6,000-row file called
`doomscroll_dataset.csv`, but that file was not available when this repository was assembled. The
paper itself says its collection protocol, dates, consent procedure and whether it is synthetic
or real are undocumented. To keep the repo runnable, `doomscroll/generate.py` produces a stand-in with
the **same 14-column schema** and with summary statistics **calibrated to the numbers the paper
reports**.

It is not the participants' data. Do not use it to draw conclusions about real people. If you have the
original CSV, drop it at `data/doomscroll_dataset.csv` (or run `python -m doomscroll run --data
path/to/file.csv`); the audit, figures and paper-vs-run table work on it unchanged, and the last
table doubles as a reproduction check against the paper.

Licence: MIT, same as the code. Generated with seed `20260129` (`data/PROVENANCE.json` holds the file hash).

## What was calibrated to the paper

| Paper statistic | Handling |
|---|---|
| 6,000 rows, 14 columns, 300 users, 12 apps, 6 categories | exact |
| rows per user: min 7, max 37, mean 20.0 | exact |
| sessions per category (Table 2) | exact |
| 873 late-night rows (14.55%) | exact |
| duration: mean, SD, median, P75/P90/P95, min, max | fitted (see `outputs/tables/paper_vs_this_run.csv`) |
| per-category mean/median duration and quartiles (Table 2, Figure 2) | fitted |
| late vs other mean/median duration | fitted |
| mean scrolls/min per category (Table 2) | exact by construction |
| 10 pairwise Pearson correlations (Figure 3) | within about 0.002 |

Fitting: `tools/calibrate_generator.py` solves for a monotone quantile function per category group plus
per-category and late-night scale factors with a least-squares fit, and writes the constants stored in
`doomscroll/generate.py`.

## Columns

| Column | Type | Notes |
|---|---|---|
| `session_id` | str | `S00001`..`S06000` |
| `user_id` | str | `U001`..`U300`; users repeat (7-37 rows each) |
| `age` | int | constant per user, 18-62 (invented) |
| `app`, `app_category` | str | 12 apps in 6 categories: short_video, social, news, browser, productivity, messaging |
| `day_of_week` | str | Mon..Sun |
| `start_hour` | int | 0-23 |
| `is_late_night` | 0/1 | **assumption:** hours 23-04. The paper does not document its rule |
| `session_duration_min` | int | 1-116 |
| `scroll_events_per_min` | float | |
| `avg_scroll_speed_px_s` | float | |
| `avg_pause_between_scrolls_s` | float | |
| `scroll_rate_trend` | float | **assumption:** relative change in scroll rate over the session (+0.2 = 20% faster). Undocumented in the paper |
| `sessions_today` | int | 1-10 |

## Things the generator invents (not in the paper)

App names within a category, age, day-of-week and hour distributions, `sessions_today`, units and
scales of the four behavioural measures, a per-user latent effect on session length (so rows from
one user are correlated, as the paper warns), and the fact that category assignment is independent of user.
None of these are reported in the paper, so none are validated against it.

## What this dataset cannot do (same as the original, per the paper)

No target label, no stated stopping intention, no video-level features; several columns are measured
during or after a session and would leak into a pre-play model. See `outputs/report.md`, section 3.
