# Doomscroll Breakpoint Detector

Code companion to the research paper *"Doomscroll Breakpoint Detector: Exploratory Analysis of a
Session-Level Dataset and a Proposed Precision-Oriented Pre-Playback Classification Framework"*
(Prithwish Sarkar, 2026; [`docs/`](docs/Doomscroll_Breakpoint_Detector_Research_Paper.docx)).

The paper's conclusion is that the supplied session-level CSV **cannot** train the proposed
"will this video keep you scrolling past your stopping point?" classifier, because it has no label,
no stated stopping intention and no video-level features. So this repo does two things:

1. **Reproduces the paper's analysis:** dataset audit, descriptive statistics, the three figures, and an
   explicit check of whether the data can support the intended classifier (it can't, and the repo says why).
2. **Provides the proposed classifier pipeline for the next dataset version:** grouped and chronological
   evaluation, precision-first threshold selection, baselines, calibration. Ready for when
   impression-level data exists. No performance numbers are claimed anywhere.

> **The bundled dataset is synthetic.** The original `doomscroll_dataset.csv` was not available, so
> `data/doomscroll_dataset.csv` is a stand-in with the same schema, calibrated to the statistics reported in the
> paper. It is not participant data. See [`docs/DATA_CARD.md`](docs/DATA_CARD.md). Have the real file? Put it at
> `data/doomscroll_dataset.csv` and re-run.

## One command

```bash
./run.sh          # or: make run
```

This creates a virtualenv, installs `requirements.txt`, then runs the pipeline. Already have the
dependencies? `python -m doomscroll` does the same thing. It writes everything to `outputs/`:

| Output | What it is |
|---|---|
| `outputs/report.md` | audit, duration/category/late-night summaries, readiness verdict, paper-vs-run table |
| `outputs/figures/` | Figure 1 (sessions per category), Figure 2 (duration by category), Figure 3 (correlation matrix) |
| `outputs/tables/` | Table 2, correlation matrix, `paper_vs_this_run.csv`, `column_roles_and_leakage.csv` |
| `outputs/summary.json` | the same numbers, machine-readable |

Example terminal output:

```
Audit     : 6,000 rows, 300 users, 0 missing cells, 0 duplicate rows
Duration  : mean 21.36 min, median 14, P95 61
Paper     : 56/56 reported statistics reproduced within tolerance
Readiness : NOT READY: no supervised pre-play classifier can be validly trained on this file.
```

![correlations](outputs/figures/fig3_correlation_matrix.png)

## Other commands

```bash
python -m doomscroll generate                 # regenerate the synthetic dataset
python -m doomscroll run --data my.csv        # analyse your own session-level CSV (same 14 columns)
python -m doomscroll demo                     # smoke-test the classifier code on SIMULATED data
python -m doomscroll train --data impressions.csv   # run the classifier template on real impression data
make test                                     # unit tests (stdlib unittest, no extra deps)
```

## The classifier template (`doomscroll/modeling.py`)

Follows Section 2.4 of the paper. It expects **one row per user-video impression** with these columns
(see `SCHEMA` in the file): `user_id`, `impression_id`, `impression_ts`, label `y` (1 = continued past the
declared stop), pre-play content features (`video_duration_s`, `cut_density_per_min`, `avg_shot_length_s`,
`scene_change_per_min`, `motion_intensity`, `audio_energy`, `speech_rate_wpm`, `has_speech`, `has_music`,
`open_loop_flag`) and context (`start_hour`, `sessions_today`, `app_category`, `day_of_week`).

- Baselines: majority class, logistic regression, random forest, gradient boosting.
- Preprocessing is fitted on training data only; identifiers are never features.
- **Protocol A:** `GroupKFold` by user (unseen users). **Protocol B:** chronological within-user split
  (returning users). Reported separately, as the paper recommends.
- The threshold is chosen on a validation split: the highest precision subject to a minimum recall and a minimum
  number of positive predictions. It is not 0.5 and never tuned on the test fold. `cost_threshold(c_fp, c_fn)`
  implements `p > C_FP / (C_FP + C_FN)`.
- Reports precision, recall, F1, average precision, Brier score, confusion matrix and warnings per 100
  impressions. `reliability_table` gives a calibration check.

Pointing `train` at the session-level CSV fails with a message listing the missing columns. That is intended.

`python -m doomscroll demo` runs the same code on data from `doomscroll/simulate.py`, whose labels come from a
hidden rule I made up. Its only purpose is to show the pipeline executes end to end. **Its scores say nothing
about real viewers** and its output files are prefixed `SIMULATED_`.

## Layout

```
doomscroll/
  generate.py     synthetic stand-in dataset (calibrated to the paper)
  targets.py      every statistic quoted in the paper
  audit.py        structure / completeness checks
  eda.py          tables + figures
  readiness.py    label / intention / video-feature / leakage check
  report.py       writes outputs/ and the paper-vs-run comparison
  modeling.py     proposed pre-play classifier pipeline (needs impression-level data)
  simulate.py     SIMULATED impressions for smoke tests only
  cli.py          python -m doomscroll ...
tools/calibrate_generator.py   re-derives the generator constants from the paper's statistics
data/             doomscroll_dataset.csv (synthetic) + PROVENANCE.json
docs/             the paper (.docx) and the data card
tests/            unittest suite
```

## Caveats

- Results on the synthetic file reproduce the paper's *reported summaries*; they are not independent evidence
  for any behavioural finding. The paper's own caveats apply: descriptive patterns, repeated users, no causal claims.
- The tolerances in the paper-vs-run table are my choice (e.g. 0.25 min on category means, 0.02 on correlations).
- `is_late_night` (hours 23-04) and `scroll_rate_trend` definitions are assumptions; the paper does not document them.

## License

Code and the bundled synthetic dataset: [MIT](LICENSE). The paper in `docs/` is included for reference and is the
author's work; change its terms as you see fit.
