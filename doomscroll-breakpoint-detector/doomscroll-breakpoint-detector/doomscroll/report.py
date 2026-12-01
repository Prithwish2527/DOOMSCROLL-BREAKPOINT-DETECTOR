"""Write tables, figures, a paper-vs-run comparison and a Markdown report to ``outputs/``."""
from __future__ import annotations

import json
import os

import pandas as pd

from . import audit as audit_mod
from . import eda, readiness
from .targets import BY_CATEGORY, CATEGORIES, CORR, DURATION, LATE_NIGHT, STRUCTURE


def _row(metric: str, paper, got, tol) -> dict:
    diff = got - paper
    return {"metric": metric, "paper": paper, "this_run": round(float(got), 3),
            "abs_diff": round(float(abs(diff)), 3), "tolerance": tol,
            "within_tolerance": bool(abs(diff) <= tol)}


def compare_with_paper(df: pd.DataFrame, au: dict, dur: dict, cat: pd.DataFrame,
                       late: dict, corr: pd.DataFrame) -> pd.DataFrame:
    rows = [
        _row("rows", STRUCTURE["n_rows"], au["n_rows"], 0),
        _row("columns", STRUCTURE["n_cols"], au["n_cols"], 0),
        _row("distinct users", STRUCTURE["n_users"], au["n_users"], 0),
        _row("distinct apps", STRUCTURE["n_apps"], au["n_apps"], 0),
        _row("app categories", STRUCTURE["n_categories"], au["n_categories"], 0),
        _row("rows/user min", STRUCTURE["rows_per_user_min"], au["rows_per_user_min"], 0),
        _row("rows/user max", STRUCTURE["rows_per_user_max"], au["rows_per_user_max"], 0),
        _row("missing cells", 0, au["missing_cells"], 0),
        _row("duplicate rows", 0, au["duplicate_rows"], 0),
    ]
    for k, tol in [("mean", 0.15), ("std", 0.4), ("median", 1), ("p75", 1.5), ("p90", 1.5),
                   ("p95", 1.5), ("min", 0), ("max", 0)]:
        rows.append(_row(f"duration {k} (min)", DURATION[k], dur[k], tol))
    for c in CATEGORIES:
        t = BY_CATEGORY[c]
        if c not in cat.index:
            continue
        rows += [_row(f"{c} sessions", t["sessions"], cat.loc[c, "sessions"], 0),
                 _row(f"{c} mean duration", t["mean"], cat.loc[c, "mean_duration_min"], 0.25),
                 _row(f"{c} median duration", t["median"], cat.loc[c, "median_duration_min"], 1.5),
                 _row(f"{c} mean scrolls/min", t["scrolls"], cat.loc[c, "mean_scrolls_per_min"], 0.05)]
    rows += [_row("late-night sessions", LATE_NIGHT["n"], late["n"], 0),
             _row("late-night mean duration", LATE_NIGHT["mean_late"], late["mean_late"], 0.25),
             _row("other mean duration", LATE_NIGHT["mean_other"], late["mean_other"], 0.25),
             _row("late-night median duration", LATE_NIGHT["median_late"], late["median_late"], 1.5),
             _row("other median duration", LATE_NIGHT["median_other"], late["median_other"], 1.5)]
    for i in range(5):
        for j in range(i + 1, 5):
            rows.append(_row(f"corr({eda.CORR_LABELS[i]}, {eda.CORR_LABELS[j]})",
                             CORR[i][j], corr.values[i][j], 0.02))
    return pd.DataFrame(rows)


def _md_table(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False) if hasattr(df, "to_markdown") and _has_tabulate() \
        else _fallback_md(df)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def _fallback_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def run_all(df: pd.DataFrame, outdir: str = "outputs", data_label: str = "") -> dict:
    os.makedirs(os.path.join(outdir, "tables"), exist_ok=True)
    au = audit_mod.run_audit(df)
    dur = eda.duration_summary(df)
    cat = eda.by_category(df)
    late = eda.late_night(df)
    corr = eda.correlations(df)
    ready = readiness.assess(df)
    cmp_ = compare_with_paper(df, au, dur, cat, late, corr)
    figs = eda.make_figures(df, os.path.join(outdir, "figures"))

    cat.to_csv(os.path.join(outdir, "tables", "table2_by_category.csv"))
    corr.to_csv(os.path.join(outdir, "tables", "correlation_matrix.csv"))
    cmp_.to_csv(os.path.join(outdir, "tables", "paper_vs_this_run.csv"), index=False)
    pd.DataFrame(ready["column_roles"]).to_csv(
        os.path.join(outdir, "tables", "column_roles_and_leakage.csv"), index=False)

    summary = {"data": data_label, "audit": au, "duration": dur, "late_night": late,
               "readiness": {k: v for k, v in ready.items() if k != "column_roles"},
               "paper_comparison": {"n_metrics": int(len(cmp_)),
                                    "n_within_tolerance": int(cmp_["within_tolerance"].sum())}}
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    n_ok, n_all = int(cmp_["within_tolerance"].sum()), len(cmp_)
    off = cmp_[~cmp_["within_tolerance"]]
    md = [
        "# Doomscroll Breakpoint Detector: run report", "",
        f"Data: `{data_label}`", "",
        "## 1. Dataset audit", "",
        f"- {au['n_rows']:,} rows x {au['n_cols']} columns; {au['n_users']} users; "
        f"{au['n_apps']} apps; {au['n_categories']} categories",
        f"- Missing cells: {au['missing_cells']}; exact duplicate rows: {au['duplicate_rows']}; "
        f"session_id unique: {au['session_id_unique']}",
        f"- Rows per user: {au['rows_per_user_min']}-{au['rows_per_user_max']} "
        f"(mean {au['rows_per_user_mean']:.1f})", "",
        "## 2. Session duration", "",
        f"Mean {dur['mean']:.2f} min (SD {dur['std']:.2f}), median {dur['median']:.0f}, "
        f"P75 {dur['p75']:.0f}, P90 {dur['p90']:.0f}, P95 {dur['p95']:.0f}, "
        f"range {dur['min']:.0f}-{dur['max']:.0f}.", "",
        _md_table(cat.reset_index()), "",
        f"Late-night sessions: {late['n']} ({late['share']:.2%}); mean {late['mean_late']:.2f} vs "
        f"{late['mean_other']:.2f} min (difference {late['mean_diff']:.2f}). "
        "Descriptive only; users contribute repeated rows, so no p-values are reported.", "",
        "![sessions by category](figures/fig1_sessions_by_category.png)",
        "![duration by category](figures/fig2_duration_by_category.png)",
        "![correlations](figures/fig3_correlation_matrix.png)", "",
        "## 3. Supervised-learning readiness", "",
        f"**{ready['verdict']}**", "",
        "| Check | Result |", "|---|---|",
        *[f"| {k} | {'yes' if v else 'NO'} |" for k, v in ready["checks"].items()], "",
        f"Columns that would leak information into a pre-play model: "
        f"`{', '.join(ready['leaky_for_pre_play'])}`.", "",
        "Next data-collection steps:", "",
        *[f"{i}. {s}" for i, s in enumerate(ready["next_data_collection_steps"], 1)], "",
        "No classifier was trained and no predictive performance is claimed.", "",
        "## 4. Paper vs. this run", "",
        f"{n_ok} of {n_all} reported statistics are within tolerance.", "",
    ]
    if len(off):
        md += ["Outside tolerance:", "", _md_table(off), ""]
    md += ["Full list: `tables/paper_vs_this_run.csv`.", ""]
    with open(os.path.join(outdir, "report.md"), "w") as f:
        f.write("\n".join(md))
    return {"summary": summary, "comparison": cmp_, "figures": figs, "readiness": ready}
