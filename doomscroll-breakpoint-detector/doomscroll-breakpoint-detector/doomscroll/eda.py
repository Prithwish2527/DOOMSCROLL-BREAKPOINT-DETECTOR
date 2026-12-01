"""Section 3.2-3.4 of the paper: descriptive statistics and the three figures."""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .targets import CATEGORIES, CORR_VARS  # noqa: E402

DUR = "session_duration_min"
CORR_LABELS = ["Duration", "Scrolls/min", "Scroll speed", "Pause", "Scroll trend"]


def duration_summary(df: pd.DataFrame) -> dict:
    d = df[DUR]
    return {"mean": float(d.mean()), "std": float(d.std()), "median": float(d.median()),
            "p75": float(d.quantile(0.75)), "p90": float(d.quantile(0.90)),
            "p95": float(d.quantile(0.95)), "min": float(d.min()), "max": float(d.max())}


def by_category(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("app_category")
    t = pd.DataFrame({
        "sessions": g.size(),
        "mean_duration_min": g[DUR].mean(),
        "median_duration_min": g[DUR].median(),
        "q1_duration_min": g[DUR].quantile(0.25),
        "q3_duration_min": g[DUR].quantile(0.75),
        "mean_scrolls_per_min": g["scroll_events_per_min"].mean(),
    })
    order = [c for c in CATEGORIES if c in t.index] + [c for c in t.index if c not in CATEGORIES]
    return t.loc[order].round(2)


def late_night(df: pd.DataFrame) -> dict:
    late = df["is_late_night"].astype(bool)
    a, b = df.loc[late, DUR], df.loc[~late, DUR]
    return {"n": int(late.sum()), "share": float(late.mean()),
            "mean_late": float(a.mean()), "median_late": float(a.median()),
            "mean_other": float(b.mean()), "median_other": float(b.median()),
            "mean_diff": float(a.mean() - b.mean())}


def correlations(df: pd.DataFrame) -> pd.DataFrame:
    return df[CORR_VARS].corr(method="pearson").round(3)


def make_figures(df: pd.DataFrame, outdir: str) -> list[str]:
    os.makedirs(outdir, exist_ok=True)
    paths = []

    # Figure 1 - sessions per category
    counts = df["app_category"].value_counts()
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.bar([c.replace("_", " ") for c in counts.index], counts.values, color="#4C78A8")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 15, f"{v:,}", ha="center", fontsize=9)
    ax.set_ylabel("Recorded sessions")
    ax.set_title("Sessions by app category")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    paths.append(os.path.join(outdir, "fig1_sessions_by_category.png"))
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # Figure 2 - duration by category (outliers hidden, as in the paper)
    order = [c for c in CATEGORIES if c in set(df["app_category"])]
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.boxplot([df.loc[df["app_category"] == c, DUR] for c in order],
               tick_labels=[c.replace("_", " ") for c in order], showfliers=False)
    ax.set_xlabel("Application category")
    ax.set_ylabel("Session duration (minutes)")
    ax.set_title("Session duration across application categories")
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
    fig.tight_layout()
    paths.append(os.path.join(outdir, "fig2_duration_by_category.png"))
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)

    # Figure 3 - Pearson correlation heatmap
    C = correlations(df).values
    fig, ax = plt.subplots(figsize=(7, 4.4))
    im = ax.imshow(C, vmin=-1, vmax=1, cmap="viridis")
    ax.set_xticks(range(5), CORR_LABELS, rotation=35, ha="right")
    ax.set_yticks(range(5), CORR_LABELS)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="black" if C[i, j] > 0.3 else "white" if C[i, j] < -0.3 else "black")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    ax.set_title("Correlation among session-level behavioural measures")
    fig.tight_layout()
    paths.append(os.path.join(outdir, "fig3_correlation_matrix.png"))
    fig.savefig(paths[-1], dpi=200)
    plt.close(fig)
    return paths
