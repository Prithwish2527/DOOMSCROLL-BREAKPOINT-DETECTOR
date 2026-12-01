"""Re-derive ``doomscroll.generate.CALIBRATED`` from the paper's reported statistics.

Fits the base quantile function of session duration plus per-category and late-night scale
factors so that the synthetic durations reproduce the means, medians, quartiles and
percentiles quoted in the paper.  Run:  python tools/calibrate_generator.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from doomscroll.generate import SEED, draw_structure, raw_durations  # noqa: E402
from doomscroll.targets import BY_CATEGORY, CATEGORIES, DURATION, LATE_NIGHT  # noqa: E402

STRUCT = draw_structure(SEED)
V0 = 0.5
FIXED_CATS = ("social", "browser")  # one reference category per shape group (scale degeneracy)
FREE_CATS = [c for c in CATEGORIES if c not in FIXED_CATS]


def _knots(inc: np.ndarray) -> list:
    return np.concatenate([[V0], V0 + np.cumsum(np.exp(inc))]).tolist()


def unpack(theta: np.ndarray) -> dict:
    cat_scale = {c: 1.0 for c in FIXED_CATS}
    cat_scale.update({c: float(np.exp(t)) for c, t in zip(FREE_CATS, theta[16:20])})
    return {"group_knots": {"high": _knots(theta[:8]), "low": _knots(theta[8:16])},
            "cat_scale": cat_scale, "late_scale": float(np.exp(theta[20])), "late_shift": float(np.exp(theta[21]))}


def residuals(theta: np.ndarray) -> np.ndarray:
    p = unpack(theta)
    d = raw_durations(STRUCT, p)
    cats, late = STRUCT["cats"], STRUCT["late"]
    r = [
        (d.mean() - DURATION["mean"]) / 0.10,
        (d.std() - DURATION["std"]) / 0.12,
        (np.median(d) - DURATION["median"]) / 0.35,
        (np.percentile(d, 75) - DURATION["p75"]) / 0.45,
        (np.percentile(d, 90) - DURATION["p90"]) / 0.6,
        (np.percentile(d, 95) - DURATION["p95"]) / 0.4,
        (d.max() - DURATION["max"]) / 3.0,
        (d[late].mean() - LATE_NIGHT["mean_late"]) / 0.15,
        (np.median(d[late]) - LATE_NIGHT["median_late"]) / 0.5,
        (d[~late].mean() - LATE_NIGHT["mean_other"]) / 0.12,
        (np.median(d[~late]) - LATE_NIGHT["median_other"]) / 0.4,
    ]
    for c in CATEGORIES:
        t, x = BY_CATEGORY[c], d[cats == c]
        r += [(x.mean() - t["mean"]) / 0.12, (np.median(x) - t["median"]) / 0.4,
              (np.percentile(x, 25) - t["q1"]) / 0.5, (np.percentile(x, 75) - t["q3"]) / 0.6]
    return np.array(r)


def main() -> None:
    hi0 = [V0, 1.5, 5.0, 14.0, 31.0, 51.0, 62.0, 85.0, 110.0]
    lo0 = [V0, 1.5, 4.0, 10.0, 16.0, 28.0, 45.0, 70.0, 100.0]
    theta0 = np.concatenate([np.log(np.diff(hi0)), np.log(np.diff(lo0)),
                             np.zeros(4), [np.log(1.3), np.log(0.3)]])
    sol = least_squares(residuals, theta0, method="trf", diff_step=1e-3, max_nfev=2000,
                        xtol=1e-10, ftol=1e-10)
    p = unpack(sol.x)
    p["group_knots"] = {g: [round(v, 4) for v in k] for g, k in p["group_knots"].items()}
    p["cat_scale"] = {k: round(v, 4) for k, v in p["cat_scale"].items()}
    p["late_scale"] = round(p["late_scale"], 4)
    p["late_shift"] = round(p["late_shift"], 4)
    print("cost:", round(sol.cost, 3), "| nfev:", sol.nfev)
    print("CALIBRATED =", json.dumps(p, indent=4))


if __name__ == "__main__":
    main()
