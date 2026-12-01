"""Command line interface:  python -m doomscroll [run|generate|demo|train] ..."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import pandas as pd

from . import audit, generate, modeling, report
from .simulate import BANNER, simulate_impressions

DEFAULT_DATA = "data/doomscroll_dataset.csv"
PROVENANCE = "data/PROVENANCE.json"


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _generate(path: str, seed: int) -> None:
    generate.main(path, seed)
    prov = {"file": os.path.basename(path), "sha256": _sha256(path), "synthetic": True,
            "generator": "doomscroll.generate", "seed": seed,
            "note": "Synthetic stand-in calibrated to the statistics reported in the paper."}
    if os.path.abspath(path) == os.path.abspath(DEFAULT_DATA):
        with open(PROVENANCE, "w") as f:
            json.dump(prov, f, indent=2)


def _label(path: str) -> str:
    if os.path.exists(PROVENANCE) and os.path.abspath(path) == os.path.abspath(DEFAULT_DATA):
        prov = json.load(open(PROVENANCE))
        if prov.get("sha256") == _sha256(path):
            return f"{path} (SYNTHETIC stand-in, seed {prov['seed']}; see docs/DATA_CARD.md)"
    return f"{path} (external file)"


def cmd_run(a) -> int:
    if not os.path.exists(a.data):
        if os.path.abspath(a.data) != os.path.abspath(DEFAULT_DATA):
            sys.exit(f"error: {a.data} not found")
        print(f"{a.data} not found - generating the synthetic stand-in dataset ...")
        _generate(a.data, generate.SEED)
    df = audit.load(a.data)
    label = _label(a.data)
    res = report.run_all(df, a.out, label)
    s, cmp_ = res["summary"], res["comparison"]
    print(f"\nData      : {label}")
    print(f"Audit     : {s['audit']['n_rows']:,} rows, {s['audit']['n_users']} users, "
          f"{s['audit']['missing_cells']} missing cells, {s['audit']['duplicate_rows']} duplicate rows")
    d = s["duration"]
    print(f"Duration  : mean {d['mean']:.2f} min, median {d['median']:.0f}, P95 {d['p95']:.0f}")
    print(f"Paper     : {s['paper_comparison']['n_within_tolerance']}/"
          f"{s['paper_comparison']['n_metrics']} reported statistics reproduced within tolerance")
    print(f"Readiness : {res['readiness']['verdict']}")
    print(f"\nOutputs   : {a.out}/report.md, summary.json, tables/, figures/")
    return 0


def cmd_generate(a) -> int:
    _generate(a.out, a.seed)
    return 0


def _write_metrics(prefix: str, outdir: str, df: pd.DataFrame, min_recall: float, folds: int) -> None:
    os.makedirs(outdir, exist_ok=True)
    a = modeling.grouped_cv(df, n_splits=folds, min_recall=min_recall)
    b = modeling.chronological_within_user(df, min_recall=min_recall)
    allm = pd.concat([a, b], ignore_index=True)
    allm.to_csv(os.path.join(outdir, f"{prefix}metrics_per_fold.csv"), index=False)
    summ = modeling.summarise(allm)
    summ.to_csv(os.path.join(outdir, f"{prefix}metrics_summary.csv"), index=False)
    show = summ[["protocol", "model", "precision_mean", "recall_mean", "average_precision_mean",
                 "brier_mean", "warnings_per_100_impressions_mean"]]
    print(show.to_string(index=False))


def cmd_demo(a) -> int:
    print(f"*** {BANNER} ***\n")
    df = simulate_impressions(n_users=100, per_user=60)
    _write_metrics("SIMULATED_", a.out, df, a.min_recall, a.folds)
    with open(os.path.join(a.out, "SIMULATED_README.txt"), "w") as f:
        f.write(BANNER + "\nLabels come from a hidden rule invented in doomscroll/simulate.py.\n")
    print(f"\n*** {BANNER} ***\nWrote {a.out}/")
    return 0


def cmd_train(a) -> int:
    df = pd.read_csv(a.data)
    try:
        modeling.validate(df)
    except ValueError as e:
        sys.exit(f"error: {e}")
    _write_metrics("", a.out, df, a.min_recall, a.folds)
    print(f"\nWrote {a.out}/")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m doomscroll", description=__doc__)
    sub = p.add_subparsers(dest="cmd")

    r = sub.add_parser("run", help="audit + EDA + readiness + paper comparison (default)")
    r.add_argument("--data", default=DEFAULT_DATA)
    r.add_argument("--out", default="outputs")
    r.set_defaults(fn=cmd_run)

    g = sub.add_parser("generate", help="(re)generate the synthetic stand-in dataset")
    g.add_argument("--out", default=DEFAULT_DATA)
    g.add_argument("--seed", type=int, default=generate.SEED)
    g.set_defaults(fn=cmd_generate)

    d = sub.add_parser("demo", help="smoke-test the classifier template on SIMULATED data")
    d.add_argument("--out", default="outputs/demo")
    d.add_argument("--min-recall", type=float, default=0.20)
    d.add_argument("--folds", type=int, default=5)
    d.set_defaults(fn=cmd_demo)

    t = sub.add_parser("train", help="run the classifier template on a real impression-level CSV")
    t.add_argument("--data", required=True)
    t.add_argument("--out", default="outputs/model")
    t.add_argument("--min-recall", type=float, default=0.20)
    t.add_argument("--folds", type=int, default=5)
    t.set_defaults(fn=cmd_train)
    return p


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        argv = ["run"]
    args = build_parser().parse_args(argv)
    return args.fn(args)
