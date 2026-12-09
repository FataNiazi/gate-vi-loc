"""Figures and LaTeX tables for the report, from run_experiments.py / run_flight.py outputs.

Reads '<results_dir>/experiments/*.csv' and '<results_dir>/runs/*/' and writes to
'<results_dir>/figures/':

    table_main.tex        ATE (mean +- std over flights) per method and flight category
    stats_main.csv/.tex   paired Wilcoxon signed-rank tests, reference method vs others
    sweep_<exp>.pdf       ATE vs perturbation strength (mean +- std over flights and seeds)
    gap_error.pdf         error vs time since last gate observation, pooled over flights
    flight_<name>_*.pdf   top view and error vs time for flights given with --flights

Usage::

    python scripts/make_figures.py
    python scripts/make_figures.py --reference gate_vio_batch --flights flight-01a-ellipse
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import load_config  # noqa: E402
from src.metrics import Trajectory, error_by_gap, position_errors, time_since_observation  # noqa: E402
from src.pipeline import results_dir  # noqa: E402
from src.plotting import METHOD_STYLE, plot_error_by_gap, plot_error_vs_time, plot_sweep  # noqa: E402

SWEEP_LABELS = {"noise": "label noise sigma [px]", "outliers": "outlier rate",
                "dropout": "blackout length [s]"}


def method_label(m: str) -> str:
    return METHOD_STYLE.get(m, {}).get("label", m)


def main_table(df: pd.DataFrame, out: Path) -> None:
    """ATE table: rows = methods, columns = flight categories, cells = mean +- std."""
    df = df.copy()
    df["category"] = df["control"] + " / " + df["track"]
    cats = ["all"] + sorted(df["category"].unique())
    methods = [m for m in METHOD_STYLE if m in set(df["method"])] + \
              sorted(set(df["method"]) - set(METHOD_STYLE))
    lines = [r"\begin{tabular}{l" + "c" * len(cats) + "}", r"\toprule",
             "Method & " + " & ".join(c.replace("_", r"\_") for c in cats) + r" \\", r"\midrule"]
    print("\nATE position RMSE [cm], mean +- std over flights (n):")
    print(f"  {'method':34s}" + "".join(f"{c:>26s}" for c in cats))

    for m in methods:
        cells, txt = [], []

        for c in cats:
            sel = df[(df["method"] == m) & ((df["category"] == c) | (c == "all"))]["ate_pos_rmse"].dropna() * 100

            if len(sel):
                cells.append(f"${sel.mean():.1f} \\pm {sel.std(ddof=1) if len(sel) > 1 else 0:.1f}$ ({len(sel)})")
                txt.append(f"{sel.mean():.1f} +- {sel.std(ddof=1) if len(sel) > 1 else 0:.1f} ({len(sel)})")
            else:
                cells.append("--")
                txt.append("-")

        lines.append(method_label(m) + " & " + " & ".join(cells) + r" \\")
        print(f"  {method_label(m):34s}" + "".join(f"{t:>26s}" for t in txt))

    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_main.tex").write_text("\n".join(lines) + "\n")


def significance(df: pd.DataFrame, reference: str, out: Path) -> None:
    """Paired Wilcoxon signed-rank test of ATE: reference vs every other method, per flight."""
    piv = df.pivot_table(index="flight", columns="method", values="ate_pos_rmse")

    if reference not in piv:
        print(f"reference method {reference!r} not in results; skipping significance tests")

        return

    rows = []

    for m in piv.columns:
        if m == reference:
            continue

        pair = piv[[reference, m]].dropna()

        if len(pair) < 5:
            rows.append({"method": m, "n": len(pair), "median_diff_cm": np.nan, "p_value": np.nan})
            continue

        diff = (pair[m] - pair[reference]) * 100

        try:
            p = wilcoxon(pair[reference], pair[m]).pvalue
        except ValueError:          # all differences zero
            p = 1.0

        rows.append({"method": m, "n": len(pair), "median_diff_cm": float(diff.median()),
                     "reference_better_in": f"{int((diff > 0).sum())}/{len(pair)}", "p_value": float(p)})

    st = pd.DataFrame(rows)
    st.to_csv(out / "stats_main.csv", index=False)
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             f"Method vs.\\ {method_label(reference)} & $n$ & median diff.\\ [cm] & $p$ \\\\", r"\midrule"]

    for r in rows:
        lines.append(f"{method_label(r['method'])} & {r['n']} & {r['median_diff_cm']:.1f} & {r['p_value']:.3g} \\\\")

    lines += [r"\bottomrule", r"\end{tabular}"]
    (out / "stats_main.tex").write_text("\n".join(lines) + "\n")
    print(f"\npaired Wilcoxon vs {reference} (positive median_diff: reference is better):")
    print(st.to_string(index=False))


def pooled_gap(run_dirs: list[Path], cfg: dict, out: Path) -> None:
    """Error vs time since last observation, pooled over all saved runs."""
    edges = np.asarray(cfg["experiments"]["gap_bins"], dtype=float)
    errs, gaps = {}, []

    for d in run_dirs:
        if not (d / "diagnostics.npz").exists():
            continue

        diag = np.load(d / "diagnostics.npz")
        gt = Trajectory.load(d / "ground_truth.npz")
        gap = time_since_observation(gt.t, diag["num_obs"])
        gaps.append(gap)

        for f in d.glob("*.npz"):
            if f.stem in ("ground_truth", "diagnostics") or "oracle" in f.stem:
                continue

            errs.setdefault(f.stem, []).append(position_errors(Trajectory.load(f), gt))

    if not gaps:
        return

    gap_all = np.concatenate(gaps)
    res = {m: error_by_gap(np.concatenate(e), gap_all, edges) for m, e in errs.items()
           if len(e) == len(gaps)}
    plot_error_by_gap(res, out / "gap_error.pdf",
                      methods=("gate_vio_online", "gate_vio_batch", "pnp"), ylim=(0.05, 5.0))
    (out / "gap_error.json").write_text(json.dumps(res, indent=2))


def flight_figures(name: str, run_root: Path, out: Path) -> None:
    """Top view and error-vs-time figures for one saved run."""
    d = run_root / name

    if not d.exists():
        print(f"no saved run for {name} under {run_root}")

        return

    gt = Trajectory.load(d / "ground_truth.npz")
    trajs = {f.stem: Trajectory.load(f) for f in d.glob("*.npz")
             if f.stem not in ("ground_truth", "diagnostics") and "oracle" not in f.stem}
    diag = np.load(d / "diagnostics.npz")
    plot_error_vs_time(trajs, gt, diag["num_obs"], out / f"flight_{name}_error_vs_time.pdf", name)

    for src in ("topview.pdf",):
        if (d / src).exists():
            (out / f"flight_{name}_{src}").write_bytes((d / src).read_bytes())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    ap.add_argument("--reference", default="gate_vio_batch", help="method for significance tests")
    ap.add_argument("--flights", nargs="*", default=[], help="flights to make per-flight figures for")
    args = ap.parse_args()

    cfg = load_config(args.config)
    exp_dir = results_dir(cfg, "experiments")
    out = results_dir(cfg, "figures")

    main_csv = exp_dir / "main.csv"

    if main_csv.exists():
        df = pd.read_csv(main_csv)
        main_table(df, out)
        significance(df, args.reference, out)
    else:
        print(f"{main_csv} not found; run scripts/run_experiments.py --exp main first")

    for exp, label in SWEEP_LABELS.items():
        f = exp_dir / f"{exp}.csv"

        if f.exists():
            df = pd.read_csv(f)
            df_cm = df.assign(ate_pos_cm=df["ate_pos_rmse"] * 100)
            plot_sweep(df_cm, exp, "ate_pos_cm", out / f"sweep_{exp}.pdf", label,
                       "ATE position RMSE [cm]")
            print(f"wrote {out / f'sweep_{exp}.pdf'}")

    run_root = results_dir(cfg, "runs")
    pooled_gap(sorted(p for p in run_root.iterdir() if p.is_dir()), cfg, out)

    for name in args.flights:
        flight_figures(name, run_root, out)

    print(f"figures and tables in {out}")


if __name__ == "__main__":
    main()
