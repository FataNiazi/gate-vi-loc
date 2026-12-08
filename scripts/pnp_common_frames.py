"""Fair comparison with PnP: evaluate every method only on the keyframes where PnP succeeded.

PnP's ATE in ``main.csv`` counts only the keyframes where it produced a pose (64% on
autonomous and 80% on piloted flights), so it skips exactly the hard frames, while
Gate-VI-Loc is scored on all of them. This script re-evaluates the saved trajectories in
``<results_dir>/runs/<flight>/`` on the frames where PnP is valid, so all methods are
compared on identical frames. No estimator is re-run.

Outputs (in ``<results_dir>/experiments/`` and ``<results_dir>/figures/``):

    pnp_common_frames.csv     one row per (flight, method): ATE on PnP's frames
    table_pnp_common.tex      mean +- std of ATE RMSE per control mode

Usage::

    python scripts/pnp_common_frames.py
    python scripts/pnp_common_frames.py --methods gate_vio_batch gate_vio_online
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
from src.metrics import Trajectory, ate  # noqa: E402
from src.pipeline import results_dir  # noqa: E402
from src.plotting import METHOD_STYLE  # noqa: E402

DEFAULT_METHODS = ("gate_vio_batch", "gate_vio_smoothed", "gate_vio_online", "pnp")


def subset(traj: Trajectory, mask: np.ndarray) -> Trajectory:
    """
    A trajectory restricted to the keyframes in ``mask``.

    Args:
        traj: A trajectory.
        mask: (K,) bool, keyframes to keep.

    Returns:
        A new Trajectory with only those keyframes.
    """
    return Trajectory(traj.name, traj.t[mask], traj.T_wb[mask], traj.valid[mask])


def evaluate_run(run_dir: Path, methods) -> list[dict]:
    """
    ATE of each method on the keyframes where PnP is valid, for one saved run.

    Args:
        run_dir: ``<results_dir>/runs/<flight>/``.
        methods: Trajectory names to evaluate (files ``<name>.npz``).

    Returns:
        One dict per method found in the run (empty if the run has no PnP trajectory).
    """
    if not (run_dir / "pnp.npz").exists():
        return []
    info = json.loads((run_dir / "metrics.json").read_text())
    gt = Trajectory.load(run_dir / "ground_truth.npz")
    pnp = Trajectory.load(run_dir / "pnp.npz")
    mask = pnp.valid & np.isfinite(pnp.T_wb).all(axis=(1, 2))
    rows = []
    for name in methods:
        path = run_dir / f"{name}.npz"
        if not path.exists() or not mask.any():
            continue
        m = ate(subset(Trajectory.load(path), mask), subset(gt, mask))
        rows.append({"flight": info["flight"], "control": info["control"], "track": info["track"],
                     "method": name, "common_frames": int(mask.sum()),
                     "pnp_coverage": float(mask.mean()), "ate_pos_rmse": m["ate_pos_rmse"],
                     "ate_pos_median": m["ate_pos_median"], "ate_rot_rmse": m["ate_rot_rmse"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), help="trajectories to evaluate")
    ap.add_argument("--reference", default="gate_vio_batch", help="method compared against PnP")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runs = sorted(p for p in results_dir(cfg, "runs").iterdir() if p.is_dir())
    rows = [r for d in runs for r in evaluate_run(d, args.methods)]
    if not rows:
        print(f"no saved runs with a PnP trajectory under {results_dir(cfg, 'runs')}; "
              "run scripts/run_experiments.py --exp main first")
        sys.exit(1)
    df = pd.DataFrame(rows)
    out_csv = results_dir(cfg, "experiments") / "pnp_common_frames.csv"
    df.to_csv(out_csv, index=False)

    # Summary table: mean +- std of ATE RMSE (cm) over flights, per control mode
    groups = ["all"] + sorted(df["control"].unique())
    methods = [m for m in args.methods if m in set(df["method"])]
    print(f"\nATE on PnP's frames, RMSE [cm], mean +- std over flights ({df['flight'].nunique()} flights):")
    print(f"  {'method':30s}" + "".join(f"{g:>20s}" for g in groups))
    lines = [r"\begin{tabular}{l" + "c" * len(groups) + "}", r"\toprule",
             "Method & " + " & ".join(groups) + r" \\", r"\midrule"]
    for m in methods:
        txt, cells = [], []
        for g in groups:
            sel = df[(df["method"] == m) & ((df["control"] == g) | (g == "all"))]["ate_pos_rmse"].dropna() * 100
            sd = sel.std(ddof=1) if len(sel) > 1 else 0.0
            txt.append(f"{sel.mean():.1f} +- {sd:.1f}")
            cells.append(f"${sel.mean():.1f} \\pm {sd:.1f}$")
        label = METHOD_STYLE.get(m, {}).get("label", m)
        print(f"  {label:30s}" + "".join(f"{t:>20s}" for t in txt))
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out_tex = results_dir(cfg, "figures") / "table_pnp_common.tex"
    out_tex.write_text("\n".join(lines) + "\n")

    # Paired Wilcoxon test, reference vs PnP, per control mode
    print(f"\npaired Wilcoxon, {args.reference} vs pnp on identical frames:")
    for g in groups:
        sub = df if g == "all" else df[df["control"] == g]
        piv = sub.pivot_table(index="flight", columns="method", values="ate_pos_rmse")
        if args.reference not in piv or "pnp" not in piv:
            continue
        pair = piv[[args.reference, "pnp"]].dropna()
        better = int((pair[args.reference] < pair["pnp"]).sum())
        p = wilcoxon(pair[args.reference], pair["pnp"]).pvalue if len(pair) >= 5 else float("nan")
        print(f"  {g:12s} {args.reference} better on {better}/{len(pair)} flights, p = {p:.3g}")
    print(f"\nwrote {out_csv}\nwrote {out_tex}")


if __name__ == "__main__":
    main()
