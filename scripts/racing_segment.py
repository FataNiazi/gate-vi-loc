"""Racing-segment evaluation: re-score the saved runs up to the last gate passage.

On piloted flights the recording continues for several seconds after the drone has
passed its last gate. With no gate in view the estimate drifts (up to ~4.5 m), which
inflates the whole-flight ATE. This script re-evaluates the saved trajectories in
``<results_dir>/runs/<flight>/`` on the racing segment of each flight as well, and
reports it next to the whole-flight numbers. No estimator is re-run.

Racing segment = the keyframes from the first keyframe up to and including the last
gate passage of the ground truth (``src.metrics.gate_passages``). A passage falls
between two keyframes, so the segment ends at the first keyframe at or after it.
Whole-flight and racing ATE are both computed here with ``src.metrics.ate`` from the
same files, so they come from one code path. Each method keeps its own valid mask
inside the segment (PnP is scored only where it produced a pose, as in ``main.csv``).

Outputs (in ``<results_dir>/experiments/`` and ``<results_dir>/figures/``):

    racing_segment.csv    one row per (flight, method): seconds trimmed at the end,
                          racing ATE (RMSE, median, max) and whole-flight ATE RMSE (m)
    table_racing.tex      booktabs tabular: mean +- std of ATE RMSE (cm), whole flight
                          and racing segment, autonomous and piloted

It also prints the segment of every flight, mean +- std of ATE RMSE per control mode,
paired Wilcoxon tests on the racing segment, and a check of the whole-flight
gate_vio_batch ATE against ``<results_dir>/experiments/main.csv``.

Usage::

    python scripts/racing_segment.py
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

from src.data import load_config, load_flight  # noqa: E402
from src.metrics import Trajectory, ate, gate_passages  # noqa: E402
from src.pipeline import results_dir  # noqa: E402
from src.plotting import METHOD_STYLE  # noqa: E402

METHOD_ORDER = ("gate_vio_batch", "gate_vio_smoothed", "gate_vio_online", "gate_vio_oracle_batch",
                "gate_vio_oracle_smoothed", "gate_vio_oracle_online", "pnp", "imu_only")
TABLE_ROWS = (("gate_vio_batch", "Gate-VI-Loc smoothed (batch)"),
              ("gate_vio_smoothed", "Gate-VI-Loc smoothed (iSAM2)"),
              ("gate_vio_online", "Gate-VI-Loc online (iSAM2)"),
              ("gate_vio_oracle_batch", "Gate-VI-Loc oracle assoc. (batch)"),
              ("pnp", "Per-frame PnP"))
TESTS = (("gate_vio_batch", "pnp"), ("gate_vio_batch", "gate_vio_online"))
GROUPS = ("all", "autonomous", "piloted")
NOT_METHODS = ("ground_truth", "diagnostics")
WARN_TRIM_S = 10.0          # warn if more than this is cut from the end of a flight
WARN_FRACTION = 0.5         # warn if the racing segment is shorter than this part of the flight
MAIN_CSV_TOL = 1e-6         # whole-flight ATE must match main.csv to this (m)


def subset(traj: Trajectory, mask: np.ndarray) -> Trajectory:
    """
    A trajectory restricted to the keyframes in ``mask``, valid flags included.

    Args:
        traj: A trajectory.
        mask: (K,) bool, keyframes to keep.

    Returns:
        A new Trajectory with only those keyframes.
    """
    return Trajectory(traj.name, traj.t[mask], traj.T_wb[mask], traj.valid[mask])


def racing_end(t: np.ndarray, passage_times: np.ndarray) -> int:
    """
    Index of the last keyframe of the racing segment.

    Args:
        t: Keyframe times (K,), increasing.
        passage_times: Gate passage times (P,), sorted, P >= 1.

    Returns:
        Index of the first keyframe at or after the last passage (the last keyframe if
        the passage is after it).
    """
    return int(min(np.searchsorted(t, passage_times[-1], side="left"), len(t) - 1))


def evaluate_run(run_dir: Path, cfg: dict) -> tuple[dict | None, list[dict]]:
    """
    Whole-flight and racing-segment ATE of every method in one saved run.

    Args:
        run_dir: ``<results_dir>/runs/<flight>/``.
        cfg: Loaded config (to find the flight's gate map).

    Returns:
        ``(segment, rows)``: a dict describing the racing segment and one dict per
        method, or ``(None, [])`` if the ground truth passes no gate.
    """
    info = json.loads((run_dir / "metrics.json").read_text())
    gt = Trajectory.load(run_dir / "ground_truth.npz")
    gates = load_flight(run_dir.name, cfg, frames=False).gates
    times, idx = gate_passages(gt, gates)
    if len(times) == 0:
        print(f"WARNING {run_dir.name}: the ground truth passes no gate; flight skipped")
        return None, []
    t = gt.t
    end = racing_end(t, times)
    mask = np.arange(len(t)) <= end
    segment = {"flight": run_dir.name, "control": info["control"], "track": info["track"],
               "duration_s": float(t[-1] - t[0]), "racing_s": float(t[end] - t[0]),
               "trimmed_s": float(t[-1] - t[end]), "num_passages": len(times),
               "last_gate": gates.names[idx[-1]], "last_passage_t": float(times[-1])}
    rows = []
    for path in sorted(run_dir.glob("*.npz")):
        if path.stem in NOT_METHODS:
            continue
        est = Trajectory.load(path)
        whole = ate(est, gt)
        racing = ate(subset(est, mask), subset(gt, mask))
        rows.append({"flight": run_dir.name, "control": info["control"], "track": info["track"],
                     "method": path.stem, "trimmed_s": segment["trimmed_s"],
                     "racing_ate_pos_rmse": racing["ate_pos_rmse"],
                     "racing_ate_pos_median": racing["ate_pos_median"],
                     "racing_ate_pos_max": racing["ate_pos_max"],
                     "whole_ate_pos_rmse": whole["ate_pos_rmse"],
                     "duration_s": segment["duration_s"], "racing_s": segment["racing_s"],
                     "num_passages": segment["num_passages"],
                     "racing_coverage": racing["coverage"], "whole_coverage": whole["coverage"]})
    return segment, rows


def in_group(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Rows of one control mode ("all" keeps every row)."""
    return df if group == "all" else df[df["control"] == group]


def mean_std_cm(values: pd.Series) -> tuple[float, float, int]:
    """Mean, sample std (0 for a single value) and count of ATE values in m, as cm."""
    v = values.dropna() * 100
    return (float(v.mean()) if len(v) else np.nan, float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v))


def print_segments(seg: pd.DataFrame) -> None:
    """Per-flight racing segment, seconds trimmed per control mode, and sanity warnings."""
    print("racing segment per flight (first keyframe to the last ground-truth gate passage):")
    print(f"  {'flight':24s} {'control':>10s} {'duration':>9s} {'last passage':>18s} {'trimmed':>8s} {'kept':>6s}")
    for r in seg.itertuples():
        print(f"  {r.flight:24s} {r.control:>10s} {r.duration_s:8.1f}s {r.last_gate:>8s} {r.last_passage_t:7.2f}s "
              f"{r.trimmed_s:7.2f}s {r.racing_s / r.duration_s:6.1%}")
    print("\nseconds trimmed at the end of the flight (mean, min, max):")
    for g in GROUPS:
        s = in_group(seg, g)["trimmed_s"]
        print(f"  {g:12s} mean {s.mean():5.2f} s, min {s.min():5.2f} s, max {s.max():5.2f} s  ({len(s)} flights)")
    bad = seg[(seg["trimmed_s"] > WARN_TRIM_S) | (seg["racing_s"] < WARN_FRACTION * seg["duration_s"])]
    for r in bad.itertuples():
        print(f"WARNING {r.flight}: {r.trimmed_s:.1f} s trimmed, racing segment is "
              f"{r.racing_s / r.duration_s:.0%} of the flight")
    if bad.empty:
        print(f"  no flight has more than {WARN_TRIM_S:g} s trimmed or a segment under {WARN_FRACTION:.0%} of the flight")


def print_ate_table(df: pd.DataFrame, methods: list[str]) -> None:
    """Mean +- std of whole-flight and racing ATE RMSE (cm) per control mode and method."""
    print("\nATE position RMSE [cm], mean +- std over flights, whole flight / racing segment:")
    head = "".join(f"{g} ({in_group(df, g)['flight'].nunique()})".rjust(40) for g in GROUPS)
    print(f"  {'method':34s}{head}")
    print(f"  {'':34s}" + f"{'whole':>20s}{'racing':>20s}" * len(GROUPS))
    for m in methods:
        cells = []
        for g in GROUPS:
            sub = in_group(df[df["method"] == m], g)
            for col in ("whole_ate_pos_rmse", "racing_ate_pos_rmse"):
                mu, sd, _ = mean_std_cm(sub[col])
                cells.append(f"{mu:.1f} +- {sd:.1f}")
        label = METHOD_STYLE.get(m, {}).get("label", m)
        print(f"  {label:34s}" + "".join(f"{c:>20s}" for c in cells))


def print_wilcoxon(df: pd.DataFrame) -> None:
    """Paired Wilcoxon signed-rank tests of racing ATE RMSE per control mode."""
    print("\npaired Wilcoxon signed-rank test, racing-segment ATE RMSE (better = lower):")
    piv_all = df.pivot_table(index="flight", columns="method", values="racing_ate_pos_rmse")
    control = df.groupby("flight")["control"].first()
    for a, b in TESTS:
        if a not in piv_all or b not in piv_all:
            print(f"  {a} vs {b}: missing in the runs, skipped")
            continue
        print(f"  {a} vs {b}")
        for g in GROUPS:
            pair = piv_all.loc[control.index if g == "all" else control.index[control == g], [a, b]].dropna()
            diff_cm = (pair[b] - pair[a]) * 100
            try:
                p = wilcoxon(pair[a], pair[b]).pvalue if len(pair) >= 5 else float("nan")
            except ValueError:      # all differences zero
                p = 1.0
            print(f"    {g:12s} {a} better on {int((diff_cm > 0).sum())}/{len(pair)} flights, p = {p:.3g}"
                  f"  (median {b} - {a}: {diff_cm.median():+.1f} cm)")


def write_table(df: pd.DataFrame, path: Path) -> None:
    """
    Booktabs tabular of ATE RMSE (cm), whole flight and racing segment per control mode.

    Args:
        df: Rows from ``evaluate_run``.
        path: Output ``.tex`` file.
    """
    modes = ("autonomous", "piloted")
    n = {g: in_group(df, g)["flight"].nunique() for g in modes}
    lines = [r"% ATE position RMSE [cm], mean $\pm$ std over flights "
             f"(autonomous n = {n['autonomous']}, piloted n = {n['piloted']}).",
             "% Whole = whole flight; Racing = first keyframe to the last ground-truth gate passage.",
             "% Written by scripts/racing_segment.py.",
             r"\begin{tabular}{lcccc}", r"\toprule",
             r" & \multicolumn{2}{c}{Autonomous} & \multicolumn{2}{c}{Piloted} \\",
             r"\cmidrule(lr){2-3} \cmidrule(lr){4-5}",
             r"Method & Whole & Racing & Whole & Racing \\", r"\midrule"]
    for m, label in TABLE_ROWS:
        cells = []
        for g in modes:
            sub = in_group(df[df["method"] == m], g)
            for col in ("whole_ate_pos_rmse", "racing_ate_pos_rmse"):
                mu, sd, k = mean_std_cm(sub[col])
                cells.append(f"${mu:.1f} \\pm {sd:.1f}$" if k else "--")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def check_main_csv(df: pd.DataFrame, path: Path, method: str = "gate_vio_batch") -> bool:
    """
    Compare the whole-flight ATE RMSE computed here with ``main.csv``.

    Args:
        df: Rows from ``evaluate_run``.
        path: ``<results_dir>/experiments/main.csv``.
        method: The method that must match to ``MAIN_CSV_TOL``.

    Returns:
        True if every flight of ``method`` is in ``main.csv`` and matches.
    """
    if not path.exists():
        print(f"\n{path} not found; whole-flight check skipped")
        return False
    main = pd.read_csv(path)
    if "experiment" in main:
        main = main[main["experiment"] == "main"]
    ref = main.groupby(["flight", "method"])["ate_pos_rmse"].first()
    ours = df.set_index(["flight", "method"])["whole_ate_pos_rmse"]
    common = ours.index.intersection(ref.index)
    diff = (ours[common] - ref[common]).abs()
    sel = diff[diff.index.get_level_values("method") == method]
    n_ours = int((df["method"] == method).sum())
    ok = len(sel) == n_ours and bool((sel <= MAIN_CSV_TOL).all())
    print(f"\nwhole-flight ATE RMSE vs {path.name}:")
    print(f"  {method}: {len(sel)}/{n_ours} flights found, max |diff| = {sel.max():.1e} m "
          f"-> {'OK' if ok else 'MISMATCH'} (tolerance {MAIN_CSV_TOL:g} m)")
    print(f"  all methods: {len(common)}/{len(ours)} (flight, method) pairs found, max |diff| = {diff.max():.1e} m")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    runs = sorted(p for p in results_dir(cfg, "runs").iterdir() if (p / "ground_truth.npz").exists())
    segments, rows = [], []
    for d in runs:
        seg, r = evaluate_run(d, cfg)
        if seg is not None:
            segments.append(seg)
            rows += r
    if not rows:
        print(f"no saved runs under {results_dir(cfg, 'runs')}; run scripts/run_experiments.py --exp main first")
        sys.exit(1)
    seg, df = pd.DataFrame(segments), pd.DataFrame(rows)
    methods = [m for m in METHOD_ORDER if m in set(df["method"])] + sorted(set(df["method"]) - set(METHOD_ORDER))
    df["method"] = pd.Categorical(df["method"], categories=methods, ordered=True)
    df = df.sort_values(["flight", "method"]).reset_index(drop=True)
    df["method"] = df["method"].astype(str)

    print_segments(seg)
    print_ate_table(df, methods)
    print_wilcoxon(df)
    ok = check_main_csv(df, results_dir(cfg, "experiments") / "main.csv")

    out_csv = results_dir(cfg, "experiments") / "racing_segment.csv"
    df.to_csv(out_csv, index=False)
    out_tex = results_dir(cfg, "figures") / "table_racing.tex"
    write_table(df, out_tex)
    print(f"\nwrote {out_csv}\nwrote {out_tex}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
