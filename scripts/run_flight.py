"""Run all methods on one flight, save trajectories and metrics, and plot the results.

Outputs go to '<results_dir>/runs/<flight>/':

    <method>.npz           trajectories (see metrics.Trajectory)
    ground_truth.npz       ground truth at the keyframe times
    diagnostics.npz        Gate-VI-Loc observation counts, biases, runtimes
    metrics.json           ATE/RPE per method and run information
    gap.json               error vs time since the last gate observation
    topview.pdf, error_vs_time.pdf, error_by_gap.pdf

Usage::

    python scripts/run_flight.py flight-01a-ellipse
    python scripts/run_flight.py flight-01a-ellipse --t-start 5 --t-end 15 --verbose
    python scripts/run_flight.py flight-01a-ellipse --methods imu_only gate_vio --no-batch
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import load_config  # noqa: E402
from src.pipeline import (ALL_METHODS, gap_analysis, prepare_flight, results_dir,  # noqa: E402
                          run_methods, save_run)
from src.plotting import plot_error_by_gap, plot_error_vs_time, plot_topview  # noqa: E402


def print_table(metrics: dict) -> None:
    """
    Print the main metrics of every method as a table.
    
    """
    cols = [("ate_pos_rmse", "ATE pos [m]", 100.0, "{:9.1f} cm"), ("ate_rot_rmse", "ATE rot", 1.0, "{:7.2f} deg"),
            ("rpe_pos_rmse_1.0s", "RPE 1s", 100.0, "{:8.1f} cm"), ("coverage", "coverage", 100.0, "{:7.0f} %"),
            ("runtime_ms_mean", "ms/kf", 1.0, "{:7.1f}")]
    print(f"  {'method':28s}" + "".join(f"{h:>14s}" for _, h, _, _ in cols))

    for name, m in metrics.items():
        if "ate_pos_rmse" not in m:
            continue

        row = ""

        for key, _, scale, fmt in cols:
            v = m.get(key)
            row += f"{fmt.format(v * scale):>14s}" if v is not None and v == v else f"{'-':>14s}"

        print(f"  {name:28s}{row}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flight", help="flight name, e.g. flight-01a-ellipse")
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    ap.add_argument("--methods", nargs="+", default=None, choices=ALL_METHODS,
                    help="methods to run (default: experiments.main_methods)")
    ap.add_argument("--association", choices=["predicted", "gt"], default=None,
                    help="override association.mode for gate_vio")
    ap.add_argument("--t-start", type=float, default=None, help="process from this time (s)")
    ap.add_argument("--t-end", type=float, default=None, help="process until this time (s)")
    ap.add_argument("--keyframe-hz", type=float, default=None, help="override keyframe_hz")
    ap.add_argument("--no-batch", action="store_true", help="skip the batch LM re-solve")
    ap.add_argument("--covariance", action="store_true", help="store online covariances (for NEES)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)

    if args.association:
        cfg["association"]["mode"] = args.association

    if args.keyframe_hz:
        cfg["keyframe_hz"] = args.keyframe_hz

    if args.covariance:
        cfg.setdefault("covariance", {})["online"] = True

    if args.t_start is not None or args.t_end is not None:
        cfg["time_window"] = [args.t_start if args.t_start is not None else -1e9,
                              args.t_end if args.t_end is not None else 1e9]

    methods = args.methods or cfg["experiments"]["main_methods"]

    flight, camera = prepare_flight(args.flight, cfg)
    print(flight.summary())
    run = run_methods(flight, camera, cfg, methods=methods,
                      batch=False if args.no_batch else None, verbose=args.verbose)
    print_table(run.metrics)

    out = results_dir(cfg, "runs", flight.name)
    save_run(run, flight, out, extra={"methods": list(methods), "config_association": cfg["association"]["mode"]})
    title = f"{flight.name} ({flight.info.control}, {flight.info.track})"
    shown = {k: v for k, v in run.trajectories.items() if "oracle" not in k}
    plot_topview(shown, run.gt, flight.gates, out / "topview.pdf", title)

    if run.vio is not None:
        gap = gap_analysis(run, cfg)
        (out / "gap.json").write_text(json.dumps(gap, indent=2))
        plot_error_vs_time(shown, run.gt, run.vio.num_obs, out / "error_vs_time.pdf", title)
        plot_error_by_gap({k: gap[k] for k in shown}, out / "error_by_gap.pdf", title)

    print(f"  results written to {out}")


if __name__ == "__main__":
    main()
