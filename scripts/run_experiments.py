"""Run the report's experiments over many flights and write one CSV per experiment.

Experiments (config ``experiments``):

    main       all ``main_methods`` on every flight, clean labels. Also saves each
               flight's run to ``<results_dir>/runs/<flight>/`` (as run_flight.py does).
    noise      Gaussian pixel noise on the labels, ``pixel_noise_levels`` x ``seeds``
    outliers   random-pixel outliers, ``outlier_rates`` x ``seeds``
    dropout    detection blackouts of ``dropout_seconds`` every ``dropout_period`` s

Each CSV row is one (flight, method, parameter value, seed) with all metrics from
``metrics.summarize``. Output: ``<results_dir>/experiments/<experiment>.csv``.

Usage::

    python scripts/run_experiments.py --exp main
    python scripts/run_experiments.py --exp noise outliers dropout --workers 4
    python scripts/run_experiments.py --exp main --flights flight-01a-ellipse flight-03a-ellipse
    python scripts/run_experiments.py --exp noise outliers dropout --no-batch --seeds 0 1 2

``--no-batch`` skips the batch LM re-solve (400-600 s per piloted flight); report
``gate_vio_smoothed`` instead, which is within ~1 cm of batch on every main-experiment
flight. ``--seeds`` overrides ``experiments.seeds``.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import load_config  # noqa: E402
from src.graph import default_keyframes  # noqa: E402
from src.perturb import add_dropout, add_outliers, add_pixel_noise  # noqa: E402
from src.pipeline import (gap_analysis, prepare_flight, results_dir, run_methods,  # noqa: E402
                          save_run, select_flights)

EXPERIMENTS = ("main", "noise", "outliers", "dropout")
SWEEPS = {"noise": "pixel_noise_levels", "outliers": "outlier_rates", "dropout": "dropout_seconds"}


def _rows(run, flight, experiment: str, param_value, seed) -> list[dict]:
    rows = []
    for method, m in run.metrics.items():
        if "ate_pos_rmse" not in m:
            continue
        rows.append({"experiment": experiment, "flight": flight.name, "control": flight.info.control,
                     "track": flight.info.track, "method": method, "param_value": param_value,
                     "seed": seed, "num_keyframes": len(run.keyframes),
                     "keyframes_with_obs": float((run.vio.num_obs > 0).mean()) if run.vio is not None else np.nan,
                     **m})
    return rows


def run_flight_experiments(name: str, cfg: dict, experiments: list[str]) -> dict[str, list[dict]]:
    """
    All requested experiments for one flight (runs in a worker process).

    Args:
        name: Flight name.
        cfg: Full config dict.
        experiments: Subset of EXPERIMENTS.

    Returns:
        dict: experiment -> list of CSV rows.
    """
    warnings.simplefilter("default")
    out = {e: [] for e in experiments}
    flight, camera = prepare_flight(name, cfg)
    exp_cfg = cfg["experiments"]
    base_frames = default_keyframes(flight, cfg)

    if "main" in experiments:
        run = run_methods(flight, camera, cfg, methods=exp_cfg["main_methods"], frames=base_frames)
        out["main"] += _rows(run, flight, "main", 0, 0)
        run_dir = results_dir(cfg, "runs", flight.name)
        save_run(run, flight, run_dir, extra={"methods": list(exp_cfg["main_methods"])})
        if run.vio is not None:
            import json
            (run_dir / "gap.json").write_text(json.dumps(gap_analysis(run, cfg)))

    for exp in experiments:
        if exp == "main":
            continue
        for value in exp_cfg[SWEEPS[exp]]:
            for seed in exp_cfg["seeds"]:
                rng = np.random.default_rng(1000 * seed + 17)
                if exp == "noise":
                    frames = add_pixel_noise(base_frames, float(value), rng)
                elif exp == "outliers":
                    frames = add_outliers(base_frames, float(value), flight.info.image_size, rng)
                else:
                    frames = add_dropout(base_frames, float(value), float(exp_cfg["dropout_period"]), rng)
                run = run_methods(flight, camera, cfg, methods=exp_cfg["sweep_methods"], frames=frames)
                out[exp] += _rows(run, flight, exp, value, seed)
                if float(value) == 0.0:
                    break   # the unperturbed setting is deterministic: one seed is enough
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", nargs="+", default=["main"], choices=list(EXPERIMENTS) + ["all"])
    ap.add_argument("--flights", nargs="+", default=None,
                    help="'test' (default), 'tune', 'all' or explicit flight names")
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes")
    ap.add_argument("--no-batch", action="store_true", help="skip the batch LM re-solve")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help="override experiments.seeds")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.no_batch:
        cfg.setdefault("batch", {})["enabled"] = False
    if args.seeds is not None:
        cfg["experiments"]["seeds"] = args.seeds
    experiments = list(EXPERIMENTS) if "all" in args.exp else args.exp
    flights = select_flights(cfg, args.flights)
    print(f"experiments {experiments} on {len(flights)} flights with {args.workers} worker(s)")

    rows = {e: [] for e in experiments}
    failures = []
    tic = time.time()
    if args.workers <= 1:
        for i, name in enumerate(flights):
            print(f"[{i + 1}/{len(flights)}] {name}")
            try:
                for e, r in run_flight_experiments(name, copy.deepcopy(cfg), experiments).items():
                    rows[e] += r
            except Exception:  # noqa: BLE001 - keep going, report at the end
                failures.append(name)
                traceback.print_exc()
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_flight_experiments, n, copy.deepcopy(cfg), experiments): n for n in flights}
            for i, fut in enumerate(as_completed(futures)):
                name = futures[fut]
                try:
                    for e, r in fut.result().items():
                        rows[e] += r
                    print(f"[{i + 1}/{len(flights)}] {name} done")
                except Exception:  # noqa: BLE001
                    failures.append(name)
                    print(f"[{i + 1}/{len(flights)}] {name} FAILED")
                    traceback.print_exc()

    out_dir = results_dir(cfg, "experiments")
    for e, r in rows.items():
        if r:
            df = pd.DataFrame(r).sort_values(["flight", "method", "param_value", "seed"])
            df.to_csv(out_dir / f"{e}.csv", index=False)
            print(f"wrote {out_dir / (e + '.csv')} ({len(df)} rows)")
    print(f"finished in {(time.time() - tic) / 60:.1f} min")
    if failures:
        print(f"FAILED flights: {failures}")
        sys.exit(1)


if __name__ == "__main__":
    main()
