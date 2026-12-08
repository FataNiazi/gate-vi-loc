"""High-level helpers shared by the scripts: config paths, flight selection, running methods.

Keeps ``scripts/`` thin: every script loads a flight with ``prepare_flight`` and runs
methods with ``run_methods``, so all experiments use exactly the same pipeline.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import data
from .baselines import imu_only, pnp
from .camera import Camera, apply_refined_extrinsics
from .data import Flight, Frame
from .graph import GateVIO, GateVIOResult, batch_optimize, default_keyframes
from .metrics import (Trajectory, error_by_gap, ground_truth_trajectory, position_errors,
                      summarize, time_since_observation)

ALL_METHODS = ("imu_only", "pnp", "gate_vio", "gate_vio_oracle")


def repo_path(p) -> Path:
    """
    Resolve a config path: ``~`` is expanded and relative paths are taken from the repo root.

    Args:
        p: A path-like value from the config.

    Returns:
        An absolute Path.
    """
    p = Path(p).expanduser()
    return p if p.is_absolute() else (data.REPO_ROOT / p).resolve()


def results_dir(cfg: dict, *parts: str) -> Path:
    """
    A folder under ``results_dir`` (created if missing).

    Args:
        cfg: Full config dict.
        *parts: Sub-folder names.

    Returns:
        The folder path.
    """
    d = repo_path(cfg.get("results_dir", "results")).joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def extrinsics_dir(cfg: dict) -> Path:
    """
    Folder with refined camera mounts: ``extrinsics.dir``, relative to ``results_dir``.

    Args:
        cfg: Full config dict.

    Returns:
        The folder path (not created).
    """
    p = Path(str((cfg.get("extrinsics", {}) or {}).get("dir", "extrinsics"))).expanduser()
    return p if p.is_absolute() else repo_path(cfg.get("results_dir", "results")) / p


def select_flights(cfg: dict, which: list[str] | None) -> list[str]:
    """
    Resolve a flight selection.

    ``which`` may be None or ["test"] (config ``flights.test``, or every flight not in
    ``flights.tune`` if that list is empty), ["tune"], ["all"], or explicit flight names.

    Args:
        cfg: Full config dict.
        which: Selection from the command line.

    Returns:
        Sorted list of flight names.
    """
    available = data.list_flights(cfg["data_root"])
    if not available:
        raise FileNotFoundError(f"no flights found under {cfg['data_root']} (expected <root>/*/flight-*)")
    fl = cfg.get("flights", {}) or {}
    tune = list(fl.get("tune") or [])
    test = list(fl.get("test") or [])
    if not which or which == ["test"]:
        names = test or [f for f in available if f not in tune]
    elif which == ["tune"]:
        names = tune
    elif which == ["all"]:
        names = available
    else:
        names = which
    missing = sorted(set(names) - set(available))
    if missing:
        raise ValueError(f"unknown flights: {missing}")
    return sorted(names)


def prepare_flight(name: str, cfg: dict) -> tuple[Flight, Camera]:
    """
    Load a flight, apply any refined camera mount, and build its camera model.

    Args:
        name: Flight name.
        cfg: Full config dict.

    Returns:
        A tuple (Flight, Camera).
    """
    flight = data.load_flight(name, cfg)
    ext = cfg.get("extrinsics", {}) or {}
    flight = apply_refined_extrinsics(flight, extrinsics_dir(cfg), ext.get("mode", "group"))
    camera = Camera.from_calibration(flight.calib, float(cfg.get("camera", {}).get("valid_radius_margin", 0.95)))
    return flight, camera


@dataclass
class MethodRun:
    """
    Output of ``run_methods`` for one flight.

    === Attributes ===
    keyframes:
        The keyframes all methods were evaluated at.
    trajectories:
        Estimated trajectories by name (e.g. "imu_only", "pnp", "gate_vio_smoothed").
    gt:
        Ground truth at the keyframe times.
    metrics:
        Metrics dict per trajectory name (see ``metrics.summarize``), plus
        ``runtime_ms_mean`` for Gate-VI-Loc trajectories.
    vio:
        Full Gate-VI-Loc result (None if Gate-VI-Loc was not run).
    """
    keyframes: list[Frame] = field(repr=False)
    trajectories: dict[str, Trajectory] = field(repr=False)
    gt: Trajectory = field(repr=False)
    metrics: dict[str, dict]
    vio: GateVIOResult | None = field(default=None, repr=False)


def run_methods(flight: Flight, camera: Camera, cfg: dict, methods=ALL_METHODS,
                frames: list[Frame] | None = None, batch: bool | None = None,
                verbose: bool = False) -> MethodRun:
    """
    Run the selected methods on one flight and evaluate them against ground truth.

    Args:
        flight: A loaded flight.
        camera: Camera model.
        cfg: Full config dict.
        methods: Subset of ``ALL_METHODS``. "gate_vio" uses the configured association,
            "gate_vio_oracle" forces ground-truth association.
        frames: Keyframes (default: ``graph.default_keyframes``); pass perturbed frames
            for the robustness experiments.
        batch: Also run batch LM after Gate-VI-Loc (default: ``batch.enabled``).
        verbose: Print progress.

    Returns:
        A MethodRun.
    """
    unknown = set(methods) - set(ALL_METHODS)
    if unknown:
        raise ValueError(f"unknown methods {sorted(unknown)}; choose from {ALL_METHODS}")
    frames = frames if frames is not None else default_keyframes(flight, cfg)
    t = np.array([f.t for f in frames])
    gt = ground_truth_trajectory(flight, t)
    batch = cfg.get("batch", {}).get("enabled", True) if batch is None else batch
    rpe_dt = tuple(cfg.get("experiments", {}).get("rpe_intervals", (0.5, 1.0)))

    trajs: dict[str, Trajectory] = {}
    metrics: dict[str, dict] = {}
    vio_result = None

    if "imu_only" in methods:
        trajs["imu_only"] = imu_only(flight, cfg, t)
    if "pnp" in methods:
        trajs["pnp"] = pnp(flight, camera, cfg, frames)

    for method, mode in (("gate_vio", None), ("gate_vio_oracle", "gt")):
        if method not in methods:
            continue
        if verbose:
            print(f"  running {method} ...")
        res = GateVIO(flight, camera, cfg, frames=frames, association_mode=mode).run(verbose=verbose)
        suffix = "" if method == "gate_vio" else "_oracle"
        trajs[f"gate_vio{suffix}_online"] = _renamed(res.online, f"gate_vio{suffix}_online")
        trajs[f"gate_vio{suffix}_smoothed"] = _renamed(res.smoothed, f"gate_vio{suffix}_smoothed")
        rt = float(1000 * res.runtime_s.mean())
        if batch:
            tic = time.perf_counter()
            trajs[f"gate_vio{suffix}_batch"] = _renamed(batch_optimize(res, cfg), f"gate_vio{suffix}_batch")
            metrics[f"gate_vio{suffix}_batch"] = {"batch_time_s": time.perf_counter() - tic}
        for name in (f"gate_vio{suffix}_online", f"gate_vio{suffix}_smoothed"):
            metrics.setdefault(name, {})["runtime_ms_mean"] = rt
        if method == "gate_vio" or vio_result is None:
            vio_result = res

    for name, traj in trajs.items():
        metrics.setdefault(name, {}).update(summarize(traj, gt, rpe_dt))
    return MethodRun(keyframes=frames, trajectories=trajs, gt=gt, metrics=metrics, vio=vio_result)


def gap_analysis(run: MethodRun, cfg: dict) -> dict:
    """
    Position error binned by time since the last gate observation, per trajectory.

    Uses Gate-VI-Loc's observation counts (requires a Gate-VI-Loc run).

    Args:
        run: Output of ``run_methods``.
        cfg: Full config dict (uses ``experiments.gap_bins``).

    Returns:
        dict: trajectory name -> ``metrics.error_by_gap`` output, plus "gap_s".
    """
    if run.vio is None:
        raise ValueError("gap analysis needs a Gate-VI-Loc run")
    edges = np.asarray(cfg.get("experiments", {}).get("gap_bins", [0, 0.05, 0.25, 0.5, 1.0, 2.0, 1e9]), dtype=float)
    gap = time_since_observation(run.gt.t, run.vio.num_obs)
    out = {"gap_s": gap.tolist()}
    for name, traj in run.trajectories.items():
        out[name] = error_by_gap(position_errors(traj, run.gt), gap, edges)
    return out


def save_run(run: MethodRun, flight: Flight, out_dir: Path, extra: dict | None = None) -> None:
    """
    Write trajectories (``.npz``), ground truth, metrics and diagnostics for one flight.

    Args:
        run: Output of ``run_methods``.
        flight: The flight.
        out_dir: Output folder.
        extra: Additional fields for ``metrics.json``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, traj in run.trajectories.items():
        traj.save(out_dir / f"{name}.npz")
    run.gt.save(out_dir / "ground_truth.npz")
    info = {"flight": flight.name, "control": flight.info.control, "track": flight.info.track,
            "num_keyframes": len(run.keyframes), "camera_extrinsics": flight.calib.extrinsics_source,
            "camera_tilt_deg": flight.calib.tilt_deg, "mocap_time_offset_s": flight.gt.time_offset,
            "metrics": run.metrics, **(extra or {})}
    if run.vio is not None:
        np.savez_compressed(out_dir / "diagnostics.npz", t=run.gt.t, num_obs=run.vio.num_obs,
                            bias=run.vio.bias, runtime_s=run.vio.runtime_s)
        info["num_corner_factors"] = int(run.vio.num_obs.sum())
        info["keyframes_with_obs"] = float((run.vio.num_obs > 0).mean())
    (out_dir / "metrics.json").write_text(json.dumps(info, indent=2, default=_json_default))


def _renamed(traj: Trajectory, name: str) -> Trajectory:
    traj.name = name
    return traj


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")
