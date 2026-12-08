"""Sanity check: project the gate map with ground-truth poses and compare with the labels.

Run this first. If projected and labelled corners agree to
a few pixels, calibration, timing, frames and correspondences are all right. The
error pattern tells you what is wrong otherwise:

    constant offset            camera mount (extrinsics)
    grows with speed           time offset (try --scan-time-offset)
    wrong near image borders   distortion model (see camera.Camera.r_valid)
    scrambled corners          corner order or gate identity

``--refine`` fits a small camera rotation correction (``camera.refine_camera_rotation``)
from the pooled observations and saves it under ``extrinsics.dir``. It uses ground
truth, so report it as a calibration step. Refine on the tune flights of each camera
group and let the test flights reuse the result (``extrinsics.mode: group``).

Usage::

    python scripts/sanity_check.py flight-01a-ellipse
    python scripts/sanity_check.py flight-01a-ellipse --scan-time-offset
    python scripts/sanity_check.py flight-01a-ellipse flight-02a-ellipse --refine
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.camera import extrinsics_group, refine_camera_rotation, save_extrinsics  # noqa: E402
from src.correspondence import associate, observations  # noqa: E402
from src.data import load_config  # noqa: E402
from src.pipeline import extrinsics_dir, prepare_flight, results_dir  # noqa: E402
from src.plotting import overlay_corners  # noqa: E402


def collect(flight, camera, max_frames: int, max_px: float, time_shift: float = 0.0):
    """
    Ground-truth-associated corner observations over a flight's labelled frames.

    Args:
        flight: A loaded flight.
        camera: Camera model.
        max_frames: Use at most this many labelled frames (evenly spaced).
        max_px: Association gate in pixels (generous: this is a debugging tool).
        time_shift: Seconds added to frame times when looking up ground truth.

    Returns:
        dict of arrays: T_wb (M, 4, 4), p_w (M, 3), uv (M, 2), err (M, 2), valid (M,),
        frame (M,), speed (M,), plus "frames": indices of the frames used.
    """
    labelled = [i for i, f in enumerate(flight.frames) if f.num_detections]
    if len(labelled) > max_frames:
        labelled = list(np.array(labelled)[np.linspace(0, len(labelled) - 1, max_frames).astype(int)])
    t_lo, t_hi = flight.gt.t[0], flight.gt.t[-1]
    out = defaultdict(list)
    for i in labelled:
        f = flight.frames[i]
        t = f.t + time_shift
        if not t_lo <= t <= t_hi:
            continue
        T_wb = flight.gt.T_wb_at(t)[0]
        obs = observations(f, associate(f, camera, flight.gates, T_wb, max_px=max_px),
                           flight.gates, camera)
        if not len(obs):
            continue
        uv_pred, valid = camera.project_world(T_wb, obs.p_w)
        speed = np.linalg.norm(flight.gt.at(t)[2][0])
        for k in range(len(obs)):
            out["T_wb"].append(T_wb)
            out["p_w"].append(obs.p_w[k])
            out["uv"].append(obs.uv[k])
            out["pred"].append(uv_pred[k])
            out["valid"].append(valid[k])
            out["frame"].append(i)
            out["speed"].append(speed)
    res = {k: np.array(v) for k, v in out.items()}
    if res:
        res["err"] = res["pred"] - res["uv"]
    res["frames"] = labelled
    return res


def report(name: str, obs: dict) -> dict:
    """Print and return reprojection statistics."""
    if "err" not in obs:
        print(f"  {name}: no associated corners")
        return {}
    e = np.linalg.norm(obs["err"][obs["valid"]], axis=1)
    slow = obs["speed"][obs["valid"]] < np.median(obs["speed"])
    stats = {
        "num_corners": int(len(e)),
        "median_px": float(np.median(e)),
        "p90_px": float(np.percentile(e, 90)),
        "mean_offset_px": np.mean(obs["err"][obs["valid"]], axis=0).round(2).tolist(),
        "median_px_slow_half": float(np.median(e[slow])) if slow.any() else float("nan"),
        "median_px_fast_half": float(np.median(e[~slow])) if (~slow).any() else float("nan"),
    }
    print(f"  {name}: {stats['num_corners']} corners, median {stats['median_px']:.1f} px, "
          f"p90 {stats['p90_px']:.1f} px, mean offset (u, v) {stats['mean_offset_px']} px, "
          f"median slow/fast half {stats['median_px_slow_half']:.1f}/{stats['median_px_fast_half']:.1f} px")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("flights", nargs="+", help="flight names, e.g. flight-01a-ellipse")
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    ap.add_argument("--n-images", type=int, default=12, help="overlay images to save per flight")
    ap.add_argument("--max-frames", type=int, default=1500, help="labelled frames to use per flight")
    ap.add_argument("--max-px", type=float, default=150.0, help="association gate in pixels")
    ap.add_argument("--scan-time-offset", action="store_true",
                    help="median error for camera time shifts of -40..+40 ms")
    ap.add_argument("--refine", action="store_true", help="fit and save a camera rotation correction")
    ap.add_argument("--save", choices=["group", "flight"], default="group",
                    help="save refined mounts per camera group (default) or per flight")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.refine:
        cfg.setdefault("extrinsics", {})["mode"] = "none"   # always refine from the dataset mount
    out_root = results_dir(cfg, "sanity")
    pooled = defaultdict(list)   # refinement key -> list of (flight, camera, obs)

    for name in args.flights:
        flight, camera = prepare_flight(name, cfg)
        print(flight.summary())
        print(f"  camera valid radius: undistorted {camera.r_valid:.3f}, distorted {camera.rd_valid:.3f} "
              f"(~{np.degrees(np.arctan(camera.r_valid)):.0f} deg off-axis)")
        obs = collect(flight, camera, args.max_frames, args.max_px)
        stats = report("dataset mount" if args.refine else flight.calib.extrinsics_source, obs)

        if args.scan_time_offset and "err" in obs:
            print("  time-offset scan (median px):")
            for dt in np.arange(-0.040, 0.0401, 0.005):
                o = collect(flight, camera, min(args.max_frames, 400), args.max_px, time_shift=dt)
                if "err" in o:
                    e = np.linalg.norm(o["err"][o["valid"]], axis=1)
                    print(f"    {1000 * dt:+5.0f} ms: {np.median(e):6.2f}")

        # Overlays
        if "err" in obs and args.n_images > 0:
            frames_used = np.unique(obs["frame"])
            pick = frames_used[np.linspace(0, len(frames_used) - 1, min(args.n_images, len(frames_used))).astype(int)]
            n_ok = 0
            for i in pick:
                m = obs["frame"] == i
                med = np.median(np.linalg.norm(obs["err"][m], axis=1))
                n_ok += overlay_corners(flight.frames[i].image_path, obs["uv"][m], obs["pred"][m],
                                        out_root / name / f"frame_{flight.frames[i].index:06d}.jpg",
                                        text=f"t={flight.frames[i].t:.2f}s median {med:.1f}px")
            print(f"  wrote {n_ok} overlays to {out_root / name}")

        (out_root / name).mkdir(parents=True, exist_ok=True)
        (out_root / name / "stats.json").write_text(json.dumps(stats, indent=2))
        if args.refine and "err" in obs:
            key = extrinsics_group(flight) if args.save == "group" else flight.name
            pooled[key].append((flight, camera, obs))

    if args.refine:
        ext_dir = extrinsics_dir(cfg)
        for key, items in pooled.items():
            camera = items[0][1]
            T_wb = np.concatenate([o["T_wb"][o["valid"]] for _, _, o in items])
            p_w = np.concatenate([o["p_w"][o["valid"]] for _, _, o in items])
            uv = np.concatenate([o["uv"][o["valid"]] for _, _, o in items])
            T_bc, info = refine_camera_rotation(camera, T_wb, p_w, uv)
            info["flights"] = [f.name for f, _, _ in items]
            save_extrinsics(ext_dir / f"{key}.json", T_bc, info)
            print(f"\nrefined mount for {key} from {len(items)} flight(s), {info['num_obs']} corners:")
            print(f"  correction (rotvec, camera frame) {np.round(info['delta_deg'], 2)} deg; "
                  f"tilt {info['tilt_deg_before']:.2f} -> {info['tilt_deg_after']:.2f} deg")
            print(f"  median error {info['median_px_before']:.1f} -> {info['median_px_after']:.1f} px")
            print(f"  saved {ext_dir / (key + '.json')}")


if __name__ == "__main__":
    main()
