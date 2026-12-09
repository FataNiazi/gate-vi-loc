"""Trajectories and evaluation metrics for Gate-VI-Loc.

Estimates and ground truth share the mocap world frame W (the gate map is given in
it), so **no trajectory alignment** is applied: ATE is computed directly. This
follows the definitions in Zhang & Scaramuzza, *A Tutorial on Quantitative Trajectory
Evaluation for Visual(-Inertial) Odometry*, IROS 2018, minus the alignment step.

Metrics
    ATE     absolute position RMSE (m) and rotation RMSE (deg) over valid keyframes.
    RPE     relative pose error over a fixed time interval: the error of the motion
            between t and t + delta, position part (m) and rotation part (deg).
    gaps    time since the last keyframe with gate observations, to show drift while
            no gate is visible and the correction once one is.
    passes  times at which the ground truth flies through a gate, e.g. to cut a
            flight down to its racing segment (first keyframe to the last passage).
    NEES    normalized estimation error squared of the position, using the
            estimator's marginal covariance (a consistent estimator averages 3).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .camera import invert_T
from .data import Flight, GateMap


@dataclass
class Trajectory:
    """
    A body trajectory sampled at keyframe times.

    === Attributes ===
    name:
        Method name, e.g. "gate_vio_smoothed".
    t:
        Timestamps in seconds on the flight clock (K,).
    w_T_w_b:
        Body poses in world coordinates (K, 4, 4); NaN where invalid.
    valid:
        (K,) bool, False where the method produced no estimate (e.g. PnP failed).
    v_wb:
        Optional body velocity in world coordinates (K, 3).
    cov_p_w:
        Optional position covariance in world coordinates (K, 3, 3).
    """
    name: str
    t: np.ndarray = field(repr=False)
    w_T_w_b: np.ndarray = field(repr=False)
    valid: np.ndarray = field(repr=False)
    v_wb: np.ndarray | None = field(default=None, repr=False)
    cov_p_w: np.ndarray | None = field(default=None, repr=False)

    def __len__(self) -> int:
        return len(self.t)

    @property
    def p_wb(self) -> np.ndarray:
        """(K, 3) body positions in world coordinates."""

        return self.w_T_w_b[:, :3, 3]

    def save(self, path: Path) -> None:
        """
        Write the trajectory to an '.npz' file.

        Args:
            path: Output path (parent folders are created).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"name": np.array(self.name), "t": self.t, "w_T_w_b": self.w_T_w_b, "valid": self.valid}

        if self.v_wb is not None:
            arrays["v_wb"] = self.v_wb

        if self.cov_p_w is not None:
            arrays["cov_p_w"] = self.cov_p_w

        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path) -> Trajectory:
        """
        Read a trajectory written by 'save'.

        Args:
            path: Path to the '.npz' file.

        Returns:
            A Trajectory instance.
        """
        z = np.load(path, allow_pickle=False)

        return cls(name=str(z["name"]), t=z["t"], w_T_w_b=z["w_T_w_b"], valid=z["valid"],
                   v_wb=z["v_wb"] if "v_wb" in z else None,
                   cov_p_w=z["cov_p_w"] if "cov_p_w" in z else None)


def ground_truth_trajectory(flight: Flight, t: np.ndarray) -> Trajectory:
    """
    Ground truth interpolated at the given times.

    Args:
        flight: A loaded flight.
        t: Query times on the flight clock (K,).

    Returns:
        A Trajectory named "ground_truth".
    """
    p, R, v = flight.gt.at(t)
    T = np.zeros((len(t), 4, 4))
    T[:, :3, :3], T[:, :3, 3], T[:, 3, 3] = R, p, 1.0

    return Trajectory("ground_truth", np.asarray(t, dtype=float), T, np.ones(len(t), bool), v_wb=v)


def _rotation_angle_deg(R: np.ndarray) -> np.ndarray:
    """Angle (deg) of rotation matrices (K, 3, 3)."""
    cos = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1.0) / 2.0, -1.0, 1.0)

    return np.degrees(np.arccos(cos))


def ate(est: Trajectory, gt: Trajectory) -> dict:
    """
    Absolute trajectory error without alignment.

    Args:
        est: Estimated trajectory.
        gt: Ground truth at the same timestamps.

    Returns:
        dict with 'ate_pos_rmse', 'ate_pos_mean', 'ate_pos_median',
        'ate_pos_max' (m), 'ate_rot_rmse' (deg), 'coverage' (fraction of
        keyframes with an estimate) and 'num_valid'.
    """
    _check_same_times(est, gt)
    m = est.valid & np.isfinite(est.w_T_w_b).all(axis=(1, 2))

    if not m.any():
        return {"ate_pos_rmse": np.nan, "ate_pos_mean": np.nan, "ate_pos_median": np.nan,
                "ate_pos_max": np.nan, "ate_rot_rmse": np.nan, "coverage": 0.0, "num_valid": 0}

    e_p = np.linalg.norm(est.p_wb[m] - gt.p_wb[m], axis=1)
    dR = np.einsum("kji,kjl->kil", gt.w_T_w_b[m, :3, :3], est.w_T_w_b[m, :3, :3])
    e_r = _rotation_angle_deg(dR)

    return {
        "ate_pos_rmse": float(np.sqrt(np.mean(e_p**2))),
        "ate_pos_mean": float(e_p.mean()),
        "ate_pos_median": float(np.median(e_p)),
        "ate_pos_max": float(e_p.max()),
        "ate_rot_rmse": float(np.sqrt(np.mean(e_r**2))),
        "coverage": float(m.mean()),
        "num_valid": int(m.sum()),
    }


def position_errors(est: Trajectory, gt: Trajectory) -> np.ndarray:
    """
    Per-keyframe position error norm (m), NaN where the estimate is invalid.

    Args:
        est: Estimated trajectory.
        gt: Ground truth at the same timestamps.

    Returns:
        (K,) position errors.
    """
    _check_same_times(est, gt)
    e = np.linalg.norm(est.p_wb - gt.p_wb, axis=1)
    e[~est.valid] = np.nan

    return e


def rpe(est: Trajectory, gt: Trajectory, delta_t: float) -> dict:
    """
    Relative pose error over a fixed time interval.

    For each keyframe i, j is the first keyframe with t_j >= t_i + delta_t. The error
    is E = (gt_w_T_w_b_i^-1 gt_w_T_w_b_j)^-1 (est_w_T_w_b_i^-1 est_w_T_w_b_j).

    Args:
        est: Estimated trajectory.
        gt: Ground truth at the same timestamps.
        delta_t: Interval in seconds.

    Returns:
        dict with 'rpe_pos_rmse' (m), 'rpe_rot_rmse' (deg) and 'num_pairs'.
    """
    _check_same_times(est, gt)
    j = np.searchsorted(est.t, est.t + delta_t)
    i = np.nonzero(j < len(est.t))[0]
    j = j[i]
    ok = est.valid[i] & est.valid[j]
    i, j = i[ok], j[ok]

    if len(i) == 0:
        return {"rpe_pos_rmse": np.nan, "rpe_rot_rmse": np.nan, "num_pairs": 0}

    d_est = invert_T(est.w_T_w_b[i]) @ est.w_T_w_b[j]
    d_gt = invert_T(gt.w_T_w_b[i]) @ gt.w_T_w_b[j]
    E = invert_T(d_gt) @ d_est
    e_p = np.linalg.norm(E[:, :3, 3], axis=1)
    e_r = _rotation_angle_deg(E[:, :3, :3])

    return {"rpe_pos_rmse": float(np.sqrt(np.mean(e_p**2))),
            "rpe_rot_rmse": float(np.sqrt(np.mean(e_r**2))),
            "num_pairs": int(len(i))}


def time_since_observation(t: np.ndarray, num_obs: np.ndarray) -> np.ndarray:
    """
    Seconds since the last keyframe with at least one gate observation.

    Keyframes before the first observation count from the first keyframe.

    Args:
        t: Keyframe times (K,).
        num_obs: Number of corner observations per keyframe (K,).

    Returns:
        (K,) time since the last observation (0 at keyframes with observations).
    """
    out = np.zeros(len(t))
    last = t[0]

    for k in range(len(t)):
        if num_obs[k] > 0:
            last = t[k]

        out[k] = t[k] - last

    return out


def gate_passages(gt: Trajectory, gates: GateMap, margin: float = 0.3) -> tuple[np.ndarray, np.ndarray]:
    """
    Times at which the ground truth flies through a gate.

    The path crosses gate g between keyframes k and k+1 when the sign of
    'normals[g] . (p - centers[g])' changes. The crossing point is interpolated
    linearly and kept only if it lies inside the gate rectangle: its coordinates along
    the gate's in-plane axes (right: TL->TR, up: BL->TL) must be within the range of
    the corners' coordinates, widened by 'margin'. Crossings next to an invalid
    keyframe are skipped.

    Args:
        gt: Ground-truth trajectory.
        gates: Gate map in the same world frame.
        margin: Tolerance around the gate rectangle in meters.

    Returns:
        '(times, gate_indices)': interpolated crossing times in seconds (P,) and the
        index of the crossed gate in 'gates' (P,), both sorted by time.
    """
    p, t = gt.p_wb, gt.t
    ok = gt.valid & np.isfinite(p).all(axis=1)
    times, idx = [], []

    for g in range(len(gates)):
        c, n = gates.centers[g], gates.normals[g]
        tl, tr, br, bl = gates.corners_w[g]
        right = (tr - tl) + (br - bl)
        right = right - n * (n @ right)
        right /= np.linalg.norm(right)
        axes = np.stack([right, np.cross(n, right)], axis=1)  # (3, 2): right, up (normal = right x up)
        uv = (gates.corners_w[g] - c) @ axes
        lo, hi = uv.min(axis=0) - margin, uv.max(axis=0) + margin
        s = (p - c) @ n
        side = s >= 0

        for k in np.nonzero(ok[:-1] & ok[1:] & (side[:-1] != side[1:]))[0]:
            a = s[k] / (s[k] - s[k + 1])
            q = (p[k] + a * (p[k + 1] - p[k]) - c) @ axes

            if np.all(q >= lo) and np.all(q <= hi):
                times.append(float(t[k] + a * (t[k + 1] - t[k])))
                idx.append(g)

    times, idx = np.asarray(times, dtype=float), np.asarray(idx, dtype=int)
    order = np.argsort(times, kind="stable")

    return times[order], idx[order]


def error_by_gap(errors: np.ndarray, gap: np.ndarray, edges: np.ndarray) -> dict:
    """
    Position error statistics binned by time since the last observation.

    Args:
        errors: Per-keyframe position errors (K,), NaN allowed.
        gap: Per-keyframe time since observation (K,).
        edges: Bin edges in seconds, increasing (B + 1,).

    Returns:
        dict with 'edges', 'median' (B,), 'p90' (B,) and 'count' (B,).
    """
    med, p90, cnt = [], [], []

    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (gap >= lo) & (gap < hi) & np.isfinite(errors)
        cnt.append(int(m.sum()))
        med.append(float(np.median(errors[m])) if m.any() else np.nan)
        p90.append(float(np.percentile(errors[m], 90)) if m.any() else np.nan)

    return {"edges": np.asarray(edges).tolist(), "median": med, "p90": p90, "count": cnt}


def position_nees(est: Trajectory, gt: Trajectory) -> np.ndarray:
    """
    Normalized estimation error squared of the position, per keyframe.

    Requires 'est.cov_p_w'. Keyframes without a covariance give NaN.

    Args:
        est: Estimated trajectory with position covariances.
        gt: Ground truth at the same timestamps.

    Returns:
        (K,) NEES values (a consistent estimator averages 3).
    """
    _check_same_times(est, gt)

    if est.cov_p_w is None:
        raise ValueError(f"{est.name}: no position covariance stored")

    out = np.full(len(est.t), np.nan)
    e = est.p_wb - gt.p_wb

    for k in range(len(est.t)):
        C = est.cov_p_w[k]

        if est.valid[k] and np.isfinite(C).all():
            out[k] = float(e[k] @ np.linalg.solve(C, e[k]))

    return out


def summarize(est: Trajectory, gt: Trajectory, rpe_intervals=(0.5, 1.0)) -> dict:
    """
    ATE plus RPE at several intervals in one flat dict.

    Args:
        est: Estimated trajectory.
        gt: Ground truth at the same timestamps.
        rpe_intervals: RPE intervals in seconds.

    Returns:
        A flat dict of metrics (keys like 'rpe_pos_rmse_1.0s').
    """
    out = ate(est, gt)

    for dt in rpe_intervals:
        r = rpe(est, gt, dt)
        out[f"rpe_pos_rmse_{dt}s"] = r["rpe_pos_rmse"]
        out[f"rpe_rot_rmse_{dt}s"] = r["rpe_rot_rmse"]

    return out


def quaternions_xyzw(w_T_w_b: np.ndarray) -> np.ndarray:
    """(K, 4) scalar-last quaternions of the rotations in (K, 4, 4) poses (NaN-safe)."""
    q = np.full((len(w_T_w_b), 4), np.nan)
    ok = np.isfinite(w_T_w_b).all(axis=(1, 2))

    if ok.any():
        q[ok] = Rotation.from_matrix(w_T_w_b[ok, :3, :3]).as_quat()

    return q


def _check_same_times(a: Trajectory, b: Trajectory) -> None:
    if len(a.t) != len(b.t) or not np.allclose(a.t, b.t, atol=1e-9):
        raise ValueError(f"{a.name} and {b.name} are not sampled at the same timestamps")
