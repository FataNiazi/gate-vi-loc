"""
Baselines for Gate-VI-Loc.

"""

from __future__ import annotations

import cv2
import gtsam
import numpy as np

from .camera import Camera, invert_T
from .correspondence import Observations, associate, observations
from .data import Flight, Frame, make_T
from .graph import imu_params, initial_bias, initial_state
from .metrics import Trajectory


def imu_only(flight: Flight, cfg: dict, t: np.ndarray) -> Trajectory:
    """
    IMU dead reckoning at the keyframe times 't'.

    Args:
        flight: A loaded flight.
        cfg: Full config dict.
        t: Keyframe times (K,), increasing.

    Returns:
        A Trajectory named "imu_only".
    """
    params = imu_params(cfg["imu"])
    pose, vel = initial_state(flight, t[0])
    bias = initial_bias(flight, t[0], cfg["imu"])
    state = gtsam.NavState(pose, vel)
    T = np.zeros((len(t), 4, 4))
    v = np.zeros((len(t), 3))
    T[0], v[0] = pose.matrix(), vel

    for k in range(1, len(t)):
        pim = gtsam.PreintegratedCombinedMeasurements(params, bias)

        for a, w, dt in zip(*flight.imu.segment(t[k - 1], t[k])):
            pim.integrateMeasurement(a, w, dt)

        state = pim.predict(state, bias)
        T[k], v[k] = state.pose().matrix(), state.velocity()

    return Trajectory("imu_only", np.asarray(t, dtype=float), T, np.ones(len(t), dtype=bool), v)


def _w_T_w_b_from_pnp(rvec: np.ndarray, tvec: np.ndarray, camera: Camera) -> np.ndarray:
    """Body pose in world from an OpenCV world-to-camera (rvec, tvec)."""
    c_R_c_w, _ = cv2.Rodrigues(rvec)
    c_T_c_w = make_T(c_R_c_w, np.asarray(tvec, dtype=float).ravel())

    return invert_T(c_T_c_w) @ camera.c_T_c_b


def _reprojection_rmse(obj: np.ndarray, img: np.ndarray, rvec, tvec, camera: Camera) -> float:
    proj, _ = cv2.projectPoints(obj, rvec, tvec, camera.K, camera.dist)

    return float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))


def solve_pnp(obs: Observations, camera: Camera) -> tuple[np.ndarray | None, float]:
    """
    Body pose from one frame's corner observations.

    Args:
        obs: Observations of the frame (world corners and labelled pixels).
        camera: Camera model.

    Returns:
        A tuple (w_T_w_b (4, 4) or None if PnP failed, RMS reprojection error in px).
    """

    if len(obs) < 4:
        return None, np.inf

    obj_all = obs.p_w.astype(np.float64)
    img_all = obs.uv.astype(np.float64)
    best = (None, None, np.inf)

    for g in np.unique(obs.gate):
        m = obs.gate == g

        if m.sum() < 4:
            continue

        obj, img = obj_all[m], img_all[m]

        try:
            n, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, img, camera.K, camera.dist,
                                                     flags=cv2.SOLVEPNP_IPPE)
        except cv2.error:
            continue

        for rvec, tvec in zip(rvecs[:n], tvecs[:n]):
            err = _reprojection_rmse(obj, img, rvec, tvec, camera)

            if err < best[2]:
                best = (rvec, tvec, err)

    if best[0] is None:
        try:
            ok, rvec, tvec = cv2.solvePnP(obj_all, img_all, camera.K, camera.dist,
                                          flags=cv2.SOLVEPNP_SQPNP)
        except cv2.error:
            ok = False

        if not ok:
            return None, np.inf

        best = (rvec, tvec, _reprojection_rmse(obj_all, img_all, rvec, tvec, camera))

    rvec, tvec = best[0].copy(), best[1].copy()

    if len(np.unique(obs.gate)) > 1:
        rvec, tvec = cv2.solvePnPRefineLM(obj_all, img_all, camera.K, camera.dist, rvec, tvec)

    err = _reprojection_rmse(obj_all, img_all, rvec, tvec, camera)
    w_T_w_b = _w_T_w_b_from_pnp(rvec, tvec, camera)

    # Reject solutions with the gates behind the camera.
    if (camera.world_to_camera(w_T_w_b, obj_all)[:, 2] <= 0).any():
        return None, np.inf

    return w_T_w_b, err


def pnp(flight: Flight, camera: Camera, cfg: dict, frames: list[Frame]) -> Trajectory:
    """
    Per-frame PnP at the given keyframes.

    Args:
        flight: A loaded flight.
        camera: Camera model.
        cfg: Full config dict (uses 'pnp' and 'association').
        frames: Keyframes in time order.

    Returns:
        A Trajectory named "pnp"; 'valid' is False where PnP produced no pose.
    """
    pcfg = cfg.get("pnp", {})
    mode = pcfg.get("association", "gt")

    if mode not in ("gt", "previous"):
        raise ValueError(f"pnp.association must be 'gt' or 'previous', got {mode!r}")

    max_rmse = float(pcfg.get("max_rmse_px", 10.0))
    acfg = cfg["association"]

    K = len(frames)
    t = np.array([f.t for f in frames])
    T = np.full((K, 4, 4), np.nan)
    valid = np.zeros(K, dtype=bool)
    w_T_w_b_prev = flight.gt.w_T_w_b_at(t[0])[0]           # previous-mode starts from the GT first pose

    for k, frame in enumerate(frames):
        if frame.num_detections == 0:
            continue

        w_T_w_b_assoc = flight.gt.w_T_w_b_at(frame.t)[0] if mode == "gt" else w_T_w_b_prev
        assoc = associate(frame, camera, flight.gates, w_T_w_b_assoc,
                          max_px=float(acfg["max_px"]) * (1.0 if mode == "gt" else 3.0),
                          min_corners=int(acfg["min_corners"]))
        w_T_w_b, err = solve_pnp(observations(frame, assoc, flight.gates, camera), camera)

        if w_T_w_b is not None and err <= max_rmse:
            T[k], valid[k] = w_T_w_b, True
            w_T_w_b_prev = w_T_w_b

    return Trajectory("pnp", t, T, valid)
