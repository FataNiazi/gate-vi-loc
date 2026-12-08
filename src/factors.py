"""
GTSAM factors for Gate-VI-Loc.

One **gate-corner reprojection factor** per labelled corner, on the body pose X(k):

    r(T_wb) = pi( T_cb * T_wb^-1 * p_w ) - z

where p_w is the known 3D corner (gate map), z the labelled pixel, pi the OpenCV
radial-tangential projection (``camera.Camera``) and T_cb the inverse camera mount.
The noise model is isotropic in pixels, wrapped in a Huber M-estimator so single bad
corners are down-weighted without discarding the whole gate.

GTSAM conventions:

With p_b = R^T (p_w - t) the body-frame point, this gives
d p_b / d omega = [p_b]x and d p_b / d v = -I, hence

    J = d pi / d p_c  @  R_cb  @  [ [p_b]x , -I ]          (2 x 6)

If the corner is behind the camera or outside the model's valid radius at the
current linearization point, the factor returns a zero residual and a zero Jacobian
(it switches itself off) instead of feeding the optimizer a meaningless pixel.

``tests/test_factors.py`` checks the Jacobian against finite differences through
``Pose3.retract``.
"""

from __future__ import annotations

from typing import Callable

import gtsam
import numpy as np

from .camera import Camera


def corner_noise_model(sigma_px: float, huber_k: float | None) -> gtsam.noiseModel.Base:
    """
    Pixel noise model for one corner: isotropic Gaussian, optionally Huber-robust.

    Args:
        sigma_px: Standard deviation of a labelled corner, in pixels.
        huber_k: Huber threshold in units of sigma (None or <= 0: plain Gaussian).

    Returns:
        A GTSAM noise model of dimension 2.
    """
    base = gtsam.noiseModel.Isotropic.Sigma(2, float(sigma_px))
    if huber_k is None or huber_k <= 0:
        return base
    return gtsam.noiseModel.Robust.Create(gtsam.noiseModel.mEstimator.Huber.Create(float(huber_k)), base)


def reprojection_error(T_wb: np.ndarray, p_w: np.ndarray, uv: np.ndarray, camera: Camera,
                       with_jacobian: bool = True) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """
    Reprojection residual of one corner and its Jacobian w.r.t. the body pose.

    Args:
        T_wb: Body pose in world coordinates (4, 4).
        p_w: Gate corner in world coordinates (3,), float array.
        uv: Labelled pixel (2,), float array.
        camera: Camera model.
        with_jacobian: Also return the (2, 6) Jacobian in GTSAM's (omega, v) order.

    Returns:
        A tuple:
            r: (2,) predicted minus labelled pixel.
            J: (2, 6) Jacobian, or None if ``with_jacobian`` is False.
            valid: False if the corner is behind the camera or outside the valid
                radius; then ``r`` and ``J`` are zeros.
    """
    R_wb, t_wb = T_wb[:3, :3], T_wb[:3, 3]
    p_b = R_wb.T @ (p_w - t_wb)
    p_c = camera.R_cb @ p_b + camera.t_cb
    pix, J_proj, valid = camera.project_with_jacobian(p_c)
    if not valid:
        return np.zeros(2), (np.zeros((2, 6)) if with_jacobian else None), False
    r = pix - uv
    if not with_jacobian:
        return r, None, True
    # J = A @ [ [p_b]x , -I ] with A = d pi/d p_c @ R_cb; row @ [p]x == cross(row, p).
    A = J_proj @ camera.R_cb
    J = np.empty((2, 6))
    J[:, :3] = np.cross(A, p_b)
    J[:, 3:] = -A
    return r, J, True


def make_corner_error_func(p_w: np.ndarray, uv: np.ndarray, camera: Camera) -> Callable:
    """
    Error function for ``gtsam.CustomFactor`` on a single Pose3 key.

    Args:
        p_w: Gate corner in world coordinates (3,).
        uv: Labelled pixel (2,).
        camera: Camera model.

    Returns:
        A callable ``f(this, values, H) -> residual`` as GTSAM's CustomFactor expects.
    """
    p_w = np.array(p_w, dtype=float)
    uv = np.array(uv, dtype=float)

    def error_func(this: gtsam.CustomFactor, values: gtsam.Values, H: list | None) -> np.ndarray:
        T_wb = values.atPose3(this.keys()[0]).matrix()
        r, J, _ = reprojection_error(T_wb, p_w, uv, camera, with_jacobian=H is not None)
        if H is not None:
            H[0] = J
        return r

    return error_func


def gate_corner_factor(pose_key: int, p_w: np.ndarray, uv: np.ndarray, camera: Camera,
                       noise: gtsam.noiseModel.Base) -> gtsam.CustomFactor:
    """
    Reprojection factor tying one labelled corner to body pose ``pose_key``.

    Args:
        pose_key: GTSAM key of the body pose X(k).
        p_w: Gate corner in world coordinates (3,).
        uv: Labelled pixel (2,).
        camera: Camera model.
        noise: Noise model from ``corner_noise_model``.

    Returns:
        A gtsam.CustomFactor.
    """
    return gtsam.CustomFactor(noise, [pose_key], make_corner_error_func(p_w, uv, camera))


def numerical_pose_jacobian(f: Callable[[gtsam.Pose3], np.ndarray], pose: gtsam.Pose3,
                            eps: float = 1e-6) -> np.ndarray:
    """
    Central-difference Jacobian of ``f`` w.r.t. a Pose3 through ``Pose3.retract``.

    Used by the tests to validate analytic Jacobians.

    Args:
        f: Function of a Pose3 returning a vector (n,).
        pose: Linearization point.
        eps: Step size.

    Returns:
        (n, 6) Jacobian in GTSAM's (omega, v) order.
    """
    n = len(np.atleast_1d(f(pose)))
    J = np.zeros((n, 6))
    for i in range(6):
        d = np.zeros(6)
        d[i] = eps
        J[:, i] = (f(pose.retract(d)) - f(pose.retract(-d))) / (2.0 * eps)
    return J
