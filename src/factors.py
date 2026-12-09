"""
GTSAM factors for Gate-VI-Loc.

"""
from __future__ import annotations

from typing import Callable

import gtsam
import numpy as np

from .camera import Camera


def corner_noise_model(sigma_px: float, huber_k: float | None) -> gtsam.noiseModel.Base:
    """
    Standard deviation of a labeled pixel on a corner can be specified here. If huber_k is set, then the Huber model is applied.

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


def reprojection_error(w_T_w_b: np.ndarray, p_w: np.ndarray, uv: np.ndarray, camera: Camera,
                       with_jacobian: bool = True) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """
    Returns reprojection residual and its Jacobian with respect to the body pose.

    Args:
        w_T_w_b: Body pose in world coordinates (4, 4).
        p_w: Gate corner in world coordinates (3,), float array.
        uv: Labelled pixel (2,), float array.
        camera: Camera model.
        with_jacobian: Also return the (2, 6) Jacobian in GTSAM's (omega, v) order.

    Returns:
        A tuple:
            r: (2,) predicted minus labelled pixel.
            J: (2, 6) Jacobian, or None if 'with_jacobian' is False.
            valid: False if the corner is behind the camera or outside the valid
                radius; then 'r' and 'J' are zeros.
    """
    # World point into body, then camera frame.
    w_R_w_b, w_t_w_b = w_T_w_b[:3, :3], w_T_w_b[:3, 3]
    p_b = w_R_w_b.T @ (p_w - w_t_w_b)
    p_c = camera.c_R_c_b @ p_b + camera.c_t_c_b
    pix, J_proj, valid = camera.project_with_jacobian(p_c)

    if not valid:
        return np.zeros(2), (np.zeros((2, 6)) if with_jacobian else None), False

    # Residual: predicted minus measured pixel.
    r = pix - uv

    if not with_jacobian:
        return r, None, True

    # Chain rule through projection; pose perturbation in (omega, v) order.
    A = J_proj @ camera.c_R_c_b
    J = np.empty((2, 6))
    J[:, :3] = np.cross(A, p_b)
    J[:, 3:] = -A

    return r, J, True


def make_corner_error_func(p_w: np.ndarray, uv: np.ndarray, camera: Camera) -> Callable:
    """
    This creates an error function for a CustomFactor in gtsam using one Pose3 key.

    Args:
        p_w: Gate corner in world coordinates (3,).
        uv: Labelled pixel (2,).
        camera: Camera model.

    Returns:
        A callable 'f(this, values, H) -> residual' as GTSAM's CustomFactor expects.
    """
    p_w = np.array(p_w, dtype=float)
    uv = np.array(uv, dtype=float)

    def error_func(this: gtsam.CustomFactor, values: gtsam.Values, H: list | None) -> np.ndarray:
        w_T_w_b = values.atPose3(this.keys()[0]).matrix()
        r, J, _ = reprojection_error(w_T_w_b, p_w, uv, camera, with_jacobian=H is not None)

        if H is not None:
            H[0] = J

        return r

    return error_func


def gate_corner_factor(pose_key: int, p_w: np.ndarray, uv: np.ndarray, camera: Camera,
                       noise: gtsam.noiseModel.Base) -> gtsam.CustomFactor:
    """
    This sets up a factor which connects a single corner of the gate with the pose X(k).

    Args:
        pose_key: GTSAM key of the body pose X(k).
        p_w: Gate corner in world coordinates (3,).
        uv: Labelled pixel (2,).
        camera: Camera model.
        noise: Noise model from 'corner_noise_model'.

    Returns:
        A gtsam.CustomFactor.
    """

    return gtsam.CustomFactor(noise, [pose_key], make_corner_error_func(p_w, uv, camera))


def numerical_pose_jacobian(f: Callable[[gtsam.Pose3], np.ndarray], pose: gtsam.Pose3,
                            eps: float = 1e-6) -> np.ndarray:
    """
    Calculate Jacobian of function f on a Pose3 using central-differences.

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