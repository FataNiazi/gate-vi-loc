"""
Camera model for Gate-VI-Loc: OpenCV pinhole + radial-tangential distortion.


The dataset's intrinsics come from ``cv2.calibrateCamera`` with
``dist = [k1, k2, p1, p2, k3]``. That radial polynomial is only valid up to a
maximum radius: past it the distorted radius *decreases* again, so a point far
off-axis projects back toward the image centre. ``data.py`` measured the peak at a
distorted radius of ~0.98 (~56 deg off-axis), while the image's left/right edges need
~1.10. This module therefore

* computes the valid undistorted radius ``r_max`` (where d(r_d)/dr reaches 0) and a
  margin inside it, and flags projections beyond it as invalid, and
* flags *labelled pixels* whose distorted radius lies beyond the model's reach, so
  they are never used as measurements.

The projection and its analytic Jacobian are implemented in NumPy here (rather than
via GTSAM's ``Cal3DS2``) so the factor code in ``factors.py`` controls exactly which
points are valid. ``tests/test_camera.py`` checks both against ``cv2.projectPoints``
and finite differences.

``refine_camera_rotation`` fits a small rotation correction to the dataset's estimated
camera mount (``data.py`` notes 1-6 deg helps). It uses ground-truth poses, so it is a
calibration step and must be reported as such.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from .data import Calibration, Flight, make_T, tilt_from_R_bc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def skew(v: np.ndarray) -> np.ndarray:
    """
    Skew-symmetric matrix of a 3-vector, so that ``skew(a) @ b == np.cross(a, b)``.

    Args:
        v: 3-vector (3,)

    Returns:
        Skew-symmetric matrix (3, 3)
    """
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def invert_T(T: np.ndarray) -> np.ndarray:
    """
    Invert homogeneous transform(s) (..., 4, 4) using the rotation transpose.

    Args:
        T: Homogeneous transform or transforms (..., 4, 4)

    Returns:
        Inverse transform or transforms (..., 4, 4)
    """
    R = T[..., :3, :3]
    p = T[..., :3, 3]
    Rt = np.swapaxes(R, -1, -2)
    return make_T(Rt, -np.einsum("...ij,...j->...i", Rt, p))


def max_valid_radius(dist: np.ndarray, r_search: float = 4.0) -> float:
    """
    Largest undistorted normalized radius for which the radial model is monotonic.

    The distorted radius is ``r_d(r) = r * (1 + k1 r^2 + k2 r^4 + k3 r^6)``. It is
    valid while ``d r_d / d r > 0``. Returns ``r_search`` if it never turns over.

    Args:
        dist: OpenCV distortion coefficients (5,) [k1, k2, p1, p2, k3]
        r_search: Upper limit of the search (normalized units, 4.0 is ~76 deg).

    Returns:
        Undistorted normalized radius where the model turns over.
    """
    k1, k2, _, _, k3 = _dist5(dist)
    r = np.linspace(0.0, r_search, 40001)
    r2 = r * r
    drd_dr = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r2**2 + 7.0 * k3 * r2**3
    bad = np.nonzero(drd_dr <= 0.0)[0]
    return float(r[bad[0]]) if len(bad) else float(r_search)


def _dist5(dist: np.ndarray) -> np.ndarray:
    d = np.zeros(5)
    dist = np.asarray(dist, dtype=float).ravel()
    d[:min(5, len(dist))] = dist[:5]
    if len(dist) > 5 and np.any(dist[5:] != 0):
        raise ValueError("only the 5-parameter OpenCV model [k1, k2, p1, p2, k3] is supported")
    return d


# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

@dataclass
class Camera:
    """
    Pinhole + radial-tangential camera rigidly mounted on the body.

    === Attributes ===
    K:
        Camera matrix (3, 3). Skew K[0, 1] is supported.
    dist:
        OpenCV distortion coefficients (5,) [k1, k2, p1, p2, k3]
    image_size:
        Image size in pixels (width, height).
    T_bc:
        Camera pose in body coordinates (4, 4).
    r_valid:
        Undistorted normalized radius beyond which projections are flagged invalid
        (``margin * r_max``).
    rd_valid:
        Distorted normalized radius matching ``r_valid``; labelled pixels beyond it
        are rejected as measurements.
    """
    K: np.ndarray
    dist: np.ndarray
    image_size: tuple[int, int]
    T_bc: np.ndarray
    r_valid: float
    rd_valid: float
    R_cb: np.ndarray = field(init=False, repr=False)   # cached rotation of T_cb
    t_cb: np.ndarray = field(init=False, repr=False)   # cached translation of T_cb

    def __post_init__(self) -> None:
        T_cb = invert_T(np.asarray(self.T_bc, dtype=float))
        self.R_cb = np.ascontiguousarray(T_cb[:3, :3])
        self.t_cb = T_cb[:3, 3].copy()

    @classmethod
    def from_calibration(cls, calib: Calibration, margin: float = 0.95) -> Camera:
        """
        Build a Camera from a ``data.Calibration``.

        Args:
            calib: Calibration from ``data.load_calibration``.
            margin: Fraction of the model's turn-over radius treated as valid.

        Returns:
            A Camera instance.
        """
        dist = _dist5(calib.dist)
        if abs(calib.K[0, 1]) > 1e-9:
            warnings.warn("camera matrix has non-zero skew; OpenCV (used by the PnP baseline) "
                          "ignores it, so the baseline and the factors will disagree slightly")
        r_max = max_valid_radius(dist)
        r_valid = margin * r_max
        k1, k2, _, _, k3 = dist
        r2 = r_valid**2
        rd_valid = r_valid * (1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3)
        return cls(K=np.asarray(calib.K, dtype=float), dist=dist,
                   image_size=tuple(calib.image_size), T_bc=np.asarray(calib.T_bc, dtype=float),
                   r_valid=float(r_valid), rd_valid=float(rd_valid))

    # -- frames -------------------------------------------------------------

    @property
    def T_cb(self) -> np.ndarray:
        """(4, 4) body pose in camera coordinates (inverse of ``T_bc``)."""
        return make_T(self.R_cb, self.t_cb)

    def world_to_camera(self, T_wb: np.ndarray, p_w: np.ndarray) -> np.ndarray:
        """
        Transform world points into the camera frame for one body pose.

        Args:
            T_wb: Body pose in world coordinates (4, 4).
            p_w: World points (N, 3).

        Returns:
            Points in camera coordinates (N, 3).
        """
        T_cw = self.T_cb @ invert_T(T_wb)
        p_w = np.atleast_2d(p_w)
        return p_w @ T_cw[:3, :3].T + T_cw[:3, 3]

    def camera_center_w(self, T_wb: np.ndarray) -> np.ndarray:
        """
        Camera optical centre in world coordinates.

        Args:
            T_wb: Body pose in world coordinates (4, 4).

        Returns:
            Camera position in world coordinates (3,).
        """
        return (T_wb @ self.T_bc)[:3, 3]

    # -- projection ----------------------

    def project(self, p_c: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Project camera-frame points to pixels.

        A point is valid if it is in front of the camera (z > 1 cm) and inside the
        model's valid radius. Invalid points still get a pixel value (it may be
        meaningless); always check ``valid``.

        Args:
            p_c: Points in camera coordinates (N, 3).

        Returns:
            A tuple of two arrays:
                uv: (N, 2) pixel coordinates.
                valid: (N,) bool, True where the projection is trustworthy.
        """
        p_c = np.atleast_2d(np.asarray(p_c, dtype=float))
        z = p_c[:, 2]
        safe_z = np.where(np.abs(z) > 1e-9, z, 1e-9)
        x, y = p_c[:, 0] / safe_z, p_c[:, 1] / safe_z
        xd, yd, r2 = self._distort(x, y)
        uv = np.column_stack([self.K[0, 0] * xd + self.K[0, 1] * yd + self.K[0, 2],
                              self.K[1, 1] * yd + self.K[1, 2]])
        valid = (z > 1e-2) & (r2 <= self.r_valid**2)
        return uv, valid

    def project_with_jacobian(self, p_c: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
        """
        Project one camera-frame point and return d(uv)/d(p_c).

        Args:
            p_c: Point in camera coordinates (3,).

        Returns:
            A tuple:
                uv: (2,) pixel coordinates.
                J: (2, 3) Jacobian of uv with respect to p_c.
                valid: True if the projection is trustworthy (see ``project``).
        """
        X, Y, Z = np.asarray(p_c, dtype=float)
        if Z <= 1e-2:
            return np.zeros(2), np.zeros((2, 3)), False
        x, y = X / Z, Y / Z
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        dradial_dr2 = k1 + 2.0 * k2 * r2 + 3.0 * k3 * r2**2
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

        # d(xd, yd) / d(x, y)
        dxd_dx = radial + 2.0 * x * x * dradial_dr2 + 2.0 * p1 * y + 6.0 * p2 * x
        dxd_dy = 2.0 * x * y * dradial_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        dyd_dx = 2.0 * x * y * dradial_dr2 + 2.0 * p1 * x + 2.0 * p2 * y
        dyd_dy = radial + 2.0 * y * y * dradial_dr2 + 6.0 * p1 * y + 2.0 * p2 * x
        J_d = np.array([[dxd_dx, dxd_dy], [dyd_dx, dyd_dy]])

        # d(x, y) / d(X, Y, Z)
        J_n = np.array([[1.0 / Z, 0.0, -X / Z**2],
                        [0.0, 1.0 / Z, -Y / Z**2]])
        K2 = self.K[:2, :2]          # [[fx, s], [0, fy]]
        uv = K2 @ np.array([xd, yd]) + self.K[:2, 2]
        return uv, K2 @ J_d @ J_n, bool(r2 <= self.r_valid**2)

    def project_world(self, T_wb: np.ndarray, p_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Project world points seen from body pose ``T_wb``.

        Args:
            T_wb: Body pose in world coordinates (4, 4).
            p_w: World points (N, 3).

        Returns:
            A tuple of two arrays:
                uv: (N, 2) pixel coordinates.
                valid: (N,) bool, see ``project``.
        """
        return self.project(self.world_to_camera(T_wb, p_w))

    def in_image(self, uv: np.ndarray, border: float = 0.0) -> np.ndarray:
        """
        Whether pixels fall inside the image, ``border`` px away from the edges.

        Args:
            uv: Pixel coordinates (N, 2).
            border: Margin in pixels.

        Returns:
            (N,) bool mask.
        """
        w, h = self.image_size
        uv = np.atleast_2d(uv)
        return ((uv[:, 0] >= border) & (uv[:, 0] <= w - 1 - border)
                & (uv[:, 1] >= border) & (uv[:, 1] <= h - 1 - border))

    def pixel_valid(self, uv: np.ndarray) -> np.ndarray:
        """
        Whether labelled pixels lie where the distortion model can produce them.

        Uses the distorted normalized radius ``|K^-1 uv|`` (tangential terms are tiny
        and ignored for this test). NaN pixels are invalid.

        Args:
            uv: Pixel coordinates (N, 2).

        Returns:
            (N,) bool mask.
        """
        uv = np.atleast_2d(np.asarray(uv, dtype=float))
        yd = (uv[:, 1] - self.K[1, 2]) / self.K[1, 1]
        xd = (uv[:, 0] - self.K[0, 2] - self.K[0, 1] * yd) / self.K[0, 0]
        rd = np.hypot(xd, yd)
        return np.isfinite(rd) & (rd <= self.rd_valid)

    def _distort(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        k1, k2, p1, p2, k3 = self.dist
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        return xd, yd, r2

    def with_T_bc(self, T_bc: np.ndarray) -> Camera:
        """Copy of this camera with a different mount ``T_bc``."""
        return replace(self, T_bc=np.asarray(T_bc, dtype=float))


# ---------------------------------------------------------------------------
# Extrinsic rotation refinement (calibration step, uses ground truth)
# ---------------------------------------------------------------------------

def refine_camera_rotation(camera: Camera, T_wb: np.ndarray, p_w: np.ndarray, uv: np.ndarray,
                           f_scale_px: float = 5.0, max_nfev: int = 200
                           ) -> tuple[np.ndarray, dict]:
    """
    Fit a small rotation correction to the camera mount from ground-truth observations.

    The corrected mount is ``R_bc_new = R_bc @ Exp(delta)`` (correction expressed in the
    camera frame); the translation is kept. Minimizes a robust (soft-L1) pixel
    reprojection error over all observations.

    Args:
        camera: Camera with the dataset's mount.
        T_wb: Ground-truth body pose per observation (M, 4, 4).
        p_w: World corner per observation (M, 3).
        uv: Labelled pixel per observation (M, 2).
        f_scale_px: Soft-L1 scale in pixels (residuals above this are down-weighted).
        max_nfev: Maximum function evaluations.

    Returns:
        A tuple:
            T_bc: refined camera pose in body coordinates (4, 4).
            info: dict with ``delta_deg`` (3,), ``tilt_deg_before``, ``tilt_deg_after``,
                ``median_px_before``, ``median_px_after`` and ``num_obs``.
    """
    T_wb, p_w, uv = np.asarray(T_wb), np.asarray(p_w), np.asarray(uv)
    if len(p_w) < 10:
        raise ValueError(f"need at least 10 observations to refine the mount, got {len(p_w)}")
    T_bw = invert_T(T_wb)
    p_b = np.einsum("mij,mj->mi", T_bw[:, :3, :3], p_w) + T_bw[:, :3, 3]
    R_bc0 = camera.T_bc[:3, :3]
    t_bc = camera.T_bc[:3, 3]

    def residuals(delta: np.ndarray) -> np.ndarray:
        R_bc = R_bc0 @ Rotation.from_rotvec(delta).as_matrix()
        p_c = (p_b - t_bc) @ R_bc            # R_cb @ (p_b - t_bc), row-wise
        pix, valid = camera.project(p_c)
        r = pix - uv
        r[~valid] = 0.0                       # drop points the model cannot handle
        return r.ravel()

    r0 = residuals(np.zeros(3)).reshape(-1, 2)
    sol = least_squares(residuals, np.zeros(3), loss="soft_l1", f_scale=f_scale_px,
                        max_nfev=max_nfev, x_scale=0.01)
    r1 = residuals(sol.x).reshape(-1, 2)
    T_bc = make_T(R_bc0 @ Rotation.from_rotvec(sol.x).as_matrix(), t_bc)
    info = {
        "delta_deg": np.degrees(sol.x).tolist(),
        "tilt_deg_before": tilt_from_R_bc(R_bc0),
        "tilt_deg_after": tilt_from_R_bc(T_bc[:3, :3]),
        "median_px_before": float(np.median(np.linalg.norm(r0, axis=1))),
        "median_px_after": float(np.median(np.linalg.norm(r1, axis=1))),
        "num_obs": int(len(p_w)),
    }
    if np.linalg.norm(np.degrees(sol.x)) > 10.0:
        warnings.warn(f"camera rotation correction is large ({np.linalg.norm(np.degrees(sol.x)):.1f} deg); "
                      "check the time offset, gate correspondences and tilt metadata")
    return T_bc, info


def save_extrinsics(path: Path, T_bc: np.ndarray, info: dict) -> None:
    """
    Write a refined mount to JSON.

    Args:
        path: Output JSON path (parent folders are created).
        T_bc: Camera pose in body coordinates (4, 4).
        info: Extra fields to store (e.g. the dict from ``refine_camera_rotation``).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"T_bc": np.asarray(T_bc).tolist(), **info}, indent=2))


def extrinsics_group(flight: Flight) -> str:
    """
    Name shared by flights with the same camera calibration and nominal tilt.

    Args:
        flight: A loaded flight.

    Returns:
        A group name such as ``"calib_ap-ellipse-lemniscate_tilt50"``.
    """
    stem = flight.calib.intrinsics_file.stem
    return f"{stem}_tilt{round(flight.info.camera_tilt_deg)}"


def apply_refined_extrinsics(flight: Flight, extrinsics_dir: Path | None,
                             mode: str = "group") -> Flight:
    """
    Replace a flight's ``T_bc`` with a refined mount from disk, if one exists.

    Looks for ``<extrinsics_dir>/<flight name>.json`` when ``mode == "flight"``, or
    ``<extrinsics_dir>/<group>.json`` (see ``extrinsics_group``) when
    ``mode == "group"``. ``mode == "none"`` returns the flight unchanged.

    Args:
        flight: A loaded flight.
        extrinsics_dir: Folder with refined-mount JSON files (None: no change).
        mode: "group", "flight" or "none".

    Returns:
        The same flight object, with ``calib`` replaced if a file was found.
    """
    if extrinsics_dir is None or mode == "none":
        return flight
    if mode not in ("group", "flight"):
        raise ValueError(f"extrinsics mode must be 'group', 'flight' or 'none', got {mode!r}")
    name = flight.name if mode == "flight" else extrinsics_group(flight)
    path = Path(extrinsics_dir) / f"{name}.json"
    if not path.exists():
        warnings.warn(f"{flight.name}: no refined extrinsics at {path}; using the dataset mount")
        return flight
    T_bc = np.array(json.loads(path.read_text())["T_bc"], dtype=float)
    flight.calib = replace(flight.calib, T_bc=T_bc, extrinsics_source=f"refined ({path.name})")
    return flight
