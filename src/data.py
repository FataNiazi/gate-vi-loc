"""Data loading for Gate-VI-Loc: the Race Against the Machine (RATM) drone racing dataset.

Everything leaves this module in SI units, on one master clock per flight:

    t      float64 seconds, 0 at the flight's first camera frame (the same zero as the
           dataset's ``elapsed_time`` column). IMU and mocap start ~20 ms earlier, so
           their first samples have small negative times.
    W      mocap world frame, z up (gravity along -z).
    B      body frame = mocap rigid body, taken to be the IMU frame. FLU (x forward,
           y left, z up).
    C      camera frame, OpenCV RDF (x right, y down, z forward).
    T_ab   4x4 homogeneous transform mapping coordinates from frame b into frame a.

"""

from __future__ import annotations

import json
import re
import warnings
from dataclasses import dataclass, field, replace
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation, Slerp

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "default.yaml"

CORNER_NAMES = ("TL", "TR", "BR", "BL")  # label keypoint order, as seen in the image
_LABEL_VALUES_PER_LINE = 17              # class, cx, cy, w, h, 4 x (x, y, v)


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def make_T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Stack rotation(s) (..., 3, 3) and translation(s) (..., 3) into (..., 4, 4).
    
    Args:
        R: Rotation matrix or matrices      (..., 3, 3)
        p: Translation vector or vectors    (..., 3)
    
    Returns:
        Homogeneous transformation matrix or matrices   (..., 4, 4)
    """
    R = np.asarray(R, dtype=float)
    p = np.asarray(p, dtype=float)
    T = np.zeros(R.shape[:-2] + (4, 4))
    T[..., :3, :3] = R
    T[..., :3, 3] = p
    T[..., 3, 3] = 1.0
    return T


def R_bc_from_tilt(tilt_deg: float) -> np.ndarray:
    """
    Compute the rotation from body to camera coordinates for a forward camera pitched up by ``tilt_deg`` (body FLU, camera RDF).

    Columns are the camera axes in body coordinates: x_c = -y_b, optical axis
    z_c = (cos a, 0, sin a), y_c = z_c x x_c. This reproduces every rotation stored
    in drone_to_camera.json.

    Args:
        tilt_deg: Camera uptilt in degrees (positive = nose up).
    
    Returns:
        Rotation matrix from body to camera coordinates (3, 3)
    """
    a = np.radians(tilt_deg)
    x_c = np.array([0.0, -1.0, 0.0])
    z_c = np.array([np.cos(a), 0.0, np.sin(a)])
    return np.column_stack([x_c, np.cross(z_c, x_c), z_c])


def tilt_from_R_bc(R_bc: np.ndarray) -> float:
    """Elevation (deg) of the optical axis above the body x-y plane."""
    return float(np.degrees(np.arcsin(np.clip(R_bc[2, 2], -1.0, 1.0))))


def _seconds(timestamps_us, t0_us: int) -> np.ndarray:
    """Epoch microseconds -> float64 seconds on the flight clock.

    Subtracts in int64 so no precision is lost (epoch microseconds ~1.7e15 are exact in
    float64 too, which is why the float-typed timestamp columns are safe to round).
    """
    ts = np.rint(np.asarray(timestamps_us, dtype=np.float64)).astype(np.int64)
    return (ts - t0_us) * 1e-6


# ---------------------------------------------------------------------------
# Containers
# ---------------------------------------------------------------------------

@dataclass
class FlightInfo:
    """
    Flight metadata from the dataset's YAML and CSV files.

    === Attributes ===
    name:
        Flight name, e.g. "flight-01a-ellipse".
    path:
        Path to the flight data.
    control:
        Control mode, either "autonomous" or "piloted".
    track:
        Track type, e.g. "ellipse", "lemniscate" or "trackRATM".
    t0_us:
        Epoch microseconds of t = 0 (first camera frame).
    camera_tilt_deg:
        Camera uptilt in degrees (positive = nose up).
    image_size:
        Image size in pixels (width, height).
    metadata:
        Additional metadata as a dictionary.
    """

    name: str                     # e.g. "flight-01a-ellipse"
    path: Path
    control: str                  # "autonomous" or "piloted"
    track: str                    # "ellipse", "lemniscate" or "trackRATM"
    t0_us: int                    # epoch microseconds of t = 0 (first camera frame)
    camera_tilt_deg: float        # camera uptilt according to the flight metadata
    image_size: tuple[int, int]   # (width, height) in px
    metadata: dict = field(repr=False)


@dataclass
class ImuData:
    """
    IMU samples in the body frame: specific force (m/s^2), angular rate (rad/s).
    
    === Attributes ===
    t:
        Timestamps in seconds on the flight clock (0 at the first camera frame).
    acc:
        Specific force in the body frame (NED convention: x forward, y left, z up).
    gyro:
        Angular rate in the body frame (rad/s).
    """
    t: np.ndarray = field(repr=False)      # (N,)
    acc: np.ndarray = field(repr=False)    # (N, 3)
    gyro: np.ndarray = field(repr=False)   # (N, 3)

    def __len__(self) -> int:
        return len(self.t)

    def segment(self, t_start: float, t_end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Return ``(acc, gyro, dt)`` that exactly tile ``[t_start, t_end]``.

        Zero-order hold: each sample applies from its own timestamp until the next one,
        clipped to the window. ``dt.sum() == t_end - t_start`` and every ``dt > 0``.
        Feed straight into preintegration::

            for a, w, dt in zip(*imu.segment(t_i, t_j)):
                pim.integrateMeasurement(a, w, dt)
        
        Args:
            t_start: Start time of the segment (s).
            t_end: End time of the segment (s).
        
        Returns:
            a tuple of three arrays:
                acc: (K, 3) specific force samples in the body frame (m/s^2)
                gyro: (K, 3) angular rate samples in the body frame (rad/s)
                dt: (K,) time intervals between samples (s)
        """
        if not (self.t[0] <= t_start < t_end <= self.t[-1]):
            raise ValueError(
                f"window [{t_start:.4f}, {t_end:.4f}] s is outside the IMU span "
                f"[{self.t[0]:.4f}, {self.t[-1]:.4f}] s or empty")
        i0 = np.searchsorted(self.t, t_start, side="right") - 1  # last sample <= t_start
        i1 = np.searchsorted(self.t, t_end, side="left")         # first sample >= t_end
        edges = np.concatenate(([t_start], self.t[i0 + 1:i1], [t_end]))
        return self.acc[i0:i1], self.gyro[i0:i1], np.diff(edges)


@dataclass
class GroundTruth:
    """
    Mocap ground truth for the body frame at 275 Hz.
    
    === Attributes ===
    t:
        Timestamps in seconds on the flight clock (0 at the first camera frame).
    p_wb:
        Body origin in world coordinates (m).
    R_wb:
        Body rotation matrix in world coordinates (3x3).
    v_wb:
        Body velocity in world coordinates (m/s).
    residual:
        Mocap rigid-body fit residual (m).
    time_offset:
        Time offset (s) already added to the mocap timestamps to align with the IMU/camera clock.
    """
    t: np.ndarray = field(repr=False)         # (M,) on the IMU/camera clock once shifted
    p_wb: np.ndarray = field(repr=False)      # (M, 3) body origin in world, m
    R_wb: np.ndarray = field(repr=False)      # (M, 3, 3)
    v_wb: np.ndarray = field(repr=False)      # (M, 3) world-frame velocity, m/s
    residual: np.ndarray = field(repr=False)  # (M,) mocap rigid-body fit residual, m
    time_offset: float = 0.0                  # s already added to the mocap timestamps

    def __len__(self) -> int:
        return len(self.t)

    def shifted(self, offset: float) -> GroundTruth:
        """
        A copy with ``offset`` seconds added to every timestamp.
    
        Args:
            offset: Time offset to add (s).
        
        Returns:
            A new GroundTruth instance with shifted timestamps and updated time_offset.
        """
        return replace(self, t=self.t + offset, time_offset=self.time_offset + offset)

    @property
    def T_wb(self) -> np.ndarray:
        """
        (M, 4, 4) body poses in world.

        Returns:
            Homogeneous transformation matrices from body to world coordinates (M, 4, 4)
        """
        return make_T(self.R_wb, self.p_wb)

    @cached_property
    def _slerp(self) -> Slerp:
        return Slerp(self.t, Rotation.from_matrix(self.R_wb))

    def at(self, t: float | np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate ``(p_wb, R_wb, v_wb)`` at time(s) ``t``.

        Linear for position and velocity, SLERP for rotation. Returns arrays with a
        leading dimension even for a scalar ``t``.

        Args:
            t: Time(s) in seconds on the flight clock (0 at the first camera frame).
        
        Returns:
            A tuple of three arrays:
                p_wb: (K, 3) body origin in world coordinates (m)
                R_wb: (K, 3, 3) body rotation matrices in world coordinates
                v_wb: (K, 3) body velocity in world coordinates (m/s)
        """
        t = np.atleast_1d(np.asarray(t, dtype=float))
        if t.min() < self.t[0] or t.max() > self.t[-1]:
            raise ValueError(
                f"query times [{t.min():.4f}, {t.max():.4f}] s are outside the "
                f"ground-truth span [{self.t[0]:.4f}, {self.t[-1]:.4f}] s")
        p = np.column_stack([np.interp(t, self.t, self.p_wb[:, i]) for i in range(3)])
        v = np.column_stack([np.interp(t, self.t, self.v_wb[:, i]) for i in range(3)])
        R = self._slerp(t).as_matrix()
        return p, R, v

    def T_wb_at(self, t: float | np.ndarray) -> np.ndarray:
        """
        (K, 4, 4) interpolated body poses in world.
        
        Args:
            t: Time(s) in seconds on the flight clock (0 at the first camera frame).

        Returns:
            homogeneous transformation matrices from body to world coordinates,
            shape (K, 4, 4)
        """
        p, R, _ = self.at(t)
        return make_T(R, p)


@dataclass
class GateMap:
    """
    Static gate map in the world frame, built from the mocap gate markers.

    Corners are in CORNER_NAMES order (TL, TR, BR, BL) as seen from the side each gate's
    normal points to. Seen from that side, label index k matches corner k; seen from
    behind, left and right swap: label (TL, TR, BR, BL) -> corner (TR, TL, BL, BR).

    === Attributes ===
    names:
        List of gate names, e.g. ["gate1", "gate2", ...].
    corners_w:
        Gate corners in world coordinates (G, 4, 3), ordered TL, TR, BR, BL.
    corner_jitter:
        99th percentile distance from the median corner position (G, 4), in meters.
    T_wg:
        Gate rigid-body poses in world coordinates (G, 4, 4).
    marker_index:
        Dataset marker number (1-4) corresponding to each corner (G, 4).
    """
    names: list[str]                               # "gate1", "gate2", ... as in the dataset
    corners_w: np.ndarray = field(repr=False)      # (G, 4, 3) TL, TR, BR, BL, m
    corner_jitter: np.ndarray = field(repr=False)  # (G, 4) 99th pct distance from median, m
    T_wg: np.ndarray = field(repr=False)           # (G, 4, 4) gate rigid-body poses
    marker_index: np.ndarray = field(repr=False)   # (G, 4) dataset marker number (1-4) per corner

    def __len__(self) -> int:
        return len(self.names)

    @property
    def centers(self) -> np.ndarray:
        """
        (G, 3) mean of each gate's four corners.
        
        Returns:
            Gate centers in world coordinates (G, 3)
        """
        return self.corners_w.mean(axis=1)

    @property
    def normals(self) -> np.ndarray:
        """
        (G, 3) unit plane normals: the mocap gate frame's x axis, re-fitted to the corners.

        This only picks a side to call "front"; it says nothing about which way the drone
        flies through. ``correspondence.py`` decides the visible side.

        Returns:
            Gate plane normals in world coordinates (G, 3)
        """
        tl, tr, br, bl = np.moveaxis(self.corners_w, 1, 0)
        n = np.cross(tr + br - tl - bl, tl + tr - bl - br)  # right x up
        return n / np.linalg.norm(n, axis=1, keepdims=True)


@dataclass
class Frame:
    """
    One camera image and its gate labels. Pixels: u right, v down.
    
    === Attributes ===
    index:
        Image index from the file name.
    t:
        Timestamp in seconds on the flight clock (0 at the first camera frame).
    image_path:
        Path to the image file.
    has_label_file:
        True if the dataset has a TXT file for this image, False otherwise.
    corners_px:
        Gate corners in pixel coordinates (D, 4, 2), ordered TL, TR, BR, BL. NaN if not visible.
    visible:
        Visibility flags for each corner (D, 4) bool.
    bbox_px:
        Bounding boxes in pixel coordinates (D, 4) cx, cy, w, h.
    """
    index: int                                  # image index from the file name
    t: float                                    # s, flight clock (camera offset applied)
    image_path: Path
    has_label_file: bool                        # False: dataset has no TXT for this image
    corners_px: np.ndarray = field(repr=False)  # (D, 4, 2) TL TR BR BL; NaN if not visible
    visible: np.ndarray = field(repr=False)     # (D, 4) bool
    bbox_px: np.ndarray = field(repr=False)     # (D, 4) cx, cy, w, h

    @property
    def num_detections(self) -> int:
        return len(self.corners_px)


@dataclass
class Calibration:
    """
    Camera intrinsics and extrinsics for one flight.

    === Attributes ===
    K:
        Camera matrix (3, 3).
    dist:
        OpenCV distortion coefficients (5,) [k1, k2, p1, p2, k3]
    image_size:
        Image size in pixels (width, height).
    T_bc:
        Camera pose in body coordinates (4, 4).
    model:
        Camera model, e.g. "opencv_radtan" (cv2.projectPoints / undistortPoints).
    intrinsics_file:
        Path to the intrinsics JSON file.
    extrinsics_source:
        Source of the extrinsics rotation (R_bc) for this flight.
    """

    K: np.ndarray                  # (3, 3) camera matrix
    dist: np.ndarray               # (5,) OpenCV [k1, k2, p1, p2, k3]
    image_size: tuple[int, int]    # (width, height)
    T_bc: np.ndarray               # (4, 4) camera pose in body
    model: str                     # "opencv_radtan" (cv2.projectPoints / undistortPoints)
    intrinsics_file: Path
    extrinsics_source: str         # where R_bc came from

    @property
    def tilt_deg(self) -> float:
        return tilt_from_R_bc(self.T_bc[:3, :3])


@dataclass
class Flight:
    """
    All data for one flight, time-aligned on the IMU/camera clock.

    === Attributes ===
    info:
        Flight metadata.
    imu:
        IMU samples in the body frame.
    gt:
        Mocap ground truth for the body frame.
    gates:
        Static gate map in the world frame.
    calib:
        Camera intrinsics and extrinsics.
    frames:
        List of camera frames with gate labels. 
    """
    info: FlightInfo
    imu: ImuData
    gt: GroundTruth
    gates: GateMap
    calib: Calibration
    frames: list[Frame] = field(repr=False)

    @property
    def name(self) -> str:
        return self.info.name

    @property
    def frame_times(self) -> np.ndarray:
        """
        (F,) timestamps of the camera frames in seconds on the flight clock.
        """
        return np.array([f.t for f in self.frames])

    def keyframes(self, hz: float) -> list[Frame]:
        """
        Return a subset of frames at approximately ``hz`` Hz, evenly spaced in time.
        """
        return select_keyframes(self.frames, hz)

    def summary(self) -> str:
        """
        Return a multi-line summary of the flight's data.
        """
        labelled = [f for f in self.frames if f.num_detections]
        n_det = sum(f.num_detections for f in self.frames)
        return "\n".join([
            f"{self.name}  ({self.info.control}, {self.info.track})",
            f"  frames   {len(self.frames)} over {self.frames[-1].t - self.frames[0].t:.2f} s, "
            f"{len(labelled)} with gates, {n_det} gate detections",
            f"  imu      {len(self.imu)} samples, t = [{self.imu.t[0]:.3f}, {self.imu.t[-1]:.3f}] s",
            f"  gt       {len(self.gt)} poses, t = [{self.gt.t[0]:.3f}, {self.gt.t[-1]:.3f}] s, "
            f"mocap clock shifted {1000 * self.gt.time_offset:+.1f} ms, "
            f"max speed {np.linalg.norm(self.gt.v_wb, axis=1).max():.1f} m/s",
            f"  gates    {len(self.gates)}, max marker jitter "
            f"{1000 * self.gates.corner_jitter.max():.1f} mm",
            f"  camera   {self.calib.model}, {self.calib.intrinsics_file.name}, "
            f"tilt {self.calib.tilt_deg:.0f} deg from {self.calib.extrinsics_source}",
        ])


# ---------------------------------------------------------------------------
# Config and flight discovery
# ---------------------------------------------------------------------------

def load_config(path=None) -> dict:
    """
    Read the YAML config and resolve its paths (relative ones against the repo root).
    
    Args:
        path: Path to the YAML config file.

    Returns:
        A dictionary with the resolved config.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG
    cfg = yaml.safe_load(path.read_text())
    for key in ("data_root", "calibration_root"):
        p = Path(cfg[key]).expanduser()
        cfg[key] = (p if p.is_absolute() else REPO_ROOT / p).resolve()
    cfg.setdefault("dataset", {})
    return cfg


def list_flights(data_root) -> list[str]:
    """
    List all flight names under ``data_root``, e.g. ``["flight-01a-ellipse", ...]``.
    """
    return sorted(p.name for p in Path(data_root).glob("*/flight-*") if p.is_dir())


def flight_dir(data_root, name: str) -> Path:
    """
    Return the path to one flight's folder under ``data_root``.
    """
    matches = [p for p in Path(data_root).glob(f"*/{name}") if p.is_dir()]
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected one folder for {name!r} under {data_root}, found {len(matches)}")
    return matches[0]


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_flight(name: str, config: dict | None = None, *, frames: bool = True) -> Flight:
    """
    Load everything for one flight, time-aligned on the IMU/camera clock.

    Frames are limited to the span covered by both IMU and (shifted) ground truth, which
    drops at most a few frames at either end. ``frames=False`` skips the label files.

    Args:
        name:   Flight name, e.g. "flight-01a-ellipse".
        config: Optional config dictionary; if None, the default config is loaded.
        frames: If True, load the camera frames and their labels; if False, skip them.
    
    Returns:
        A Flight instance with all the data.
    """
    cfg = config if config is not None else load_config()
    ds = cfg["dataset"]
    d = flight_dir(cfg["data_root"], name)

    info = load_info(d)
    imu = load_imu(d, info.t0_us)
    gt = load_ground_truth(d, info.t0_us, ds.get("gt_velocity_window", 0.04))
    offset = ds.get("mocap_time_offset", "auto")
    gt = gt.shifted(estimate_mocap_time_offset(imu, gt) if offset == "auto" else float(offset))

    frame_list = []
    if frames:
        t_lo, t_hi = max(imu.t[0], gt.t[0]), min(imu.t[-1], gt.t[-1])
        frame_list = [fr for fr in load_frames(d, info, ds.get("camera_time_offset", 0.0))
                      if t_lo <= fr.t <= t_hi]

    return Flight(
        info=info,
        imu=imu,
        gt=gt,
        gates=load_gate_map(d),
        calib=load_calibration(info, cfg["calibration_root"], ds.get("camera_tilt_deg")),
        frames=frame_list,
    )


def load_info(d: Path) -> FlightInfo:
    """
    Load flight metadata from the dataset's YAML and CSV files.

    Args:
        d: Path to the flight folder.
    
    Returns:
        A FlightInfo instance with the flight's metadata.
    """

    name = d.name
    meta = yaml.safe_load((d / f"metadata_{name}.yaml").read_text())
    cam_ts = pd.read_csv(d / "csv_raw" / f"camera_{name}.csv", usecols=["timestamp"])
    cam = meta["camera"]
    # Piloted flights' metadata says "piloted" (11 flights) or "pilot" (7 flights).
    control ={"autonomous": "autonomous", "piloted": "piloted", "pilot": "piloted"}[meta["control"]]
    return FlightInfo(
        name=name,
        path=d,
        control=control,
        track=meta["track"],
        t0_us=int(cam_ts["timestamp"].min()),
        camera_tilt_deg=float(cam["angle"]),
        image_size=(int(cam["image_width"]), int(cam["image_height"])),
        metadata=meta,
    )


def load_imu(d: Path, t0_us: int) -> ImuData:
    """
    Raw IMU samples (true measurement times, not the interpolated 500 Hz CSV).
    
    
    Args:
        d: Path to the flight folder.
        t0_us: Epoch microseconds of t = 0 (first camera frame).
    
    Returns:
        An ImuData instance with the IMU samples.
    """

    df = pd.read_csv(d / "csv_raw" / "ros2bag_dump" / f"imu_{d.name}.csv")
    df = df.dropna().sort_values("timestamp").drop_duplicates("timestamp")
    return ImuData(
        t=_seconds(df["timestamp"], t0_us),
        acc=df[["accel_x", "accel_y", "accel_z"]].to_numpy(dtype=float),
        gyro=df[["gyro_x", "gyro_y", "gyro_z"]].to_numpy(dtype=float),
    )


def load_ground_truth(d: Path, t0_us: int, velocity_window: float = 0.04) -> GroundTruth:
    """
    Load raw mocap body poses; velocity is a Savitzky-Golay derivative of position.
    """
    df = pd.read_csv(d / "csv_raw" / f"mocap_{d.name}.csv")
    rot_cols = [f"drone_rot[{i}]" for i in range(9)]
    df = df.dropna(subset=["drone_x", "drone_y", "drone_z", *rot_cols])
    df = df.sort_values("timestamp").drop_duplicates("timestamp")

    t = _seconds(df["timestamp"], t0_us)
    p_wb = df[["drone_x", "drone_y", "drone_z"]].to_numpy(dtype=float)
    # Stored column-major; from_matrix also re-orthonormalises the 5-decimal values.
    rot = df[rot_cols].to_numpy(dtype=float).reshape(-1, 3, 3).transpose(0, 2, 1)
    R_wb = Rotation.from_matrix(rot).as_matrix()

    dt = np.diff(t)
    dt_med = float(np.median(dt))
    if dt.max() > 1.5 * dt_med:
        warnings.warn(f"{d.name}: mocap has gaps up to {1000 * dt.max():.1f} ms; "
                      "ground-truth velocity near them is approximate")
    window = max(5, int(round(velocity_window / dt_med)) | 1)  # odd, >= polyorder + 2
    v_wb = savgol_filter(p_wb, window, polyorder=3, deriv=1, delta=dt_med, axis=0)

    return GroundTruth(t=t, p_wb=p_wb, R_wb=R_wb, v_wb=v_wb,
                       residual=df["drone_residual"].to_numpy(dtype=float))


def load_gate_map(d: Path) -> GateMap:
    """
    Gate corners (median marker positions) and gate poses for this flight's track.

    Args:
        d: Path to the flight folder.
    
    Returns:
        A GateMap instance with the static gate map in world coordinates.
    """
    corners_df = pd.read_csv(d / "csv_raw" / f"gate_corners_{d.name}.csv")
    mocap_df = pd.read_csv(d / "csv_raw" / f"mocap_{d.name}.csv")
    names = sorted({m.group(1) for c in corners_df.columns
                    if (m := re.fullmatch(r"(gate\d+)_marker1_x", c))},
                   key=lambda s: int(s[4:]))

    # The mocap writes a lost marker as exactly (0, 0, 0) and a lost gate pose as all
    # zeros, not NaN (gate6 on piloted trackRATM drops out for hundreds of samples).
    corners, jitter, T_wg, marker_index = [], [], [], []
    for g in names:
        pose = mocap_df[[f"{g}_int_{a}" for a in "xyz"] + [f"{g}_int_rot[{i}]" for i in range(9)]]
        pose = pose.dropna().to_numpy(dtype=float)
        pose = pose[np.any(pose != 0.0, axis=1)]
        p = np.median(pose[:, :3], axis=0)
        R = Rotation.from_matrix(pose[:, 3:].reshape(-1, 3, 3).transpose(0, 2, 1)).mean().as_matrix()
        T_wg.append(make_T(R, p))

        pts = np.stack([corners_df[[f"{g}_marker{m}_{a}" for a in "xyz"]].to_numpy(dtype=float)
                        for m in range(1, 5)], axis=1)                  # (T, 4, 3)
        pts[np.all(pts == 0.0, axis=2)] = np.nan
        med = np.nanmedian(pts, axis=0)
        order = _canonical_corner_order(med, normal=R[:, 0], gate=f"{d.name} {g}")
        corners.append(med[order])
        jitter.append(np.nanpercentile(np.linalg.norm(pts - med, axis=2), 99, axis=0)[order])
        marker_index.append(order + 1)

    return GateMap(names=names, corners_w=np.array(corners), corner_jitter=np.array(jitter),
                   T_wg=np.array(T_wg), marker_index=np.array(marker_index))


def _canonical_corner_order(corners: np.ndarray, normal: np.ndarray, gate: str) -> np.ndarray:
    """
    Indices putting a gate's corners in TL, TR, BR, BL order as seen from the +normal side.

    The dataset numbers markers inconsistently: on some gates marker 2 -> 3 is a diagonal,
    not a side. The viewer stands on the +normal side looking along -normal, with world z
    as up, so their right is ``up x normal``.

    Args:
        corners:    (4, 3) gate corners in world coordinates.
        normal:     (3,) unit normal vector of the gate plane in world coordinates.
    
    Returns:
        (4,) indices of the corners in TL, TR, BR, BL order.
    """
    up = np.array([0.0, 0.0, 1.0]) - normal[2] * normal
    up /= np.linalg.norm(up)
    right = np.cross(up, normal)
    rel = corners - corners.mean(axis=0)
    slot = {(False, True): 0, (True, True): 1, (True, False): 2, (False, False): 3}  # (right?, up?)
    order = np.full(4, -1)
    for i, (r, u) in enumerate(zip(rel @ right > 0, rel @ up > 0)):
        order[slot[(bool(r), bool(u))]] = i
    if (order < 0).any():
        raise ValueError(f"{gate}: corners do not form an upright quadrilateral facing {np.round(normal, 2)}")

    return order


def parse_label_file(path: Path, width: int, height: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Parse one label TXT into ``(corners_px, visible, bbox_px)`` arrays in pixels.


    Args:
        path:     Path to the label file.
        width:    Image width in pixels.
        height:   Image height in pixels.
    
    Returns:
        A tuple of three arrays:
            corners_px: (D, 4, 2) gate corners in pixel coordinates, ordered TL, TR, BR, BL. NaN if not visible.
            visible: (D, 4) bool visibility flags for each corner.
            bbox_px: (D, 4) bounding boxes in pixel coordinates (cx, cy, w, h).

    """
    rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
    for r in rows:
        if len(r) != _LABEL_VALUES_PER_LINE:
            raise ValueError(f"{path}: expected {_LABEL_VALUES_PER_LINE} values per line, got {len(r)}")
    vals = np.array(rows, dtype=float).reshape(-1, _LABEL_VALUES_PER_LINE)

    scale = np.array([width, height], dtype=float)
    bbox_px = vals[:, 1:5] * np.tile(scale, 2)
    kp = vals[:, 5:].reshape(-1, 4, 3)
    visible = kp[:, :, 2] > 0
    corners_px = kp[:, :, :2] * scale
    corners_px[~visible] = np.nan
    return corners_px, visible, bbox_px


def load_frames(d: Path, info: FlightInfo, camera_time_offset: float = 0.0) -> list[Frame]:
    """
    Load all camera frames in time order, with their gate labels (possibly none).
    
    Args:
        d: The path to the flight data directory.
        info: The flight information.
        camera_time_offset: A time offset to apply to the camera timestamps.

    Returns:
        A list of Frame objects.
    """
    name = d.name
    cam = pd.read_csv(d / "csv_raw" / f"camera_{name}.csv").sort_values("timestamp")
    t = _seconds(cam["timestamp"], info.t0_us) + camera_time_offset
    img_dir, label_dir = d / f"camera_{name}", d / f"label_{name}"
    width, height = info.image_size
    no_corners, no_vis, no_bbox = np.empty((0, 4, 2)), np.empty((0, 4), bool), np.empty((0, 4))

    frames = []
    for ti, fname in zip(t, cam["filename"]):
        stem = Path(fname).stem
        label_path = label_dir / f"{stem}.txt"
        has_label = label_path.exists()
        if has_label:
            corners_px, visible, bbox_px = parse_label_file(label_path, width, height)
        else:
            corners_px, visible, bbox_px = no_corners, no_vis, no_bbox
        frames.append(Frame(index=int(stem.split("_")[0]), t=float(ti),
                            image_path=img_dir / fname, has_label_file=has_label,
                            corners_px=corners_px, visible=visible, bbox_px=bbox_px))
    return frames


def intrinsics_file(info: FlightInfo) -> str:
    """
    Which camera calibration applies to a flight (from the dataset README).

    Args:
        info: The flight information.
    
    Returns:
        The filename of the intrinsics JSON file for this flight.
    """
    if info.track in ("ellipse", "lemniscate"):
        return "calib_ap-ellipse-lemniscate.json"
    if info.track == "trackRATM":
        return "calib_a-trackRATM.json" if info.control == "autonomous" else "calib_p-trackRATM.json"
    raise ValueError(f"{info.name}: unknown track {info.track!r}")


def load_calibration(info: FlightInfo, calibration_root, tilt_deg: float | None = None) -> Calibration:
    """
    Load camera intrinsics and body-to-camera extrinsics T_bc for a flight.

    R_bc is a pure uptilt (``R_bc_from_tilt``) by the flight metadata's ``camera.angle``,
    or by ``tilt_deg`` (config ``dataset.camera_tilt_deg``) when given. t_bc is the
    mocap-measured translation from drone_to_camera.json.

    The quaternions in drone_to_camera.json are not used: they are exactly these pure
    tilts (lemniscate 40, ellipse/trackRATM 50 deg) except "piloted" at 60 deg. Piloted
    01p-12p have 30 deg in their metadata, and projecting the gate map with ground truth
    confirms it: median corner error 48 px at 30 deg vs 210 px at 60 deg (03p, 10p).

    Args:
        info: The flight information.
        calibration_root: Path to the calibration folder.
        tilt_deg: Optional override for the camera tilt angle in degrees.
    
    Returns:
        A Calibration instance with the camera intrinsics and extrinsics.
    """
    root = Path(calibration_root)
    intr_path = root / intrinsics_file(info)
    intr = json.loads(intr_path.read_text())
    K = np.array(intr["mtx"], dtype=float)
    dist = np.array(intr["dist"], dtype=float).ravel()

    ext = json.loads((root / "drone_to_camera.json").read_text())
    t_bc = np.array([ext["translation"][a] for a in "xyz"], dtype=float)
    if tilt_deg is None:
        tilt, source = info.camera_tilt_deg, "flight metadata"
    else:
        tilt, source = float(tilt_deg), "config camera_tilt_deg"

    return Calibration(K=K, dist=dist, image_size=info.image_size,
                       T_bc=make_T(R_bc_from_tilt(tilt), t_bc), model="opencv_radtan",
                       intrinsics_file=intr_path, extrinsics_source=source)


# ---------------------------------------------------------------------------
# Time alignment
# ---------------------------------------------------------------------------

def estimate_mocap_time_offset(imu: ImuData, gt: GroundTruth, max_offset: float = 0.15) -> float:
    """
    Seconds to add to mocap timestamps to put them on the IMU/camera clock.

    Matches the gyro to body rates differentiated from mocap attitude,
        ``w_b = Log(R_k^T R_k+1) / dt``: the mocap sample stamped t lines up with the gyro
        at t + offset. Coarse 1 ms grid search, then 0.1 ms refinement. Uses ground truth,
        so report it as a dataset clock correction, not part of the estimator.

    Args:
        imu: IMU samples in the body frame.
        gt: Mocap ground truth for the body frame.
        max_offset: Maximum absolute offset to search (s).
    
    Returns:
        The estimated time offset (s) to add to the mocap timestamps.
    
    """
    dR = np.einsum("nji,njk->nik", gt.R_wb[:-1], gt.R_wb[1:])
    w_b = Rotation.from_matrix(dR).as_rotvec() / np.diff(gt.t)[:, None]
    t_mid = 0.5 * (gt.t[:-1] + gt.t[1:])
    keep = (t_mid - max_offset >= imu.t[0]) & (t_mid + max_offset <= imu.t[-1])
    t_mid, w_b = t_mid[keep], w_b[keep]

    def cost(offset: float) -> float:
        gyro = np.column_stack([np.interp(t_mid + offset, imu.t, imu.gyro[:, i]) for i in range(3)])
        return float(np.mean((gyro - w_b) ** 2))

    coarse = np.arange(-max_offset, max_offset + 1e-9, 1e-3)
    best = coarse[int(np.argmin([cost(o) for o in coarse]))]
    fine = np.arange(best - 1e-3, best + 1e-3 + 1e-9, 1e-4)
    best = float(fine[int(np.argmin([cost(o) for o in fine]))])
    if abs(best) > max_offset - 2e-3:
        warnings.warn(f"mocap time offset {1000 * best:+.1f} ms is at the search limit; "
                      "raise max_offset or set dataset.mocap_time_offset by hand")
    return best


def select_keyframes(frames: list[Frame], hz: float) -> list[Frame]:
    """
    Subsample frames to ~``hz``: the frame nearest each tick of a uniform grid.

    Camera timing jitters (~120 Hz with gaps), so this keeps the average rate at ``hz``
    rather than drifting below it the way "next frame at least 1/hz later" would.

    Args:
        frames: List of camera frames in time order.
        hz: Desired frame rate (Hz).
    
    Returns:
        A list of frames subsampled to approximately ``hz`` Hz.
    """
    if len(frames) < 2:
        return list(frames)
    times = np.array([f.t for f in frames])
    grid = np.arange(times[0], times[-1] + 1e-9, 1.0 / hz)
    j = np.clip(np.searchsorted(times, grid), 1, len(times) - 1)
    nearest = np.where(grid - times[j - 1] <= times[j] - grid, j - 1, j)
    return [frames[i] for i in np.unique(nearest)]


if __name__ == "__main__":
    import sys

    config = load_config()
    names = sys.argv[1:] or list_flights(config["data_root"])[:1]
    for flight_name in names:
        print(load_flight(flight_name, config).summary())
