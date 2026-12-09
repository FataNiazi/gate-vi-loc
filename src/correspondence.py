"""
Data association for Gate-VI-Loc: labelled gate corners <-> 3D gate-map corners.

The labels carry no gate ID and their lines are unordered ('data.py'), so each
detection has to be matched to a gate of the map. 

'observations' then turns the matched detections into per-corner measurements
(world corner, pixel), dropping corners the camera model cannot represent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .camera import Camera
from .data import Frame, GateMap

BACK_PERMUTATION = np.array([1, 0, 3, 2])   # label slot k -> gate corner index, seen from behind
FRONT_PERMUTATION = np.arange(4)
_UNMATCHED = 1e9


@dataclass
class Association:
    """
    One detection in a frame matched to one gate of the map.

    === Attributes ===
    detection:
        Index of the detection (label line) within the frame.
    gate:
        Index of the gate in the GateMap.
    corner_ids:
        Gate corner index for each label slot TL, TR, BR, BL (4,).
    front:
        True if the camera sees the gate from its +normal side.
    cost_px:
        Mean pixel distance between labelled and predicted corners at match time.
    num_corners:
        Number of corners that contributed to 'cost_px'.
    """
    detection: int
    gate: int
    corner_ids: np.ndarray
    front: bool
    cost_px: float
    num_corners: int


@dataclass
class Observations:
    """
    Per-corner measurements for one frame, ready for factors or PnP.

    === Attributes ===
    p_w:
        Gate corners in world coordinates (M, 3).
    uv:
        Labelled pixels (M, 2).
    gate:
        Gate index per measurement (M,).
    corner:
        Gate corner index per measurement (M,).
    """
    p_w: np.ndarray
    uv: np.ndarray
    gate: np.ndarray
    corner: np.ndarray

    def __len__(self) -> int:
        return len(self.uv)

    @classmethod
    def empty(cls) -> Observations:
        return cls(np.empty((0, 3)), np.empty((0, 2)), np.empty(0, int), np.empty(0, int))


def visible_side(gates: GateMap, p_wc: np.ndarray) -> np.ndarray:
    """
    Which side of each gate plane the camera is on.

    Args:
        gates: Gate map.
        p_wc: Camera centre in world coordinates (3,).

    Returns:
        (G,) bool, True where the camera is on the +normal ("front") side.
    """

    return np.einsum("gi,gi->g", gates.normals, p_wc - gates.centers) > 0.0


def predict_gate_pixels(camera: Camera, gates: GateMap, w_T_w_b: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Predicted pixels of every gate's corners, in label-slot order.

    Args:
        camera: Camera model.
        gates: Gate map.
        w_T_w_b: Predicted body pose in world coordinates (4, 4).

    Returns:
        A tuple of four arrays:
            uv: (G, 4, 2) predicted pixels, slot order TL, TR, BR, BL as they would be
                labelled from this viewpoint.
            valid: (G, 4) bool, projection valid and inside the image.
            corner_ids: (G, 4) gate corner index per label slot.
            front: (G,) bool, camera on the +normal side.
    """
    front = visible_side(gates, camera.camera_center_w(w_T_w_b))
    corner_ids = np.where(front[:, None], FRONT_PERMUTATION, BACK_PERMUTATION)
    corners = np.take_along_axis(gates.corners_w, corner_ids[:, :, None], axis=1)  # (G, 4, 3)
    uv, valid = camera.project_world(w_T_w_b, corners.reshape(-1, 3))
    valid &= camera.in_image(uv, border=-20.0)   # allow a little slack past the border

    return uv.reshape(-1, 4, 2), valid.reshape(-1, 4), corner_ids, front


def associate(frame: Frame, camera: Camera, gates: GateMap, w_T_w_b: np.ndarray,
              max_px: float = 60.0, min_corners: int = 2) -> list[Association]:
    """
    Match a frame's detections to map gates from a predicted body pose.

    Args:
        frame: Frame with gate labels.
        camera: Camera model.
        gates: Gate map.
        w_T_w_b: Predicted body pose in world coordinates (4, 4).
        max_px: Reject matches whose mean corner distance exceeds this (pixels).
        min_corners: Minimum number of corners that must be both labelled and validly
            predicted for a pair to be considered.

    Returns:
        A list of Association, at most one per detection and per gate.
    """

    if frame.num_detections == 0:
        return []

    pred_uv, pred_valid, corner_ids, front = predict_gate_pixels(camera, gates, w_T_w_b)
    D, G = frame.num_detections, len(gates)
    cost = np.full((D, G), _UNMATCHED)
    count = np.zeros((D, G), dtype=int)

    for d in range(D):
        lab_ok = frame.visible[d] & np.isfinite(frame.corners_px[d]).all(axis=1)

        for g in range(G):
            both = lab_ok & pred_valid[g]
            n = int(both.sum())

            if n >= min_corners:
                err = np.linalg.norm(frame.corners_px[d][both] - pred_uv[g][both], axis=1)
                cost[d, g] = err.mean()
                count[d, g] = n

    rows, cols = linear_sum_assignment(cost)
    out = []

    for d, g in zip(rows, cols):
        if cost[d, g] <= max_px:
            out.append(Association(detection=int(d), gate=int(g), corner_ids=corner_ids[g].copy(),
                                   front=bool(front[g]), cost_px=float(cost[d, g]),
                                   num_corners=int(count[d, g])))

    return out


def observations(
        frame: Frame, 
        associations: list[Association], 
        gates: GateMap,
        camera: Camera
    ) -> Observations:
    """
    Per-corner measurements from matched detections.

    Keeps a corner if it is labelled visible, finite, and inside the region the camera
    model can produce ('Camera.pixel_valid').

    Args:
        frame: Frame with gate labels.
        associations: Matches from 'associate'.
        gates: Gate map.
        camera: Camera model.

    Returns:
        Observations for this frame (possibly empty).
    """
    p_w, uv, gate, corner = [], [], [], []

    for a in associations:
        px = frame.corners_px[a.detection]
        ok = frame.visible[a.detection] & np.isfinite(px).all(axis=1)
        ok &= camera.pixel_valid(np.nan_to_num(px, nan=-1e6))

        for slot in np.nonzero(ok)[0]:
            c = int(a.corner_ids[slot])
            p_w.append(gates.corners_w[a.gate, c])
            uv.append(px[slot])
            gate.append(a.gate)
            corner.append(c)

    if not uv:
        return Observations.empty()

    return Observations(np.array(p_w), np.array(uv), np.array(gate), np.array(corner))
