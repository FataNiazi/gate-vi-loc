"""Plotting helpers for Gate-VIO (matplotlib, headless-safe).

Figures are written as PDF (for the report) unless the path says otherwise. Colours
are fixed per method so every figure in the report uses the same legend.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data import GateMap  # noqa: E402
from .metrics import Trajectory, position_errors  # noqa: E402

METHOD_STYLE = {
    "ground_truth": {"color": "black", "label": "Ground truth", "ls": "-"},
    "imu_only": {"color": "#999999", "label": "IMU only", "ls": ":"},
    "pnp": {"color": "#E69F00", "label": "Per-frame PnP", "ls": "none", "marker": "."},
    "gate_vio_online": {"color": "#56B4E9", "label": "Gate-VIO online (iSAM2)", "ls": "-"},
    "gate_vio_smoothed": {"color": "#0072B2", "label": "Gate-VIO smoothed (iSAM2)", "ls": "--"},
    "gate_vio_batch": {"color": "#0072B2", "label": "Gate-VIO smoothed (batch)", "ls": "-"},
    "gate_vio_oracle_online": {"color": "#009E73", "label": "Gate-VIO online, oracle assoc.", "ls": "-"},
    "gate_vio_oracle_smoothed": {"color": "#009E73", "label": "Gate-VIO smoothed, oracle assoc.", "ls": "--"},
    "gate_vio_oracle_batch": {"color": "#009E73", "label": "Gate-VIO batch, oracle assoc.", "ls": "-"},
}


def style(name: str) -> dict:
    """Matplotlib style kwargs for a method name (unknown names get defaults)."""
    s = METHOD_STYLE.get(name, {"label": name, "ls": "-"})
    out = {"label": s["label"], "linestyle": s["ls"]}
    if "color" in s:
        out["color"] = s["color"]
    if "marker" in s:
        out["marker"] = s["marker"]
        out["markersize"] = 3
    return out


def _save(fig, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_topview(trajs: dict[str, Trajectory], gt: Trajectory, gates: GateMap, path: Path,
                 title: str = "") -> None:
    """
    Top view (x-y) of estimated trajectories, ground truth and gates.

    Args:
        trajs: Trajectories by method name.
        gt: Ground truth trajectory.
        gates: Gate map (each gate drawn as its top edge).
        path: Output file.
        title: Figure title.
    """
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(gt.p_wb[:, 0], gt.p_wb[:, 1], lw=1.5, **style("ground_truth"))
    for name, tr in trajs.items():
        p = np.where(tr.valid[:, None], tr.p_wb, np.nan)
        ax.plot(p[:, 0], p[:, 1], lw=1.0, **style(name))
    for g in range(len(gates)):
        tl, tr_ = gates.corners_w[g, 0], gates.corners_w[g, 1]
        ax.plot([tl[0], tr_[0]], [tl[1], tr_[1]], color="red", lw=3)
        ax.annotate(gates.names[g], gates.centers[g, :2], fontsize=7, color="red")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal", adjustable="datalim")
    ax.legend(fontsize=7, loc="best")
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_error_vs_time(trajs: dict[str, Trajectory], gt: Trajectory, num_obs: np.ndarray,
                       path: Path, title: str = "", ymax: float | None = None) -> None:
    """
    Position error over time, with keyframes without gate observations shaded.

    Args:
        trajs: Trajectories by method name.
        gt: Ground truth at the same times.
        num_obs: Corner observations per keyframe (K,).
        path: Output file.
        title: Figure title.
        ymax: Optional upper y limit (m).
    """
    fig, ax = plt.subplots(figsize=(7, 3))
    t = gt.t
    no_obs = num_obs == 0
    ax.fill_between(t, 0, 1, where=no_obs, transform=ax.get_xaxis_transform(),
                    color="0.85", step="mid", label="no gate visible")
    for name, tr in trajs.items():
        ax.plot(t, position_errors(tr, gt), lw=0.9, **style(name))
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.set_yscale("log")
    if ymax:
        ax.set_ylim(top=ymax)
    ax.legend(fontsize=7, loc="upper left", ncol=2)
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_error_by_gap(results: dict[str, dict], path: Path, title: str = "") -> None:
    """
    Median (and 90th percentile) position error vs time since the last gate observation.

    Args:
        results: Method name -> ``metrics.error_by_gap`` output.
        path: Output file.
        title: Figure title.
    """
    fig, ax = plt.subplots(figsize=(5, 3))
    for name, r in results.items():
        edges = np.asarray(r["edges"], dtype=float)
        labels = [f"{lo:g}-{hi:g}" if hi < 1e6 else f">{lo:g}" for lo, hi in zip(edges[:-1], edges[1:])]
        x = np.arange(len(labels))
        s = style(name)
        s.pop("marker", None)
        s["linestyle"] = "-"
        ax.plot(x, r["median"], marker="o", **s)
        ax.fill_between(x, r["median"], r["p90"], color=s.get("color"), alpha=0.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_xlabel("time since last gate observation [s]")
    ax.set_ylabel("position error [m] (median, p90)")
    ax.set_yscale("log")
    ax.legend(fontsize=7)
    ax.set_title(title, fontsize=9)
    _save(fig, path)


def plot_sweep(table, param: str, metric: str, path: Path, xlabel: str, ylabel: str,
               title: str = "") -> None:
    """
    Metric vs a swept parameter: mean +- std over all flights and seeds, one line per method.

    Args:
        table: pandas DataFrame with columns ``method``, ``param_value`` and ``metric``.
        param: Parameter name (unused; kept for existing callers).
        metric: Column to plot.
        path: Output file.
        xlabel: X-axis label.
        ylabel: Y-axis label.
        title: Figure title; empty for none.
    """
    fig, ax = plt.subplots(figsize=(5, 3))
    for method, grp in table.groupby("method"):
        agg = grp.groupby("param_value")[metric].agg(["mean", "std"]).reset_index()
        s = style(method)
        s.pop("marker", None)
        s["linestyle"] = "-"
        ax.errorbar(agg["param_value"], agg["mean"], yerr=agg["std"].fillna(0), marker="o",
                    capsize=3, **s)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7)
    if title:
        ax.set_title(title, fontsize=9)
    _save(fig, path)


def overlay_corners(image_path: Path, labelled: np.ndarray, projected: np.ndarray,
                    path: Path, text: str = "") -> bool:
    """
    Draw labelled corners (green) and ground-truth projections (red) on a camera image.

    Args:
        image_path: Source image.
        labelled: Labelled pixels (M, 2).
        projected: Projected pixels (M, 2), same order.
        path: Output image (jpg/png).
        text: Caption written in the corner of the image.

    Returns:
        False if the image could not be read.
    """
    import cv2
    if not Path(image_path).exists():
        return False
    img = cv2.imread(str(image_path))
    if img is None:
        return False
    for (u, v), (pu, pv) in zip(labelled, projected):
        cv2.circle(img, (int(round(u)), int(round(v))), 4, (0, 200, 0), 1, cv2.LINE_AA)
        if np.isfinite([pu, pv]).all():
            cv2.circle(img, (int(round(pu)), int(round(pv))), 2, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.line(img, (int(round(u)), int(round(v))), (int(round(pu)), int(round(pv))),
                     (0, 255, 255), 1, cv2.LINE_AA)
    if text:
        cv2.putText(img, text, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)
    return True
