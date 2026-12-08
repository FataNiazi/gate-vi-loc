"""3D roll-out figure for one flight: trajectory, body frames, gates and error over time.

Reads a saved run from ``<results_dir>/runs/<flight>/`` (written by run_flight.py or
``run_experiments.py --exp main``; nothing is re-run) and the flight's gate map, and
writes ``<results_dir>/figures/rollout_<flight>.pdf`` and ``.png`` (200 dpi):

    (a) 3D view of a time window: ground truth (black) and the estimate, body frames at
        evenly spaced keyframes (x/y/z = vermillion/green/blue; estimate solid, ground
        truth faded), grey error lines between them, the gates near the path and a
        marker at each gate passage.
    (b) Position error over the same window, with keyframes without gate observations
        shaded, gate passages as dashed lines and the frame times of (a) as ticks.

A gate passage is a ground-truth crossing of a gate's plane whose interpolated crossing
point lies inside the gate rectangle, widened by 0.3 m (``src.metrics.gate_passages``).
Times are seconds on the flight clock (0 = flight start), as stored in the run.

Usage::

    python scripts/plot_rollout.py --flight flight-06p-ellipse
    python scripts/plot_rollout.py --flight flight-06p-ellipse --auto error
    python scripts/plot_rollout.py --flight flight-08a-lemniscate --t0 4 --duration 10
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402
from matplotlib.patheffects import withStroke  # noqa: E402
from matplotlib.transforms import Bbox, blended_transform_factory  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import GateMap, load_config, load_flight  # noqa: E402
from src.metrics import Trajectory, gate_passages, position_errors  # noqa: E402
from src.pipeline import results_dir  # noqa: E402
from src.plotting import METHOD_STYLE, style  # noqa: E402

AXIS_COLORS = ("#D55E00", "#009E73", "#0072B2")  # body x, y, z: Okabe-Ito vermillion, green, blue
GATE_COLOR = "#E69F00"                           # Okabe-Ito orange
GT_FRAME_ALPHA = 0.3                             # ground-truth body frames are drawn faded
GATE_RADIUS_M = 3.0                              # draw gates whose centre is this close to the GT path
FRAME_SCALE = 0.03                               # body-axis length / largest extent of the window
HALO = [withStroke(linewidth=2.0, foreground="white")]  # keeps labels readable over lines
RC = {"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
      "legend.fontsize": 7, "grid.color": "0.88", "grid.linewidth": 0.4, "pdf.fonttype": 42}


@dataclass
class Run:
    """
    The parts of a saved run that the figure needs.

    === Attributes ===
    method:
        Name of the plotted method, e.g. "gate_vio_batch".
    est:
        Trajectory of the plotted method.
    gt:
        Ground truth at the same keyframes.
    online:
        The ``gate_vio_online`` trajectory, or None if it is missing or is ``est``.
    num_obs:
        Gate-corner factors per keyframe (K,).
    """
    method: str
    est: Trajectory
    gt: Trajectory
    online: Trajectory | None
    num_obs: np.ndarray


@dataclass
class Passage:
    """
    One flight through a gate.

    === Attributes ===
    t:
        Interpolated crossing time in seconds.
    gate:
        Gate index into the GateMap.
    p_w:
        Interpolated crossing point in world coordinates (3,).
    """
    t: float
    gate: int
    p_w: np.ndarray


def load_run(run_dir: Path, method: str) -> Run:
    """
    Load the plotted method, ground truth, iSAM2 online estimate and observation counts.

    Args:
        run_dir: ``<results_dir>/runs/<flight>/``.
        method: Method name (file stem of the trajectory).

    Returns:
        A Run instance.
    """
    run_dir = Path(run_dir)
    path = run_dir / f"{method}.npz"
    if not path.exists():
        found = sorted(f.stem for f in run_dir.glob("*.npz") if f.stem not in ("ground_truth", "diagnostics"))
        raise SystemExit(f"{path} not found; methods in {run_dir}: {', '.join(found) or 'none'}")
    gt = Trajectory.load(run_dir / "ground_truth.npz")
    est = Trajectory.load(path)
    online_path = run_dir / "gate_vio_online.npz"
    online = Trajectory.load(online_path) if method != "gate_vio_online" and online_path.exists() else None
    num_obs = np.load(run_dir / "diagnostics.npz")["num_obs"]
    if len(num_obs) != len(gt):
        raise ValueError(f"{run_dir}: diagnostics has {len(num_obs)} keyframes, ground truth {len(gt)}")
    return Run(method, est, gt, online, num_obs)


def passages_of(gt: Trajectory, gates: GateMap) -> list[Passage]:
    """
    Gate passages of the ground truth (``src.metrics.gate_passages``) with their points.

    The crossing point is the ground-truth position linearly interpolated at the
    crossing time, i.e. the same point at which the passage was detected.

    Args:
        gt: Ground-truth trajectory.
        gates: Gate map.

    Returns:
        Passages sorted by time.
    """
    times, idx = gate_passages(gt, gates)
    ok = gt.valid & np.isfinite(gt.p_wb).all(axis=1)
    t, p = gt.t[ok], gt.p_wb[ok]
    return [Passage(float(tc), int(g), np.array([np.interp(tc, t, p[:, i]) for i in range(3)]))
            for tc, g in zip(times, idx)]


def choose_window(t: np.ndarray, passages: list[Passage], err: np.ndarray, duration: float,
                  mode: str) -> float:
    """
    Start time of an automatically chosen window.

    ``passes`` takes the window with the most gate passages; among equally good windows
    it takes the one whose passages are best centred. ``error`` centres the window on
    the largest position error. Both are clipped to the flight.

    Args:
        t: Keyframe times (K,).
        passages: Gate passages from ``passages_of``.
        err: Position error of the plotted method (K,), NaN where invalid.
        duration: Window length in seconds.
        mode: "passes" or "error".

    Returns:
        The window start in seconds.
    """
    latest = max(t[0], t[-1] - duration)
    if mode == "error":
        if not np.isfinite(err).any():
            return float(t[0])
        k = int(np.nanargmax(err))
        return float(np.clip(t[k] - duration / 2, t[0], latest))
    tp = np.array([e.t for e in passages])
    starts = t[t <= latest]
    if len(tp) == 0 or len(starts) == 0:
        return float(t[0])
    lo = np.searchsorted(tp, starts, side="left")
    hi = np.searchsorted(tp, starts + duration, side="right")
    count = hi - lo
    best = np.nonzero(count == count.max())[0]
    if count.max() == 0:
        return float(t[0])
    off = [abs(0.5 * (tp[lo[i]] + tp[hi[i] - 1]) - (starts[i] + duration / 2)) for i in best]
    return float(starts[best[int(np.argmin(off))]])


def frame_indices(window: np.ndarray, valid: np.ndarray, max_frames: int) -> np.ndarray:
    """
    Up to ``max_frames`` evenly spaced keyframes of the window with a valid estimate.

    Args:
        window: Keyframe indices in the window, increasing.
        valid: Validity of the estimate per keyframe (K,).
        max_frames: Maximum number of frames.

    Returns:
        Selected keyframe indices, increasing.
    """
    idx = window[valid[window]]
    if len(idx) <= max_frames:
        return idx
    return idx[np.unique(np.linspace(0, len(idx) - 1, max_frames).round().astype(int))]


def no_obs_spans(t: np.ndarray, num_obs: np.ndarray) -> list[tuple[float, float]]:
    """
    Time spans of consecutive keyframes without gate observations.

    Each span reaches half a keyframe interval past its first and last keyframe, so a
    single keyframe without observations still shows.

    Args:
        t: Keyframe times (K,).
        num_obs: Gate-corner factors per keyframe (K,).

    Returns:
        (start, end) pairs in seconds.
    """
    if len(t) == 0:
        return []
    dt = np.median(np.diff(t)) if len(t) > 1 else 0.0
    m = np.concatenate([[False], num_obs == 0, [False]]).astype(int)
    starts, ends = np.nonzero(np.diff(m) == 1)[0], np.nonzero(np.diff(m) == -1)[0] - 1
    return [(t[a] - dt / 2, t[b] + dt / 2) for a, b in zip(starts, ends)]


def _axis_segments(T_wb: np.ndarray, length: float) -> list[np.ndarray]:
    """Per body axis, the (F, 2, 3) segments from each frame origin along that axis."""
    p = T_wb[:, :3, 3]
    return [np.stack([p, p + length * T_wb[:, :3, i]], axis=1) for i in range(3)]


def _style_3d(ax) -> None:
    """Transparent panes, light grid, few ticks."""
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
        axis.line.set_linewidth(0.6)
        axis.set_major_locator(MaxNLocator(4))
    ax.tick_params(pad=0)


def frame_label_groups(p_w: np.ndarray, radius: float) -> list[tuple[np.ndarray, str]]:
    """
    Frame numbers to write in 3D, merged for frames at nearly the same position.

    Frames closer than ``radius`` to a frame already in a group join that group (e.g.
    while the drone hovers), so their numbers become one label like "1,2,3".

    Args:
        p_w: Frame positions in world coordinates (F, 3), in frame order.
        radius: Merge distance in meters.

    Returns:
        (position of the group's first frame (3,), label) pairs.
    """
    groups: list[list[int]] = []
    for i, p in enumerate(p_w):
        for grp in groups:
            if np.min(np.linalg.norm(p_w[grp] - p, axis=1)) < radius:
                grp.append(i)
                break
        else:
            groups.append([i])
    return [(p_w[grp[0]], ",".join(str(i + 1) for i in grp)) for grp in groups]


def legend_entries(run: Run) -> tuple[list, list[str]]:
    """
    Handles and labels for the shared legend, filled column by column (3 columns).

    Args:
        run: The loaded run.

    Returns:
        A tuple (handles, labels).
    """
    def label(m: str) -> str:
        return METHOD_STYLE.get(m, {}).get("label", m)

    paths = [(Line2D([], [], lw=1.0, **style("ground_truth")), "Ground truth"),
             (Line2D([], [], lw=1.1, **style(run.method)), label(run.method))]
    if run.online is not None:
        paths.append((Line2D([], [], lw=0.8, alpha=0.8, **style("gate_vio_online")), label("gate_vio_online")))
    scene = [((Line2D([], [], color=AXIS_COLORS[0], lw=1.4), Line2D([], [], color=AXIS_COLORS[1], lw=1.4),
               Line2D([], [], color=AXIS_COLORS[2], lw=1.4)), "body x / y / z (GT faded)"),
             (Line2D([], [], color="0.5", lw=0.6), "error at frame times"),
             (Patch(facecolor=(*matplotlib.colors.to_rgb(GATE_COLOR), 0.15), edgecolor=GATE_COLOR, lw=1.0),
              "gate")]
    events = [(Line2D([], [], ls="none", marker="D", ms=4, mfc=GATE_COLOR, mec="black", mew=0.5),
               "gate passage"),
              (Patch(facecolor="0.88", edgecolor="none"), "no gate observation"),
              (Line2D([], [], color="black", lw=1.0, marker="|", ls="none", ms=6), "frame times, numbered")]
    entries = paths + scene + events
    return [h for h, _ in entries], [s for _, s in entries]


def plot_3d(ax, run: Run, gates: GateMap, window: np.ndarray, frames: np.ndarray,
            passages: list[Passage], near: list[int]) -> np.ndarray:
    """
    Panel (a): paths, body frames, error lines, gates and passages in 3D.

    Args:
        ax: A 3D axes.
        run: The loaded run.
        gates: Gate map.
        window: Keyframe indices of the window.
        frames: Keyframe indices where body frames are drawn.
        passages: Gate passages inside the window.
        near: Indices of the gates to draw.

    Returns:
        The box aspect (3,) = extent of the plotted region per axis in meters, for
        ``ax.set_box_aspect`` (equal scale on all axes).
    """
    p_gt = run.gt.p_wb[window]
    p_est = np.where(run.est.valid[window, None], run.est.p_wb[window], np.nan)
    points = np.concatenate([p_gt, p_est[np.isfinite(p_est).all(axis=1)]]
                            + [gates.corners_w[g] for g in near])
    lo, hi = points.min(axis=0), points.max(axis=0)
    length = FRAME_SCALE * float(np.max(hi - lo))

    ax.computed_zorder = False  # draw in the order given by zorder, not by depth
    for g in near:
        c = gates.corners_w[g]
        ax.add_collection3d(Poly3DCollection([c], facecolor=GATE_COLOR, alpha=0.15, edgecolor="none",
                                             zorder=1))
        loop = np.vstack([c, c[:1]])
        ax.plot(*loop.T, color=GATE_COLOR, lw=1.0, zorder=2)
        top = 0.5 * (c[0] + c[1])
        ax.text(*(top + [0.0, 0.0, 0.08 * (hi[2] - lo[2]) + 0.1]), gates.names[g], fontsize=6.5,
                color="#8C5A00", ha="center", va="bottom", zorder=10, path_effects=HALO)

    ax.plot(*p_gt.T, lw=1.0, zorder=3, **style("ground_truth"))
    ax.plot(*p_est.T, lw=1.0, zorder=4, **style(run.method))
    gt_f, est_f = run.gt.T_wb[frames], run.est.T_wb[frames]
    err_seg = np.stack([gt_f[:, :3, 3], est_f[:, :3, 3]], axis=1)
    ax.add_collection3d(Line3DCollection(err_seg, colors="0.5", linewidths=0.6, zorder=5))
    for segs_gt, segs_est, col in zip(_axis_segments(gt_f, length), _axis_segments(est_f, length), AXIS_COLORS):
        ax.add_collection3d(Line3DCollection(segs_gt, colors=col, linewidths=1.2, alpha=GT_FRAME_ALPHA, zorder=6))
        ax.add_collection3d(Line3DCollection(segs_est, colors=col, linewidths=1.4, zorder=7))
    for p, text in frame_label_groups(est_f[:, :3, 3], 2.0 * length):   # numbers match the ticks in (b)
        ax.text(*(p - [0.0, 0.0, 1.3 * length]), text, fontsize=5.5, color="0.15", ha="center", va="top",
                zorder=10, path_effects=HALO)
    if passages:
        x = np.array([e.p_w for e in passages])
        ax.scatter(*x.T, marker="D", s=14, facecolor=GATE_COLOR, edgecolor="black", linewidth=0.5,
                   depthshade=False, zorder=9)

    pad = 0.02 * np.max(hi - lo)
    lo, hi = lo - pad, hi + pad
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_zlim(lo[2], hi[2])
    aspect = np.maximum(hi - lo, 1e-3)
    ax.set_box_aspect(aspect)
    ax.set_proj_type("ortho")
    ax.set_xlabel("x [m]", labelpad=0)
    ax.set_ylabel("y [m]", labelpad=0)
    ax.set_zlabel("z [m]", labelpad=-2)
    _style_3d(ax)
    return aspect


def plot_error(ax, run: Run, gates: GateMap, window: np.ndarray, frames: np.ndarray,
               passages: list[Passage]) -> list:
    """
    Panel (b): position error over the window with observation gaps, passages and frame ticks.

    Args:
        ax: A 2D axes.
        run: The loaded run.
        gates: Gate map.
        window: Keyframe indices of the window.
        frames: Keyframe indices where body frames are drawn in panel (a).
        passages: Gate passages inside the window.

    Returns:
        The gate-name Text objects above the axes (see ``stagger_labels``).
    """
    t = run.gt.t[window]
    for a, b in no_obs_spans(t, run.num_obs[window]):
        ax.axvspan(a, b, color="0.88", lw=0, zorder=0)
    if run.online is not None:
        ax.plot(t, position_errors(run.online, run.gt)[window], lw=0.8, alpha=0.8, zorder=2,
                **style("gate_vio_online"))
    ax.plot(t, position_errors(run.est, run.gt)[window], lw=1.1, zorder=3, **style(run.method))

    top = blended_transform_factory(ax.transData, ax.transAxes)
    names = []
    for e in passages:
        ax.axvline(e.t, ls="--", lw=0.6, color="0.35", zorder=1)
        names.append(ax.text(e.t, 1.01, gates.names[e.gate], transform=top, ha="center", va="bottom",
                             fontsize=6.5, color="0.25", clip_on=False))
    ax.vlines(run.gt.t[frames], 0.0, 0.06, transform=top, color="black", lw=1.0, zorder=4)
    for i, k in enumerate(frames):
        ax.text(run.gt.t[k], 0.07, str(i + 1), transform=top, fontsize=5.5, color="0.15", ha="center",
                va="bottom", zorder=5, path_effects=HALO)

    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(bottom=0.0)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("position error [m]")
    ax.spines[["top", "right"]].set_visible(False)
    return names


def stagger_labels(fig, labels: list, pad_px: float = 3.0) -> None:
    """
    Move overlapping labels above the axes onto extra rows (greedy, left to right).

    Args:
        fig: The figure (drawn once here to measure the labels).
        labels: Text objects at y = 1.01 in a blended (data x, axes y) transform.
        pad_px: Minimum horizontal gap between labels on one row, in pixels.
    """
    if not labels:
        return
    fig.draw_without_rendering()
    renderer = fig.canvas.get_renderer()
    ext = [lab.get_window_extent(renderer) for lab in labels]
    ax_h = labels[0].axes.get_window_extent(renderer).height
    row_end: list[float] = []
    for lab, bb in sorted(zip(labels, ext), key=lambda e: e[1].x0):
        row = next((r for r, end in enumerate(row_end) if bb.x0 >= end + pad_px), len(row_end))
        if row == len(row_end):
            row_end.append(bb.x1)
        row_end[row] = bb.x1
        lab.set_y(1.01 + row * 1.1 * bb.height / ax_h)


def fit_3d(fig, ax, aspect: np.ndarray, region: tuple[float, float, float, float]) -> float:
    """
    Place the 3D axes in ``region`` and zoom it as far as its axes and labels still fit.

    Args:
        fig: The figure.
        ax: The 3D axes.
        aspect: Box aspect from ``plot_3d``.
        region: (left, bottom, right, top) in figure fractions.

    Returns:
        The zoom factor used.
    """
    x0, y0, x1, y1 = region
    ax.set_position([x0, y0, x1 - x0, y1 - y0])
    W, H = fig.bbox.width, fig.bbox.height
    for zoom in np.arange(2.0, 0.49, -0.05):
        ax.set_box_aspect(aspect, zoom=zoom)
        fig.draw_without_rendering()
        renderer = fig.canvas.get_renderer()
        bbs = [a.get_tightbbox(renderer) for a in (ax.xaxis, ax.yaxis, ax.zaxis)]
        bb = Bbox.union([b for b in bbs if b is not None])
        if bb.x0 >= x0 * W and bb.x1 <= x1 * W and bb.y0 >= y0 * H and bb.y1 <= y1 * H:
            return float(zoom)
    return float(zoom)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flight", required=True, help="flight name, e.g. flight-06p-ellipse")
    ap.add_argument("--method", default="gate_vio_batch", help="trajectory to plot (file stem in the run)")
    ap.add_argument("--t0", type=float, default=None, help="window start in s from flight start (default: --auto)")
    ap.add_argument("--duration", type=float, default=20.0, help="window length in s")
    ap.add_argument("--auto", choices=("passes", "error"), default="passes",
                    help="without --t0: window with the most gate passages, or centred on the largest error")
    ap.add_argument("--max-frames", type=int, default=10, help="body frames drawn in the window")
    ap.add_argument("--elev", type=float, default=30.0, help="3D view elevation in degrees")
    ap.add_argument("--azim", type=float, default=-30.0,
                    help="3D view azimuth in degrees (default -30 shows the gates of the ellipse and "
                         "lemniscate tracks nearly face-on)")
    ap.add_argument("--config", default=None, help="config YAML (default: config/default.yaml)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    run = load_run(results_dir(cfg, "runs", args.flight), args.method)
    gates = load_flight(args.flight, cfg, frames=False).gates
    t = run.gt.t
    if not np.allclose(run.est.t, t, atol=1e-9):
        raise ValueError(f"{args.method} and ground truth are not sampled at the same keyframes")

    passages_all = passages_of(run.gt, gates)
    if args.t0 is None:
        t0 = choose_window(t, passages_all, position_errors(run.est, run.gt), args.duration, args.auto)
    else:
        t0 = args.t0
    window = np.nonzero((t >= t0) & (t <= t0 + args.duration))[0]
    if len(window) < 2:
        raise SystemExit(f"window [{t0:.1f}, {t0 + args.duration:.1f}] s has no keyframes "
                         f"(flight spans {t[0]:.1f}-{t[-1]:.1f} s)")
    passages = [e for e in passages_all if t[window[0]] <= e.t <= t[window[-1]]]
    frames = frame_indices(window, run.est.valid, args.max_frames)
    p_gt = run.gt.p_wb[window]
    near = [g for g in range(len(gates))
            if np.min(np.linalg.norm(p_gt - gates.centers[g], axis=1)) <= GATE_RADIUS_M]

    with plt.rc_context(RC):
        fig = plt.figure(figsize=(6.5, 7.0))
        ax2 = fig.add_axes([0.1, 0.07, 0.87, 0.24])
        stagger_labels(fig, plot_error(ax2, run, gates, window, frames, passages))
        handles, labels = legend_entries(run)
        leg = fig.legend(handles, labels, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.995),
                         frameon=False, handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)},
                         handlelength=2.2, columnspacing=1.5)
        # Panel (a) gets the space between the legend and panel (b) with its labels.
        fig.draw_without_rendering()
        renderer, to_fig = fig.canvas.get_renderer(), fig.transFigure.inverted()
        legend_bottom = to_fig.transform(leg.get_window_extent(renderer))[0, 1]
        b_top = to_fig.transform(ax2.get_tightbbox(renderer))[1, 1]
        ax3 = fig.add_axes([0.0, 0.0, 1.0, 1.0], projection="3d")
        ax3.view_init(elev=args.elev, azim=args.azim)
        aspect = plot_3d(ax3, run, gates, window, frames, passages, near)
        fit_3d(fig, ax3, aspect, (0.03, b_top + 0.015, 0.97, legend_bottom - 0.005))
        fig.text(0.01, 0.995, "(a)", fontsize=9, fontweight="bold", va="top")
        fig.text(0.01, b_top, "(b)", fontsize=9, fontweight="bold", va="top")
        out = results_dir(cfg, "figures") / f"rollout_{args.flight}"
        fig.savefig(out.with_suffix(".pdf"))
        fig.savefig(out.with_suffix(".png"), dpi=200)
        plt.close(fig)

    err = position_errors(run.est, run.gt)[window]
    print(f"{args.flight}  {args.method}  window {t[window[0]]:.2f}-{t[window[-1]]:.2f} s "
          f"(flight {t[0]:.1f}-{t[-1]:.1f} s)  error mean {np.nanmean(err):.3f} m, max {np.nanmax(err):.3f} m")
    print(f"  {len(passages)} gate passages: " + ", ".join(f"{gates.names[e.gate]} {e.t:.2f}" for e in passages))
    print(f"  gates drawn: {', '.join(gates.names[g] for g in near)};  frames at "
          + " ".join(f"{t[k]:.1f}" for k in frames))
    print(f"wrote {out.with_suffix('.pdf')} and .png")


if __name__ == "__main__":
    main()
