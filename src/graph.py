"""Gate-VI-Loc estimator: integrates IMUs with corner factor projections in GTSAM.

Representation of states for each keyframe k (variables with shorthand symbol B, V and X in gtsam.symbol_shorthand):

    X(k)  world coordinate representation of body pose (Pose3) w_T_w_b
    V(k)  world coordinate representation of body velocity (3,)
    B(k)  bias in IMU (imuBias.ConstantBias)
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, V, X

from .camera import Camera
from .correspondence import Association, Observations, associate, observations
from .data import Flight, Frame
from .factors import corner_noise_model, gate_corner_factor
from .metrics import Trajectory


# ------------------------- Configuration helpers --------------------------

def imu_params(imu_cfg: dict) -> gtsam.PreintegrationCombinedParams:
    """
    Preintegration parameters with a gravity component acting against the positive Z axis of the world.

    Noise densities are continuous in time (for a square root of Hz). GTSAM then multiplies by dt.

    Args:
        imu_cfg: IMU sub-config parameter block.

    Returns:
        gtsam.PreintegrationCombinedParams.
    """
    p = gtsam.PreintegrationCombinedParams.MakeSharedU(float(imu_cfg["gravity"]))
    I3 = np.eye(3)
    p.setAccelerometerCovariance(I3 * float(imu_cfg["accel_noise_density"]) ** 2)
    p.setGyroscopeCovariance(I3 * float(imu_cfg["gyro_noise_density"]) ** 2)
    p.setIntegrationCovariance(I3 * float(imu_cfg["integration_cov"]))
    p.setBiasAccCovariance(I3 * float(imu_cfg["accel_bias_rw"]) ** 2)
    p.setBiasOmegaCovariance(I3 * float(imu_cfg["gyro_bias_rw"]) ** 2)

    # GTSAM 4.2 only: biasAccOmegaInit is set to 6x6 identity as a default value which gets preintegrated on the covariance
    # matrix on each imu sample thus scaling up covariance of rotational and linear velocity matrix by ~1e6. This was
    # removed in GTSAM 4.3.
    if hasattr(p, "setBiasAccOmegaInit"):
        p.setBiasAccOmegaInit(np.eye(6) * float(imu_cfg.get("bias_acc_omega_init", 1e-8)))

    return p


def relinearize_threshold(value):
    """
    Relinearize threshold configuration parameter for iSAM2.

    A single value is applied to every variable. A dictionary '{pose, velocity, bias}' can be used to set thresholds
    corresponding to these variables (variables represented by X, V, B respectively). Since biases do not change as much as
    poses, a very small threshold must be used on biases to trigger relinearization.

    Args:
        value: float or dictionary representation {pose, velocity, bias}

    Returns:
        Float value or value of type gtsam.ISAM2ThresholdMap.
    """

    if not isinstance(value, dict):
        return float(value)
    
    m = gtsam.ISAM2ThresholdMap()
    m.insert(("x", np.full(6, float(value["pose"]))))
    m.insert(("v", np.full(3, float(value["velocity"]))))
    m.insert(("b", np.full(6, float(value["bias"]))))

    return m


def pose3(T: np.ndarray) -> gtsam.Pose3:
    """gtsam.Pose3 representing (4, 4) homogeneous transform matrix."""

    return gtsam.Pose3(gtsam.Rot3(np.asarray(T[:3, :3], dtype=float)),
                       np.asarray(T[:3, 3], dtype=float))


def initial_state(flight: Flight, t: float) -> tuple[gtsam.Pose3, np.ndarray]:
    """
    Returns actual body pose and velocity at time t of the flight.

    Args:
        flight: A flight data structure.
        t: flight clock time in seconds.

    Returns:
        tuple containing ground truth pose w_T_w_b (represented by Pose3) and ground truth velocity (represented by 3-vector in world frame)
    """
    p, R, v = flight.gt.at(t)

    return gtsam.Pose3(gtsam.Rot3(R[0]), p[0]), v[0]


def initial_bias(flight: Flight, t_first: float, imu_cfg: dict) -> gtsam.imuBias.ConstantBias:
    """
    Zero, or IMU bias estimate when the drone is stationary near 't_first'.

    Using these static sample we can estimate:
    gyro bias as the average angular rate and accelerometer bias as the average of (specific force - w_R_w_b^T g_up)
    If there are less than 100 sample the bias is assumed to be 0.

    Args:
        flight: Flight data.
        t_first: Time of keyframe (seconds).
        imu_cfg: config settings of IMU.

    Returns:
        gtsam.imuBias.ConstantBias
    """
    zero = gtsam.imuBias.ConstantBias(np.zeros(3), np.zeros(3))

    if imu_cfg.get("init_bias", "zero") != "static":
        return zero

    window = float(imu_cfg.get("static_window", 1.0))
    v_max = float(imu_cfg.get("static_speed_max", 0.1))
    t_lo = max(t_first - window, flight.imu.t[0], flight.gt.t[0])
    t_hi = min(t_first + window, flight.imu.t[-1], flight.gt.t[-1])
    m = (flight.imu.t >= t_lo) & (flight.imu.t <= t_hi)

    if m.sum() >= 2:
        _, _, v = flight.gt.at(flight.imu.t[m])
        m[np.nonzero(m)[0][np.linalg.norm(v, axis=1) > v_max]] = False
    
    if m.sum() < 100:
        warnings.warn(f"{flight.name}: no stationary period within {window} s of the first "
                      f"keyframe (speed < {v_max} m/s); starting from zero IMU bias")

        return zero

    _, R, _ = flight.gt.at(flight.imu.t[m])
    g_up = np.array([0.0, 0.0, float(imu_cfg["gravity"])])
    f_expected = np.einsum("nji,j->ni", R, g_up)    

    b_acc = (flight.imu.acc[m] - f_expected).mean(axis=0)
    b_gyro = flight.imu.gyro[m].mean(axis=0)

    return gtsam.imuBias.ConstantBias(b_acc, b_gyro)


def _diag(sigmas) -> gtsam.noiseModel.Diagonal:
    return gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sigmas, dtype=float))


# -------------------------------- Results ---------------------------------

@dataclass
class GateVIOResult:
    """
    Results of a single run of the Gate-VI-Loc.

    Attributes:
    online:
        Causal estimation of state of X(k) after keyframe k is added.
    smoothed:
        iSAM2 estimation of state X(k) of the keyframe.
    bias:
        Smoothed IMU bias of the keyframe (K, 6) in the order of accelerometer and gyroscope.
    num_obs:
        Number of corner factors of the keyframe (K,).
    associations:
        Gate associations of the keyframe.
    observations:
        Corner observations of the keyframe.
    runtime_s:
        Wall clock time of keyframe association and the corresponding iSAM2 update (K,).
    graph:
        Factor graph of the estimation problem (can be used for batch_optimize).
    values:
        iSAM2 estimate (of type gtsam.Values).
    """
    online: Trajectory
    smoothed: Trajectory
    bias: np.ndarray = field(repr=False)
    num_obs: np.ndarray = field(repr=False)
    associations: list[list[Association]] = field(repr=False)
    observations: list[Observations] = field(repr=False)
    runtime_s: np.ndarray = field(repr=False)
    graph: gtsam.NonlinearFactorGraph = field(repr=False)
    values: gtsam.Values = field(repr=False)



class GateVIO:
    """
    Incremental visual-inertial localization of gates using iSAM2.

    === Attributes ===
    flight:
        The flight used for estimation. Contains IMU, initialization pose, gate locations.
    camera:
        The camera model.
    cfg:
        Settings dictionary.
    frames:
        The frames used in keyframe processing. By default flight.keyframes(keyframe_hz)
        limited to the time_window.
    association_mode:
        Either ‘predicted’ (IMU predicted pose) or ‘gt’ (ground truth pose) modes.
    compute_covariance:
        If set to true, the causal marginal positional covariance of the keyframes is stored.
    """

    def __init__(
            self, 
            flight: Flight, 
            camera: Camera, 
            cfg: dict,
            frames: list[Frame] | None = None, 
            association_mode: str | None = None,
            compute_covariance: bool | None = None
        ) -> None:
        
        self.flight = flight
        self.camera = camera
        self.cfg = cfg
        self.frames = frames if frames is not None else default_keyframes(flight, cfg)

        if len(self.frames) < 2:
            raise ValueError(f"{flight.name}: need at least 2 keyframes, got {len(self.frames)}")

        self.association_mode = association_mode or cfg["association"]["mode"]

        if self.association_mode not in ("predicted", "gt"):
            raise ValueError(f"association mode must be 'predicted' or 'gt', got {self.association_mode!r}")

        self.compute_covariance = (cfg.get("covariance", {}).get("online", False)
                                   if compute_covariance is None else compute_covariance)
        self.params = imu_params(cfg["imu"])
        vis = cfg["vision"]
        self.corner_noise = corner_noise_model(vis["pixel_sigma"], vis.get("huber_k"))


    def run(self, verbose: bool = False) -> GateVIOResult:
        """
        Process frames.

        Args:
            verbose: true to print some information on progress of the algorithm.

        Returns:
            GateVIOResult.
        """
        cfg, flight = self.cfg, self.flight
        K = len(self.frames)
        t_kf = np.array([f.t for f in self.frames])

        isam_cfg = cfg.get("isam2", {})
        ip = gtsam.ISAM2Params()
        ip.setRelinearizeThreshold(relinearize_threshold(isam_cfg.get("relinearize_threshold", 0.01)))
        ip.relinearizeSkip = int(isam_cfg.get("relinearize_skip", 10))
        isam = gtsam.ISAM2(ip)
        full_graph = gtsam.NonlinearFactorGraph()

        # Initial state and priors
        pose0, vel0 = initial_state(flight, t_kf[0])
        bias0 = initial_bias(flight, t_kf[0], cfg["imu"])
        pri = cfg["priors"]
        graph = gtsam.NonlinearFactorGraph()
        graph.add(gtsam.PriorFactorPose3(X(0), pose0, _diag(pri["pose_sigma"])))
        graph.add(gtsam.PriorFactorVector(V(0), vel0, gtsam.noiseModel.Isotropic.Sigma(3, float(pri["vel_sigma"]))))
        graph.add(gtsam.PriorFactorConstantBias(
            B(0), bias0, _diag([pri["acc_bias_sigma"]] * 3 + [pri["gyro_bias_sigma"]] * 3)))
        values = gtsam.Values()
        values.insert(X(0), pose0)
        values.insert(V(0), vel0)
        values.insert(B(0), bias0)

        online_T = np.full((K, 4, 4), np.nan)
        online_v = np.full((K, 3), np.nan)
        cov_p_w = np.full((K, 3, 3), np.nan) if self.compute_covariance else None
        num_obs = np.zeros(K, dtype=int)
        runtime = np.zeros(K)
        all_assoc: list[list[Association]] = []
        all_obs: list[Observations] = []

        prev_pose, prev_vel, prev_bias = pose0, vel0, bias0
        t_last_obs = t_kf[0]
        log_every = max(1, K // 10)

        for k in range(K):
            tic = time.perf_counter()
            frame = self.frames[k]

            # 1. IMU factor and prediction (k > 0)
            if k == 0:
                pred_pose, pred_vel = pose0, vel0

            else:
                pim = gtsam.PreintegratedCombinedMeasurements(self.params, prev_bias)

                for a, w, dt in zip(*flight.imu.segment(t_kf[k - 1], t_kf[k])):
                    pim.integrateMeasurement(a, w, dt)

                pred = pim.predict(gtsam.NavState(prev_pose, prev_vel), prev_bias)
                pred_pose, pred_vel = pred.pose(), pred.velocity()
                graph.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
                values.insert(X(k), pred_pose)
                values.insert(V(k), pred_vel)
                values.insert(B(k), prev_bias)

            # 2. Data association and corner factors
            w_T_w_b_assoc = (pred_pose.matrix() if self.association_mode == "predicted"
                       else flight.gt.w_T_w_b_at(frame.t)[0])
            assoc = associate(frame, self.camera, flight.gates, w_T_w_b_assoc,
                              max_px=self._association_gate(frame.t - t_last_obs),
                              min_corners=int(cfg["association"]["min_corners"]))
            obs = self._filter_min_corners(observations(frame, assoc, flight.gates, self.camera))

            for p_w, uv in zip(obs.p_w, obs.uv):
                graph.add(gate_corner_factor(X(k), p_w, uv, self.camera, self.corner_noise))

            num_obs[k] = len(obs)

            if len(obs):
                t_last_obs = frame.t

            all_assoc.append(assoc)
            all_obs.append(obs)

            # 3. iSAM2 update
            graph = self._safe_update(isam, graph, values, k, len(obs))

            for i in range(graph.size()):
                full_graph.add(graph.at(i))

            graph = gtsam.NonlinearFactorGraph()
            values = gtsam.Values()

            est = isam.calculateEstimate()
            prev_pose = est.atPose3(X(k))
            prev_vel = est.atVector(V(k))
            prev_bias = est.atConstantBias(B(k))
            online_T[k] = prev_pose.matrix()
            online_v[k] = prev_vel

            if cov_p_w is not None:
                cov = isam.marginalCovariance(X(k))
                R = online_T[k][:3, :3]
                cov_p_w[k] = R @ cov[3:, 3:] @ R.T           # local translation -> world

            runtime[k] = time.perf_counter() - tic

            if verbose and (k % log_every == 0 or k == K - 1):
                err = np.linalg.norm(online_T[k][:3, 3] - flight.gt.at(frame.t)[0][0])
                print(f"  [{k + 1:5d}/{K}] t = {frame.t:7.2f} s  obs = {num_obs[k]:2d}  "
                      f"online err = {err:6.3f} m  ({1000 * runtime[k]:.1f} ms)")

        final = isam.calculateEstimate()
        smooth_T = np.stack([final.atPose3(X(k)).matrix() for k in range(K)])
        smooth_v = np.stack([final.atVector(V(k)) for k in range(K)])
        bias = np.stack([final.atConstantBias(B(k)).vector() for k in range(K)])
        valid = np.ones(K, dtype=bool)

        return GateVIOResult(
            online=Trajectory("gate_vio_online", t_kf, online_T, valid.copy(), online_v, cov_p_w),
            smoothed=Trajectory("gate_vio_smoothed", t_kf, smooth_T, valid.copy(), smooth_v),
            bias=bias, num_obs=num_obs, associations=all_assoc, observations=all_obs,
            runtime_s=runtime, graph=full_graph, values=final)

    # -- helpers ------------------------------------------------------------

    def _association_gate(self, gap_s: float) -> float:
        """
        Gate associated with the measurement, expanding while gate measurements are absent.

        The size of the gate is given by 'max_px + max_px_growth_per_s * gap_s' up to a maximum of 'max_px_cap'.
        """
        a = self.cfg["association"]
        gate = float(a["max_px"]) + float(a.get("max_px_growth_per_s", 0.0)) * max(gap_s, 0.0)

        return min(gate, float(a.get("max_px_cap", 1e9)))

    def _filter_min_corners(self, obs: Observations) -> Observations:
        """Removes observations of gates which have less than vision.min_corners_per_gate corner detections."""
        n_min = int(self.cfg["vision"].get("min_corners_per_gate", 1))

        if n_min <= 1 or len(obs) == 0:
            return obs

        gates, counts = np.unique(obs.gate, return_counts=True)
        keep = np.isin(obs.gate, gates[counts >= n_min])

        return Observations(obs.p_w[keep], obs.uv[keep], obs.gate[keep], obs.corner[keep])

    @staticmethod
    def _safe_update(isam: gtsam.ISAM2, graph: gtsam.NonlinearFactorGraph, values: gtsam.Values,
                     k: int, n_obs: int) -> gtsam.NonlinearFactorGraph:
        """
        Perform an update of iSAM2. In the event of an error, update is re-attempted without keyframe corner factors.

        Keyframe corner factors correspond to the final n_obs elements of graph.

        The return value is a subset of factors from graph stored in iSAM2 for this keyframe.
        """

        try:
            isam.update(graph, values)

            return graph
        except RuntimeError as exc:
            if n_obs == 0:
                raise

            warnings.warn(f"keyframe {k}: iSAM2 update failed ({exc}); retrying without its "
                          f"{n_obs} corner factors")
            kept = gtsam.NonlinearFactorGraph()

            for i in range(graph.size() - n_obs):
                kept.add(graph.at(i))

            isam.update(kept, values)

            return kept


def default_keyframes(flight: Flight, cfg: dict) -> list[Frame]:
    """
    Keyframes chosen based on keyframe_hz, with some optional crop window.

    The first keyframe is adjusted if needed such that there are both IMU and ground truth measurements spanning that keyframe.

    Args:
        flight: flight object of interest.
        cfg: configuration dictionary.

    Returns:
        Frames corresponding to keyframes in ascending time.
    """
    frames = flight.keyframes(float(cfg["keyframe_hz"]))
    window = cfg.get("time_window")

    if window:
        t0, t1 = float(window[0]), float(window[1])
        frames = [f for f in frames if t0 <= f.t <= t1]

    t_lo = max(flight.imu.t[0], flight.gt.t[0])
    t_hi = min(flight.imu.t[-1], flight.gt.t[-1])

    return [f for f in frames if t_lo < f.t < t_hi]


def batch_optimize(result: GateVIOResult, cfg: dict) -> Trajectory:
    """
    Runs Levenberg-Marquardt optimization of the factor graph starting with the iSAM2 solution.

    Args:
        result: object returned by GateVIO.run.
        cfg: configuration settings of type dict (batch optimization uses key 'batch' with field 'max_iterations').

    Returns:
        Trajectory of type 'gate_vio_batch'.
    """
    lm = gtsam.LevenbergMarquardtParams()
    lm.setMaxIterations(int(cfg.get("batch", {}).get("max_iterations", 50)))
    sol = gtsam.LevenbergMarquardtOptimizer(result.graph, result.values, lm).optimize()
    K = len(result.smoothed.t)
    T = np.stack([sol.atPose3(X(k)).matrix() for k in range(K)])
    v = np.stack([sol.atVector(V(k)) for k in range(K)])

    return Trajectory("gate_vio_batch", result.smoothed.t.copy(), T, np.ones(K, dtype=bool), v)