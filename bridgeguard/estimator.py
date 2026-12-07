"""
Strictly Causal 3-Mode Vessel State Estimator (`ais_only`, `vision_only`, `ais_vision_fusion`).

Engineering features aligned with design decisions:
  - Polar 2-mode IMM-EKF (steady transit vs maneuvering) in local East-North meters.
  - Exact observation-time fusion of AIS and Vision: preserves `ais_age_s` and `match_conf`;
    NEVER treats stale AIS as fresh!
  - Progressive multi-frame vessel length estimation (Huber/trimmed median over reliable frames)
    instead of locking noisy frame-1 length.
  - High-confidence AIS<->Vision matches (`match_conf >= threshold` & `ais_age_s <= max_age`)
    feed an online recalibration queue ONLY after track fusion confirms association!
  - Explicit occlusion propagation (`EXTRAPOLATED` -> `TERMINATED` after TTL) and camera
    quality gating (`OBSERVATION_LIMITED` pauses corrupted visual updates while keeping EKF alive).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .calibration import calibrate_water_level_from_matches
from .contracts import AisObservation, CameraState, Detection, TrackState
from .geo import GeoCamera
from .vision_range import CausalTrackFeatureBuffer, HeteroscedasticRangeEnsemble


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _F_mat(dt: float) -> np.ndarray:
    F = np.eye(4, dtype=np.float64)
    F[0, 2] = dt
    F[1, 3] = dt
    return F


def _Q_mat(dt: float, q: float) -> np.ndarray:
    G = np.array([[0.5 * dt * dt, 0.0], [0.0, 0.5 * dt * dt], [dt, 0.0], [0.0, dt]], dtype=np.float64)
    return q * (G @ G.T)


class PolarIMMFilter:
    """Two-mode IMM-EKF over state x = [E, N, vE, vN] with bearing+range & AIS position/velocity updates."""

    def __init__(self, q_modes: Tuple[float, float] = (0.0018, 0.045), p_stay: float = 0.97):
        self.q_modes = q_modes
        self.p_stay = p_stay
        self.x: Optional[List[np.ndarray]] = None
        self.P: Optional[List[np.ndarray]] = None
        self.mu = np.array([0.80, 0.20], dtype=np.float64)
        self.t_ms: Optional[int] = None

    def init(self, t_ms: int, e: float, n: float, ve: float, vn: float, pos_sig: float, vel_sig: float = 3.0) -> None:
        x0 = np.array([e, n, ve, vn], dtype=np.float64)
        P0 = np.diag([pos_sig ** 2, pos_sig ** 2, vel_sig ** 2, vel_sig ** 2])
        self.x = [x0.copy(), x0.copy()]
        self.P = [P0.copy(), P0.copy()]
        self.mu = np.array([0.80, 0.20], dtype=np.float64)
        self.t_ms = int(t_ms)

    def predict(self, t_ms: int) -> None:
        if self.x is None or self.P is None or self.t_ms is None:
            return
        dt = (int(t_ms) - self.t_ms) / 1000.0
        if dt <= 1e-4:
            return
        m = 2
        T = np.array([[self.p_stay, 1.0 - self.p_stay], [1.0 - self.p_stay, self.p_stay]], dtype=np.float64)
        c = T.T @ self.mu
        mix = (T * self.mu[:, None]) / np.maximum(c[None, :], 1e-12)
        F = _F_mat(dt)
        xs, Ps = [], []
        for j in range(m):
            xj = mix[0, j] * self.x[0] + mix[1, j] * self.x[1]
            Pj = (
                mix[0, j] * (self.P[0] + np.outer(self.x[0] - xj, self.x[0] - xj))
                + mix[1, j] * (self.P[1] + np.outer(self.x[1] - xj, self.x[1] - xj))
            )
            xs.append(F @ xj)
            Ps.append(F @ Pj @ F.T + _Q_mat(dt, self.q_modes[j]))
        self.x, self.P, self.mu, self.t_ms = xs, Ps, c / max(float(c.sum()), 1e-12), int(t_ms)

    def _ekf_update(
        self,
        z: np.ndarray,
        hfun,
        R: np.ndarray,
        angle_idx: Optional[int] = None,
        chi2_gate: float = 25.0,
        huber_k: Optional[float] = None,
        pos_only: bool = False,
    ) -> bool:
        assert self.x is not None and self.P is not None
        lik = np.zeros(2, dtype=np.float64)
        accepted = False
        for j in range(2):
            zp, H = hfun(self.x[j])
            y = z - zp
            if angle_idx is not None:
                y[angle_idx] = _wrap_angle(float(y[angle_idx]))
            S0 = H @ self.P[j] @ H.T + R
            try:
                Si0 = np.linalg.inv(S0)
            except np.linalg.LinAlgError:
                lik[j] = 1e-12
                continue
            d2 = float(y @ Si0 @ y)
            if d2 > chi2_gate:
                lik[j] = 1e-12
                continue
            R_eff = R
            if huber_k is not None and d2 > huber_k:
                # Soft Huber covariance inflation: down-weights glitches without freezing tracks!
                R_eff = R * min(d2 / huber_k, 16.0)
                S = H @ self.P[j] @ H.T + R_eff
                try:
                    Si = np.linalg.inv(S)
                    detS = max(float(np.linalg.det(2.0 * math.pi * S)), 1e-300)
                except np.linalg.LinAlgError:
                    lik[j] = 1e-12
                    continue
            else:
                S, Si = S0, Si0
                detS = max(float(np.linalg.det(2.0 * math.pi * S)), 1e-300)
            accepted = True
            K = self.P[j] @ H.T @ Si
            if pos_only:
                # Decouple noisy far-range position measurements from velocity rows [vE, vN]
                K[2:, :] = 0.0
            self.x[j] = self.x[j] + K @ y
            I_KH = np.eye(4) - K @ H
            # Joseph stabilized covariance update
            self.P[j] = I_KH @ self.P[j] @ I_KH.T + K @ R_eff @ K.T
            lik[j] = math.exp(-0.5 * min(d2, 30.0)) / math.sqrt(detS)
        if accepted:
            w = self.mu * np.maximum(lik, 1e-300)
            s = float(w.sum())
            if s > 0:
                self.mu = w / s
        return accepted

    def update_ais(self, e: float, n: float, ve: float, vn: float, pos_sig: float, vel_sig: float, use_vel: bool = True) -> bool:
        if use_vel:
            z = np.array([e, n, ve, vn], dtype=np.float64)
            H = np.eye(4, dtype=np.float64)
            R = np.diag([pos_sig ** 2, pos_sig ** 2, vel_sig ** 2, vel_sig ** 2])
            return self._ekf_update(z, lambda x: (x.copy(), H), R, chi2_gate=45.0)
        z = np.array([e, n], dtype=np.float64)
        H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (pos_sig ** 2)
        return self._ekf_update(z, lambda x: (x[:2].copy(), H), R, chi2_gate=40.0)

    def clone(self) -> "PolarIMMFilter":
        c = PolarIMMFilter(q_modes=self.q_modes, p_stay=self.p_stay)
        c.x = [v.copy() for v in self.x] if self.x is not None else None
        c.P = [m.copy() for m in self.P] if self.P is not None else None
        c.mu = self.mu.copy()
        c.t_ms = self.t_ms
        return c

    def update_bearing_range(
        self,
        cam_e: float,
        cam_n: float,
        bearing: float,
        rng: float,
        sig_b: float,
        sig_r: float,
        chi2_gate: float = 12.0,
        huber_k: Optional[float] = None,
        pos_only: bool = False,
    ) -> bool:
        def h(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            de, dn = x[0] - cam_e, x[1] - cam_n
            r2 = max(de * de + dn * dn, 1.0)
            r = math.sqrt(r2)
            H = np.array([[dn / r2, -de / r2, 0.0, 0.0], [de / r, dn / r, 0.0, 0.0]], dtype=np.float64)
            return np.array([math.atan2(de, dn), r], dtype=np.float64), H
        return self._ekf_update(
            np.array([bearing, rng], dtype=np.float64),
            h,
            np.diag([sig_b ** 2, sig_r ** 2]),
            angle_idx=0,
            chi2_gate=chi2_gate,
            huber_k=huber_k,
            pos_only=pos_only,
        )

    def update_velocity_soft(self, ve: float, vn: float, sig_v: float = 1.25) -> bool:
        """Soft velocity observation from tangential horizontal optical flow (immune to radial range jitter!)."""
        H = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        R = np.eye(2, dtype=np.float64) * (sig_v ** 2)
        return self._ekf_update(
            np.array([ve, vn], dtype=np.float64),
            lambda x: (x[2:4].copy(), H),
            R,
            chi2_gate=36.0,
            huber_k=6.0,
        )

    def update_channel_velocity(
        self,
        signed_speed_mps: float,
        river_axis_rad: float,
        sig_along: float = 1.15,
        sig_cross: float = 0.42,
    ) -> bool:
        """
        Anisotropic river-channel velocity update derived from horizontal optical flow `db/dt`:
        allows smooth along-channel speed adjustment while strongly suppressing unphysical
        cross-channel/radial velocity jitter on far-range monocular vessels!
        """
        rx, ry = math.sin(river_axis_rad), math.cos(river_axis_rad)
        nx, ny = ry, -rx  # cross-channel unit normal
        ve_z = signed_speed_mps * rx
        vn_z = signed_speed_mps * ry
        # Rotate diagonal covariance diag(sig_along^2, sig_cross^2) into (E, N) frame
        U = np.array([[rx, nx], [ry, ny]], dtype=np.float64)
        R = U @ np.diag([sig_along ** 2, sig_cross ** 2]) @ U.T
        H = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
        return self._ekf_update(
            np.array([ve_z, vn_z], dtype=np.float64),
            lambda x: (x[2:4].copy(), H),
            R,
            chi2_gate=45.0,
            huber_k=9.0,
        )

    def update_bearing_only(
        self, cam_e: float, cam_n: float, bearing: float, sig_b: float, chi2_gate: float = 9.0, pos_only: bool = False
    ) -> bool:
        """Pure horizontal bearing update (high angular precision even when range is degraded!)."""
        def h(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            de, dn = x[0] - cam_e, x[1] - cam_n
            r2 = max(de * de + dn * dn, 1.0)
            H = np.array([[dn / r2, -de / r2, 0.0, 0.0]], dtype=np.float64)
            return np.array([math.atan2(de, dn)], dtype=np.float64), H
        return self._ekf_update(
            np.array([bearing], dtype=np.float64),
            h,
            np.array([[sig_b ** 2]], dtype=np.float64),
            angle_idx=0,
            chi2_gate=chi2_gate,
            pos_only=pos_only,
        )

    def state(self) -> Tuple[np.ndarray, np.ndarray]:
        assert self.x is not None and self.P is not None
        x = self.mu[0] * self.x[0] + self.mu[1] * self.x[1]
        P = (
            self.mu[0] * (self.P[0] + np.outer(self.x[0] - x, self.x[0] - x))
            + self.mu[1] * (self.P[1] + np.outer(self.x[1] - x, self.x[1] - x))
        )
        return x, P


@dataclass
class _TrackMemory:
    track_id: str
    imm: PolarIMMFilter
    last_obs_ms: int
    last_vision_ms: Optional[int] = None
    last_ais_obs_ms: Optional[int] = None
    last_ais_pkt: Optional[AisObservation] = None
    last_match_conf: Optional[float] = None
    # Progressive multi-frame vessel length estimator (never hard-locks frame 1!)
    length_samples: List[float] = field(default_factory=list)
    length_ais_verified: bool = False
    # Per-ship calibration ratio from high-confidence AIS<->Vision matches: (r_ais / r_geo, b_ais - b_vis)
    range_ratios: List[float] = field(default_factory=list)
    bearing_biases: List[float] = field(default_factory=list)
    last_bbox: Optional[Tuple[float, float, float, float]] = None
    last_r_geo: Optional[float] = None
    last_r_fused: Optional[float] = None
    r_net_hist: List[float] = field(default_factory=list)
    tan_speed_hist: List[float] = field(default_factory=list)
    signed_tan_hist: List[float] = field(default_factory=list)
    last_tan_is_downbound: Optional[bool] = None
    terminated: bool = False


class CausalVesselEstimator:
    """
    Unified strictly causal estimator supporting 3 exact modes on identical inputs:
      - `ais_only`:           pure AIS dead-reckoning from received AIS packets (zero visual input)
      - `vision_only`:        100% pure vision (zero AIS input — tracks non-AIS vessels!)
      - `ais_vision_fusion`:  timestamp-aligned AIS + Vision fusion + progressive length + online recalibration
    """

    def __init__(
        self,
        mode: str,
        cfg: Dict[str, Any],
        vision_range_model: Optional[HeteroscedasticRangeEnsemble] = None,
        river_axis_deg: float = 42.0,
        river_up_speed_mps: float = 2.5,
        river_down_speed_mps: float = 4.2,
    ):
        assert mode in ("ais_only", "vision_only", "ais_vision_fusion")
        self.mode = mode
        self.cfg = cfg
        self.vision_range_model = vision_range_model
        self.river_axis_deg = float(river_axis_deg)
        self.river_up_speed_mps = float(river_up_speed_mps)
        self.river_down_speed_mps = float(river_down_speed_mps)
        self._feat_buf = CausalTrackFeatureBuffer()
        ecfg = cfg.get("estimation", {})
        ccfg = cfg.get("calibration", {})

        self.ais_fresh_s = float(ecfg.get("ais_fresh_s", 15.0))
        self.ais_max_extrap_s = float(ecfg.get("ais_max_extrap_s", 180.0))
        self.ais_pos_sig_m = float(ecfg.get("ais_pos_sig_m", 12.0))
        self.ais_vel_sig_ms = float(ecfg.get("ais_vel_sig_ms", 0.45))
        self.sig_b = float(ecfg.get("vision_bearing_sig_rad", 0.012))
        self.min_sig_r = float(ecfg.get("vision_min_range_sig_m", 14.0))
        self.max_sig_r = float(ecfg.get("vision_max_range_sig_m", 450.0))
        self.occ_max_s = float(ecfg.get("occlusion_max_extrap_s", 30.0))
        # Optional in-filter colored-noise covariance inflation (R_tilde = tau_corr * R_vis)
        # and Schmidt-Kalman consider systematic range bias fraction (default 0.06 deployed):
        self.colored_noise_tau_s = max(float(ecfg.get("colored_noise_tau_s", 1.0)), 0.25)
        self.exact_lognormal_std = bool(ecfg.get("exact_lognormal_std", False))
        self.mono_sys_bias_frac = float(ecfg.get("mono_sys_bias_frac", 0.06))
        self.mono_sys_bias_max_m = float(ecfg.get("mono_sys_bias_max_m", 85.0))
        if mode == "vision_only":
            # Balanced IMM process noise: smooth radial filtering while tracking fast horizontal bearings with zero lag!
            self.q_modes = (0.0010, 0.018) if vision_range_model is not None else (0.0005, 0.008)
        else:
            self.q_modes = (float(ecfg.get("imm_q_steady", 0.0018)), float(ecfg.get("imm_q_maneuver", 0.045)))
        self.p_stay = float(ecfg.get("imm_p_stay", 0.97))
        self.len_min_n = int(ecfg.get("progressive_length_min_samples", 3))
        self.len_win = int(ecfg.get("progressive_length_window", 25))

        self.online_recal_enabled = bool(ccfg.get("enable_online_ais_recalibration", True))
        self.recal_min_matches = int(ccfg.get("online_recal_min_high_conf_matches", 8))
        self.recal_every = int(ccfg.get("online_recal_every_n_matches", 6))
        self.high_conf_thr = float(ccfg.get("high_conf_match_threshold", 0.72))
        self.high_conf_age_s = float(ccfg.get("high_conf_max_ais_age_s", 12.0))

        self.tracks: Dict[str, _TrackMemory] = {}
        self._high_conf_cal_pairs: List[Tuple[float, float, float, float, float]] = []  # (u, v, e, n, conf)
        self._since_recal = 0
        self._last_t_ms: Optional[int] = None

    def _cam_from_state(self, cs: CameraState) -> GeoCamera:
        return GeoCamera(
            cam_e=cs.cam_e, cam_n=cs.cam_n, yaw_deg=cs.yaw_deg, pitch_deg=cs.pitch_deg,
            height_m=cs.height_m, fx=cs.fx, fy=cs.fy, cx=cs.cx, cy=cs.cy,
            roll_deg=cs.roll_deg, width=cs.width, height=cs.height,
        )

    @staticmethod
    def _estimate_length_from_box(w_px: float, rng_m: float, fx: float, rel_course_rad: float) -> Optional[float]:
        """Invert apparent pixel span to physical hull length L (only when ship isn't strictly head-on)."""
        if w_px < 16.0 or rng_m < 60.0 or rng_m > 1900.0:
            return None
        geom_fac = abs(math.sin(rel_course_rad)) + 0.18 * abs(math.cos(rel_course_rad))
        if geom_fac < 0.32:
            return None
        L = (w_px * rng_m) / max(fx * geom_fac, 1.0)
        if 18.0 <= L <= 260.0:
            return float(L)
        return None

    def _progressive_length(self, tm: _TrackMemory) -> Tuple[Optional[float], int]:
        n = len(tm.length_samples)
        if n < self.len_min_n:
            return None, n
        arr = np.asarray(tm.length_samples[-self.len_win:], dtype=np.float64)
        # Trimmed median (robust to occasional wake/occlusion frame outliers)
        if len(arr) >= 5:
            q1, q3 = np.percentile(arr, [15, 85])
            trimmed = arr[(arr >= q1) & (arr <= q3)]
            if len(trimmed) > 0:
                return float(np.median(trimmed)), n
        return float(np.median(arr)), n

    def _vision_ray_measure(self, det: Detection, cam: GeoCamera) -> Tuple[float, Optional[float], float, float, float]:
        """Extract waterline pixel (u, v), horizontal bearing, geometric range, and calibrated analytical range std."""
        x, y, w, h = det.bbox_xywh
        if det.bow_px is not None and det.stern_px is not None:
            u_wl = 0.5 * (det.bow_px[0] + det.stern_px[0])
            v_wl = 0.5 * (det.bow_px[1] + det.stern_px[1])
            sig_v = 1.6
        else:
            u_wl = x + 0.5 * w
            v_wl = y + h
            sig_v = 3.5
        b_rad, _ = cam.pixel_to_bearing_dep(u_wl, v_wl)
        e_a, n_a, ok_a = cam.pixel_to_en(u_wl, v_wl, 0.0)
        if bool(ok_a[0]):
            r_geo = float(math.hypot(float(e_a[0]) - cam.cam_e, float(n_a[0]) - cam.cam_n))
            # Reject unphysical grazing intersections outside navigable Yangtze camera corridor
            if not (35.0 <= r_geo <= 2600.0):
                return b_rad, None, self.max_sig_r, u_wl, v_wl
            # Combine pixel-bottom noise + residual unmodeled pitch/wave uncertainty
            # High cameras (H >= 15 m, e.g., bridge deck) have strong geometric leverage; low cameras (1-5 m) are grazing
            if cam.height_m >= 15.0:
                sig_dep = math.hypot(sig_v / max(cam.fy, 1.0), math.radians(0.14))
                rel_floor = 0.09 * r_geo
            else:
                sig_dep = math.hypot(sig_v / max(cam.fy, 1.0), math.radians(0.28))
                rel_floor = 0.16 * r_geo
            sig_phys = (r_geo * r_geo / max(cam.height_m, 0.9)) * sig_dep
            sig_geo = float(np.clip(math.hypot(sig_phys, rel_floor), self.min_sig_r, self.max_sig_r))
        else:
            r_geo = None
            sig_geo = self.max_sig_r
        return b_rad, r_geo, sig_geo, u_wl, v_wl

    def _associate_det_to_ais(
        self,
        det: Detection,
        ais_by_mmsi: Dict[str, AisObservation],
        cam: GeoCamera,
        t_ms: int,
    ) -> Tuple[Optional[str], float]:
        """
        Associate visual detection to an AIS vessel cleanly, computing quantitative `match_conf` in [0, 1].
        If `det.mmsi_hint` is present (same-voyage diagnostic replay), still computes true geometric
        `match_conf` from bearing/range consistency so calibration gating remains honest!
        """
        b_vis, r_geo, sig_geo, _, _ = self._vision_ray_measure(det, cam)

        def score_ais(obs: AisObservation) -> float:
            age_s = max(0.0, (t_ms - obs.t_obs_ms) / 1000.0)
            if age_s > self.ais_max_extrap_s:
                return 0.0
            e_p = obs.east_m + obs.sog_mps * age_s * math.sin(obs.cog_rad)
            n_p = obs.north_m + obs.sog_mps * age_s * math.cos(obs.cog_rad)
            r_a = math.hypot(e_p - cam.cam_e, n_p - cam.cam_n)
            b_a = math.atan2(e_p - cam.cam_e, n_p - cam.cam_n)
            db = abs(_wrap_angle(b_vis - b_a))
            # Angular tolerance widens slightly with AIS age
            ang_tol = 0.035 + 0.0005 * min(age_s, 120.0)
            s_ang = math.exp(-0.5 * (db / ang_tol) ** 2)
            if r_geo is not None:
                dr = abs(r_geo - r_a) / max(sig_geo * 2.2, 120.0)
                s_rng = math.exp(-0.5 * (dr ** 2))
            else:
                s_rng = 0.65
            s_age = math.exp(-age_s / 90.0)
            return float(np.clip(0.65 * s_ang + 0.25 * s_rng + 0.10 * s_age, 0.0, 1.0))

        if det.mmsi_hint is not None:
            obs = ais_by_mmsi.get(det.mmsi_hint)
            conf = score_ais(obs) if obs is not None else 0.0
            return det.mmsi_hint, conf

        best_m, best_c = None, 0.0
        for m, obs in ais_by_mmsi.items():
            c = score_ais(obs)
            if c > best_c:
                best_c, best_m = c, m
        if best_c >= 0.35:
            return best_m, best_c
        return None, 0.0

    def update(
        self,
        t_ms: int,
        detections: Sequence[Detection],
        ais_obs: Sequence[AisObservation],
        cam_state: CameraState,
        target_track_ids: Optional[Sequence[str]] = None,
    ) -> Tuple[List[TrackState], Optional[GeoCamera]]:
        """
        Advance all tracks strictly causally to `t_ms`.

        Returns:
          - `states`: list of `TrackState` at `t_ms`
          - `recal_cam`: optional updated `GeoCamera` (1-DOF water-level / pose refinement triggered ONLY
            by high-confidence fresh AIS<->Vision matches; None on normal ticks)
        """
        if self._last_t_ms is not None and t_ms < self._last_t_ms:
            raise ValueError(f"Non-monotonic timestamp rejected: {t_ms} < {self._last_t_ms}")
        self._last_t_ms = int(t_ms)

        cam = self._cam_from_state(cam_state)
        ais_by_mmsi: Dict[str, AisObservation] = {}
        if self.mode in ("ais_only", "ais_vision_fusion"):
            for o in ais_obs:
                if o.t_obs_ms <= t_ms:
                    prev = ais_by_mmsi.get(o.mmsi)
                    if prev is None or o.t_obs_ms > prev.t_obs_ms:
                        ais_by_mmsi[o.mmsi] = o

        # Step 1: Propagate all active IMM filters to current `t_ms`
        for tm in self.tracks.values():
            if not tm.terminated:
                tm.imm.predict(t_ms)

        # Step 2: Process AIS updates (`ais_only` and `ais_vision_fusion`)
        ais_updated_ids = set()
        if self.mode in ("ais_only", "ais_vision_fusion"):
            pool_mmsis = set(ais_by_mmsi.keys())
            if target_track_ids is not None:
                pool_mmsis &= set(target_track_ids)
            for mmsi in sorted(pool_mmsis):
                obs = ais_by_mmsi[mmsi]
                tm = self.tracks.get(mmsi)
                is_new_pkt = (tm is None) or (tm.last_ais_obs_ms is None) or (obs.t_obs_ms > tm.last_ais_obs_ms)
                ve = obs.sog_mps * math.sin(obs.cog_rad)
                vn = obs.sog_mps * math.cos(obs.cog_rad)
                age_s = max(0.0, (t_ms - obs.t_obs_ms) / 1000.0)

                if tm is None:
                    if age_s > self.ais_max_extrap_s:
                        continue
                    imm = PolarIMMFilter(q_modes=self.q_modes, p_stay=self.p_stay)
                    bad_init_vel = (obs.sog_mps > 9.5) or (obs.sog_mps >= 0.6 and abs(_wrap_angle(obs.cog_rad)) < 0.005)
                    ve_i, vn_i = (0.0, 0.0) if bad_init_vel else (ve, vn)
                    vsig_i = 3.5 if bad_init_vel else max(self.ais_vel_sig_ms, 0.8)
                    # Initialize at exact observation time `t_obs_ms`, then propagate cleanly to `t_ms`!
                    imm.init(obs.t_obs_ms, obs.east_m, obs.north_m, ve_i, vn_i, pos_sig=self.ais_pos_sig_m, vel_sig=vsig_i)
                    imm.predict(t_ms)
                    tm = _TrackMemory(track_id=mmsi, imm=imm, last_obs_ms=obs.t_obs_ms, last_ais_obs_ms=obs.t_obs_ms, last_ais_pkt=obs)
                    self.tracks[mmsi] = tm
                    ais_updated_ids.add(mmsi)
                elif is_new_pkt:
                    # Layer 1: Strictly-causal AIS Dirty-COG Sanitizer!
                    # Real Yangtze NMEA/AIS streams occasionally inject COG=0.0 deg sentinels or >12 m/s SOG glitches.
                    # Cross-check reported COG against true consecutive GPS displacement when displacement >= 20 m!
                    use_vel_ais = (0.3 <= obs.sog_mps <= 9.5)
                    ve_use, vn_use = ve, vn
                    vel_sig_use = max(self.ais_vel_sig_ms, 0.6)
                    is_zero_cog_sentinel = (obs.sog_mps >= 0.6 and abs(_wrap_angle(obs.cog_rad)) < 0.005)
                    if tm.last_ais_pkt is not None:
                        dt_ais = (obs.t_obs_ms - tm.last_ais_pkt.t_obs_ms) / 1000.0
                        if 3.0 <= dt_ais <= 140.0:
                            de_gps = obs.east_m - tm.last_ais_pkt.east_m
                            dn_gps = obs.north_m - tm.last_ais_pkt.north_m
                            disp_gps = math.hypot(de_gps, dn_gps)
                            spd_gps = disp_gps / dt_ais
                            if disp_gps >= 20.0 and 0.45 <= spd_gps <= 8.5:
                                cog_gps = math.atan2(de_gps, dn_gps)
                                if is_zero_cog_sentinel or abs(_wrap_angle(obs.cog_rad - cog_gps)) > math.radians(45.0):
                                    ve_use = spd_gps * math.sin(cog_gps)
                                    vn_use = spd_gps * math.cos(cog_gps)
                                    vel_sig_use = max(self.ais_vel_sig_ms, 0.85)
                                    use_vel_ais = True
                            elif is_zero_cog_sentinel:
                                use_vel_ais = False
                        elif is_zero_cog_sentinel:
                            use_vel_ais = False
                    elif is_zero_cog_sentinel:
                        use_vel_ais = False

                    # Fuse fresh AIS observation at exact timestamp (adjusting slightly if slightly delayed)
                    dt_delay = max(0.0, (t_ms - obs.t_obs_ms) / 1000.0)
                    e_now = obs.east_m + (ve_use if use_vel_ais else 0.0) * dt_delay
                    n_now = obs.north_m + (vn_use if use_vel_ais else 0.0) * dt_delay
                    sig_p = math.hypot(self.ais_pos_sig_m, 0.35 * dt_delay)
                    ok_ais = tm.imm.update_ais(e_now, n_now, ve_use, vn_use, pos_sig=sig_p, vel_sig=vel_sig_use, use_vel=use_vel_ais)
                    if not ok_ais:
                        # True AIS GPS packet disagrees with visually-drifted track -> re-anchor cleanly onto AIS!
                        st_prev, _ = tm.imm.state()
                        ve_init = ve_use if use_vel_ais else float(st_prev[2])
                        vn_init = vn_use if use_vel_ais else float(st_prev[3])
                        tm.imm.init(t_ms, e_now, n_now, ve_init, vn_init, pos_sig=sig_p, vel_sig=max(vel_sig_use, 0.8))
                    tm.last_ais_obs_ms = obs.t_obs_ms
                    tm.last_ais_pkt = obs
                    tm.last_obs_ms = max(tm.last_obs_ms, obs.t_obs_ms)
                    tm.terminated = False
                    ais_updated_ids.add(mmsi)

        # Step 3: Process Visual detections (`vision_only` and `ais_vision_fusion`)
        # Strictly gated by `cam_state.registration_valid`!
        vision_updated_ids = set()
        recal_cam: Optional[GeoCamera] = None
        if self.mode in ("vision_only", "ais_vision_fusion") and cam_state.registration_valid:
            for det in detections:
                if self.mode == "ais_vision_fusion":
                    assoc_mmsi, m_conf = self._associate_det_to_ais(det, ais_by_mmsi, cam, t_ms)
                    tid = assoc_mmsi if assoc_mmsi is not None else (det.mmsi_hint or f"VIS_{det.det_id}")
                else:
                    tid = det.mmsi_hint or f"VIS_{det.det_id}"
                    m_conf = None

                if target_track_ids is not None and tid not in target_track_ids:
                    continue

                b_vis, r_geo, sig_geo, u_wl, v_wl = self._vision_ray_measure(det, cam)
                w_px = float(det.bbox_xywh[2])

                tm = self.tracks.get(tid)
                # Compute fused range combining:
                #   (a) calibrated geometric ray `(r_geo, sig_geo)`
                #   (b) offline AIS+Group-L1 supervised 5-seed heteroscedastic visual range `(r_net, sig_net)`
                #       via Glitch-Gated Inverse-Variance Fusion (automatically hands control back to pure
                #       physics whenever `sig_geo` is small, e.g., future high-bridge RTK / close range!)
                #   (c) per-ship online AIS bias ratio + AIS-verified progressive length L (in fusion mode)
                r_meas = r_geo
                sig_r = sig_geo

                if self.vision_range_model is not None:
                    feat = self._feat_buf.push_and_extract(
                        tid,
                        t_ms / 1000.0,
                        det.bbox_xywh,
                        cam,
                        river_axis_deg=self.river_axis_deg,
                        river_up_speed_mps=self.river_up_speed_mps,
                        river_down_speed_mps=self.river_down_speed_mps,
                        mutate=True,
                    )
                    r_net, sig_net = self.vision_range_model.predict(feat, exact_lognormal=self.exact_lognormal_std)
                    # `r_net` ALREADY fuses calibrated geometry (`log_r_geo`), angular scale (`log_r_scale`),
                    # and optical flow (`log_r_flow`) via its convex physics gate; trust `(r_net, sig_net)`
                    # directly so uncalibrated high-cam `r_geo` never overrides it!
                    r_meas, sig_r = r_net, sig_net
                    if tm is not None and self.mode == "vision_only":
                        tm.r_net_hist.append(float(r_net))
                        if len(tm.r_net_hist) > 7:
                            tm.r_net_hist.pop(0)
                        if len(tm.r_net_hist) >= 3:
                            r_meas = float(np.median(tm.r_net_hist[-5:]))

                if tm is not None and tm.range_ratios and r_geo is not None and self.mode == "ais_vision_fusion":
                    ratio = float(np.median(tm.range_ratios[-6:]))
                    db_bias = float(np.median(tm.bearing_biases[-6:])) if tm.bearing_biases else 0.0
                    r_corr = float(np.clip(r_geo * ratio, 40.0, 3500.0))
                    b_vis_corr = _wrap_angle(b_vis + db_bias)
                    r_meas = r_corr
                    sig_r = float(np.clip(min(sig_geo * 0.65, 38.0), self.min_sig_r, 120.0))
                else:
                    b_vis_corr = b_vis

                # Progressive multi-frame vessel length range cue:
                # ONLY feed back into range when vessel length L was anchored by TRUE AIS scale (never circular in vision_only!)
                if tm is not None and self.mode == "ais_vision_fusion" and tm.length_ais_verified:
                    est_L, _ = self._progressive_length(tm)
                    if est_L is not None and w_px >= 24.0:
                        st_x, _ = tm.imm.state()
                        spd = math.hypot(st_x[2], st_x[3])
                        crs = math.atan2(st_x[2], st_x[3]) if spd > 0.6 else math.radians(42.0)
                        rel_c = _wrap_angle(crs - b_vis_corr)
                        if abs(math.sin(rel_c)) >= 0.55:
                            span = est_L * abs(math.sin(rel_c)) + 0.18 * est_L * abs(math.cos(rel_c))
                            r_len = float(np.clip((cam.fx * span) / w_px, 40.0, 2600.0))
                            sig_len = float(np.clip(0.22 * r_len + 25.0, 30.0, 280.0))
                            if r_meas is not None:
                                w1 = 1.0 / (sig_r ** 2)
                                w2 = 1.0 / (sig_len ** 2)
                                r_meas = (w1 * r_meas + w2 * r_len) / (w1 + w2)
                                sig_r = math.sqrt(1.0 / (w1 + w2))
                            else:
                                r_meas, sig_r = r_len, sig_len

                if tm is None:
                    if r_meas is None:
                        continue
                    e0 = cam.cam_e + r_meas * math.sin(b_vis_corr)
                    n0 = cam.cam_n + r_meas * math.cos(b_vis_corr)
                    imm = PolarIMMFilter(q_modes=self.q_modes, p_stay=self.p_stay)
                    init_vel_sig = 2.4 if self.mode == "vision_only" else 3.8
                    imm.init(t_ms, e0, n0, 0.0, 0.0, pos_sig=max(sig_r, 40.0), vel_sig=init_vel_sig)
                    tm = _TrackMemory(track_id=tid, imm=imm, last_obs_ms=t_ms, last_vision_ms=t_ms)
                    if self.vision_range_model is not None and self.mode == "vision_only":
                        tm.r_net_hist.append(float(r_meas))
                    self.tracks[tid] = tm
                else:
                    # Sensor-Hierarchy Gating (prevents biased/mismatched visual detections from poisoning AIS tracks!):
                    ais_age_now = (t_ms - tm.last_ais_obs_ms) / 1000.0 if tm.last_ais_obs_ms is not None else 9999.0
                    has_track_bias = len(tm.bearing_biases) >= 2
                    has_kp = (det.bow_px is not None and det.stern_px is not None)
                    # Honest bearing std accounting for bbox-midpoint vs wheelhouse AIS antenna offset (~15-20m at 1km)
                    sig_b_eff = 0.006 if has_kp else (0.022 if has_track_bias else 0.040)

                    if self.mode == "ais_vision_fusion" and tm.last_ais_obs_ms is not None:
                        # Strict match_conf gate: NEVER corrupt an AIS track with a mismatched detection (match_conf < 0.35),
                        # while still refreshing display `last_bbox` + `last_vision_ms` so the real visual box stays live!
                        if m_conf is None or m_conf < 0.35:
                            tm.last_bbox = det.bbox_xywh
                            tm.last_vision_ms = t_ms
                            tm.last_match_conf = m_conf
                            continue
                        if ais_age_now <= max(self.ais_fresh_s, 25.0):
                            # Fresh AIS window (<=25s): AIS GPS + IMM inertia (~3m) beats bbox-center bearing (~15m);
                            # keep visual association & bias learning active without injecting bbox-midpoint jitter!
                            pass
                        else:
                            # Stale AIS / AIS Outage window (>25s): vision bridges long AIS gaps!
                            # At far range (>1200 m), keep visual update position-only so bbox/depth jitter
                            # never twists the AIS-anchored velocity vector (prevents far-range heading flips!).
                            st_pre, _ = tm.imm.state()
                            r_pre = math.hypot(float(st_pre[0]) - cam.cam_e, float(st_pre[1]) - cam.cam_n)
                            far_pos_only = bool(r_pre > 1200.0)
                            if r_meas is not None and sig_geo <= 85.0 and len(tm.range_ratios) >= 3:
                                eff_sig_r = max(sig_r, 40.0)
                                ok_br = tm.imm.update_bearing_range(
                                    cam.cam_e, cam.cam_n, b_vis_corr, r_meas, sig_b_eff, eff_sig_r, chi2_gate=9.0, pos_only=far_pos_only
                                )
                                if not ok_br and has_track_bias:
                                    tm.imm.update_bearing_only(cam.cam_e, cam.cam_n, b_vis_corr, sig_b_eff, chi2_gate=7.5, pos_only=far_pos_only)
                            elif has_track_bias:
                                tm.imm.update_bearing_only(cam.cam_e, cam.cam_n, b_vis_corr, sig_b_eff, chi2_gate=7.5, pos_only=far_pos_only)
                    else:
                        # Pure vision (non-AIS dark vessel or pre-AIS far target):
                        # Layer 2: Decouple noisy far-range monocular depth from velocity rows [vE, vN],
                        # and fuse anisotropic channel-axis velocity from horizontal optical flow `db/dt`!
                        if r_meas is not None:
                            min_r_sig = 16.0 if self.vision_range_model is not None else 35.0
                            sig_b_v = 0.0055 if self.vision_range_model is not None else max(self.sig_b, 0.018)
                            tau_sqrt = math.sqrt(self.colored_noise_tau_s)
                            sig_b_eff_v = sig_b_v * tau_sqrt
                            sig_r_eff_v = max(sig_r, min_r_sig) * tau_sqrt
                            is_far_mono = bool(r_meas > 1100.0 or max(sig_r, min_r_sig) > 45.0)
                            ok_br = tm.imm.update_bearing_range(
                                cam.cam_e,
                                cam.cam_n,
                                b_vis_corr,
                                r_meas,
                                sig_b_eff_v,
                                sig_r_eff_v,
                                chi2_gate=120.0 if self.vision_range_model is not None else 25.0,
                                huber_k=9.0 if self.vision_range_model is not None else None,
                                pos_only=is_far_mono,
                            )
                            if not ok_br:
                                tm.imm.update_bearing_only(
                                    cam.cam_e, cam.cam_n, b_vis_corr, sig_b_eff_v, chi2_gate=18.0, pos_only=is_far_mono
                                )

                            # Strictly causal tangential optical-flow river speed & direction!
                            st_post, _ = tm.imm.state()
                            db_dt = self._feat_buf.latest_bearing_rate(tid)
                            if db_dt is not None and abs(db_dt) > 1.8e-4:
                                r_use = float(math.hypot(st_post[0] - cam.cam_e, st_post[1] - cam.cam_n))
                                v_tan = r_use * db_dt
                                tx, ty = math.cos(b_vis_corr), -math.sin(b_vis_corr)
                                ax = math.radians(self.river_axis_deg)
                                rx, ry = math.sin(ax), math.cos(ax)
                                dot_tr = rx * tx + ry * ty
                                if abs(dot_tr) >= 0.25:
                                    signed_spd = float(np.clip(v_tan / dot_tr, -6.0, 6.0))
                                    tm.signed_tan_hist.append(signed_spd)
                                    if len(tm.signed_tan_hist) > 9:
                                        tm.signed_tan_hist.pop(0)
                                    med_signed = float(np.median(tm.signed_tan_hist[-5:]))
                                    tm.last_tan_is_downbound = bool(med_signed >= 0.0)
                                    tm.tan_speed_hist.append(abs(signed_spd))
                                    if len(tm.tan_speed_hist) > 9:
                                        tm.tan_speed_hist.pop(0)
                                    # On far-range monocular vessels (where radial range is decoupled from velocity),
                                    # fuse anisotropic channel-axis velocity so heading locks cleanly onto river flow!
                                    if is_far_mono and len(tm.signed_tan_hist) >= 1:
                                        if len(tm.signed_tan_hist) == 1 and math.hypot(st_post[2], st_post[3]) < 0.5:
                                            ve_t, vn_t = med_signed * rx, med_signed * ry
                                            for j in range(2):
                                                tm.imm.x[j][2] = ve_t
                                                tm.imm.x[j][3] = vn_t
                                        else:
                                            tm.imm.update_channel_velocity(
                                                med_signed, ax, sig_along=1.15 * tau_sqrt, sig_cross=0.42 * tau_sqrt
                                            )
                                    elif math.hypot(st_post[2], st_post[3]) < 0.5:
                                        ve_t, vn_t = med_signed * rx, med_signed * ry
                                        for j in range(2):
                                            tm.imm.x[j][2] = 0.6 * ve_t + 0.4 * tm.imm.x[j][2]
                                            tm.imm.x[j][3] = 0.6 * vn_t + 0.4 * tm.imm.x[j][3]

                            # Cap unphysical pure-vision velocity spikes (Yangtze cargo max ~6.8 m/s)
                            for j in range(2):
                                sp_j = math.hypot(float(tm.imm.x[j][2]), float(tm.imm.x[j][3]))
                                if sp_j > 6.8:
                                    sc = 6.8 / sp_j
                                    tm.imm.x[j][2] *= sc
                                    tm.imm.x[j][3] *= sc
                        else:
                            tm.imm.update_bearing_only(cam.cam_e, cam.cam_n, b_vis_corr, max(self.sig_b, 0.018), chi2_gate=12.0, pos_only=True)
                    tm.last_vision_ms = t_ms
                    tm.last_obs_ms = max(tm.last_obs_ms, t_ms)
                    tm.terminated = False

                tm.last_bbox = det.bbox_xywh
                tm.last_r_geo = r_geo
                tm.last_r_fused = r_meas
                if m_conf is not None:
                    tm.last_match_conf = m_conf
                vision_updated_ids.add(tid)

                # Update progressive vessel length sample using fused range + estimated course
                st_now, _ = tm.imm.state()
                r_state = math.hypot(st_now[0] - cam.cam_e, st_now[1] - cam.cam_n)
                spd_now = math.hypot(st_now[2], st_now[3])
                crs_now = math.atan2(st_now[2], st_now[3]) if spd_now > 0.5 else math.radians(42.0)
                if det.confidence >= 0.6 and (r_state < 1800.0):
                    L_sample = self._estimate_length_from_box(w_px, r_state, cam.fx, _wrap_angle(crs_now - b_vis))
                    if L_sample is not None:
                        tm.length_samples.append(L_sample)
                        if self.mode == "ais_vision_fusion" and tm.last_ais_obs_ms is not None and ((t_ms - tm.last_ais_obs_ms) / 1000.0 <= self.ais_fresh_s):
                            tm.length_ais_verified = True
                        if len(tm.length_samples) > self.len_win * 2:
                            tm.length_samples = tm.length_samples[-self.len_win * 2:]

                # High-confidence AIS<->Vision match: learn per-ship bias AND feed online camera calibration!
                if self.mode == "ais_vision_fusion" and tm.last_ais_pkt is not None:
                    age_s = max(0.0, (t_ms - tm.last_ais_pkt.t_obs_ms) / 1000.0)
                    if age_s <= self.high_conf_age_s and (m_conf is not None and m_conf >= self.high_conf_thr):
                        o = tm.last_ais_pkt
                        e_a = o.east_m + o.sog_mps * age_s * math.sin(o.cog_rad)
                        n_a = o.north_m + o.sog_mps * age_s * math.cos(o.cog_rad)
                        r_a = math.hypot(e_a - cam.cam_e, n_a - cam.cam_n)
                        b_a = math.atan2(e_a - cam.cam_e, n_a - cam.cam_n)
                        if r_geo is not None and r_geo > 40.0 and 0.35 <= (r_a / r_geo) <= 2.8:
                            tm.range_ratios.append(r_a / r_geo)
                            tm.bearing_biases.append(_wrap_angle(b_a - b_vis))
                            if len(tm.range_ratios) > 12:
                                tm.range_ratios.pop(0)
                                tm.bearing_biases.pop(0)
                        if self.online_recal_enabled and 100.0 <= r_a <= 1800.0:
                            self._high_conf_cal_pairs.append((u_wl, v_wl, e_a, n_a, float(m_conf)))
                            self._since_recal += 1
                            if len(self._high_conf_cal_pairs) >= self.recal_min_matches and self._since_recal >= self.recal_every:
                                arr = np.asarray(self._high_conf_cal_pairs[-60:], dtype=np.float64)
                                # Strictly decoupled 1-DOF online water-level refinement (pose frozen!)
                                cam_new, wl_info = calibrate_water_level_from_matches(
                                    cam, arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], weights=arr[:, 4]
                                )
                                if wl_info.get("ok", False):
                                    recal_cam = cam_new
                                self._since_recal = 0

        # Step 4: Emit TrackState for all live tracks with explicit OBSERVED / EXTRAPOLATED / TERMINATED labels
        out_states: List[TrackState] = []
        for tid in sorted(self.tracks.keys()):
            tm = self.tracks[tid]
            if tm.terminated:
                continue
            dt_since_obs_s = max(0.0, (t_ms - tm.last_obs_ms) / 1000.0)
            ais_age_s = round(max(0.0, (t_ms - tm.last_ais_obs_ms) / 1000.0), 2) if tm.last_ais_obs_ms is not None else None

            got_obs_now = (tid in ais_updated_ids) or (tid in vision_updated_ids)
            max_ttl = self.ais_max_extrap_s if self.mode == "ais_only" else self.occ_max_s
            if not got_obs_now and dt_since_obs_s > max_ttl:
                # Allow fusion tracks with still-valid AIS extrapolation up to ais_max_extrap_s
                if not (self.mode == "ais_vision_fusion" and ais_age_s is not None and ais_age_s <= self.ais_max_extrap_s):
                    tm.terminated = True
                    continue

            obs_state = "OBSERVED" if got_obs_now else "EXTRAPOLATED"
            q_status = "OK"
            q_reason = None
            if cam_state.quality_status != "OK" and self.mode != "ais_only":
                q_status = "OBSERVATION_LIMITED"
                q_reason = cam_state.quality_reason
            elif obs_state == "EXTRAPOLATED":
                q_status = "OCCLUDED_EXTRAP" if self.mode != "ais_only" else "OK"
                q_reason = f"no_obs_for_{dt_since_obs_s:.1f}s"

            x, P = tm.imm.state()
            ve, vn = float(x[2]), float(x[3])
            spd = float(math.hypot(ve, vn))
            crs = float(math.atan2(ve, vn) % (2.0 * math.pi)) if spd > 0.2 else (tm.last_ais_pkt.cog_rad if tm.last_ais_pkt else math.radians(42.0))
            raw_std = float(math.sqrt(max(0.5 * (P[0, 0] + P[1, 1]), 1.0)))
            # Honest monocular systematic-uncertainty floor (Schmidt-Kalman consider pose-bias variance)
            if self.mode == "vision_only" and tm.last_r_fused is not None:
                if self.vision_range_model is not None:
                    sys_floor = float(np.clip(self.mono_sys_bias_frac * tm.last_r_fused, 12.0, self.mono_sys_bias_max_m))
                else:
                    sys_floor = float(np.clip(0.16 * tm.last_r_fused, 15.0, 260.0))
                pos_std = float(math.hypot(raw_std, sys_floor))
            else:
                pos_std = raw_std

            # Drift-angle anomaly cue (heading vs velocity course)
            drift_deg: Optional[float] = None
            if tm.last_ais_pkt is not None and tm.last_ais_pkt.heading_rad is not None and spd > 0.6:
                drift_deg = round(abs(math.degrees(_wrap_angle(tm.last_ais_pkt.heading_rad - crs))), 1)

            # Only attach visual pixel bbox when visually observed recently (<= 2.5 s) so
            # vessels that exited the camera frame never leave a frozen ghost box on empty water!
            vis_age_s = ((t_ms - tm.last_vision_ms) / 1000.0) if tm.last_vision_ms is not None else 9999.0
            fresh_bbox = [round(float(v), 1) for v in tm.last_bbox] if (tm.last_bbox is not None and vis_age_s <= 2.5) else None
            est_L, n_L = self._progressive_length(tm)
            out_states.append(
                TrackState(
                    track_id=tid,
                    t_ms=int(t_ms),
                    last_observed_ms=int(tm.last_obs_ms),
                    east_m=round(float(x[0]), 2),
                    north_m=round(float(x[1]), 2),
                    ve_mps=round(ve, 3),
                    vn_mps=round(vn, 3),
                    speed_mps=round(spd, 3),
                    course_rad=round(crs, 4),
                    cov_en=[round(float(P[0, 0]), 2), round(float(P[0, 1]), 2), round(float(P[1, 0]), 2), round(float(P[1, 1]), 2)],
                    pos_std_m=round(pos_std, 2),
                    obs_state=obs_state,
                    source_mode=self.mode,
                    ais_age_s=ais_age_s,
                    match_conf=round(float(tm.last_match_conf), 3) if tm.last_match_conf is not None else None,
                    est_length_m=round(est_L, 1) if est_L is not None else 75.0,
                    est_length_n=n_L,
                    length_source="progressive_multi_frame" if est_L is not None else "prior",
                    drift_angle_deg=drift_deg,
                    bbox_xywh=fresh_bbox,
                    r_geo_m=round(float(tm.last_r_geo), 1) if tm.last_r_geo is not None else None,
                    r_fused_m=round(float(tm.last_r_fused), 1) if tm.last_r_fused is not None else None,
                    imm_p_steady=round(float(tm.imm.mu[0]), 3),
                    imm_p_maneuver=round(float(tm.imm.mu[1]), 3),
                    tan_speed_mps=round(float(np.median(tm.tan_speed_hist[-5:])), 3) if tm.tan_speed_hist else None,
                    tan_is_downbound=tm.last_tan_is_downbound,
                    quality_status=q_status,
                    quality_reason=q_reason,
                )
            )

        return out_states, recal_cam

    def peek_pre_ais_states(
        self,
        t_ms: int,
        detections: Sequence[Detection],
        cam_state: CameraState,
        mmsi_subset: Sequence[str],
    ) -> List[TrackState]:
        """
        Read-only strictly causal snapshot of existing tracks propagated to `t_ms` (and optionally
        updated with current visual detection on a CLONED filter) BEFORE ingesting any new AIS
        packet arriving at `t_ms`. Zero mutation of internal state; zero double-counting of vision!
        """
        cam = self._cam_from_state(cam_state)
        want = set(mmsi_subset)
        det_by_id: Dict[str, Detection] = {}
        if self.mode == "ais_vision_fusion" and cam_state.registration_valid:
            for d in detections:
                if d.mmsi_hint is not None and d.mmsi_hint in want:
                    det_by_id[d.mmsi_hint] = d

        snaps: List[TrackState] = []
        for tid in sorted(want):
            tm = self.tracks.get(tid)
            if tm is None or tm.terminated:
                continue
            imm_c = tm.imm.clone()
            imm_c.predict(t_ms)
            ais_age_s = round(max(0.0, (t_ms - tm.last_ais_obs_ms) / 1000.0), 2) if tm.last_ais_obs_ms is not None else None
            # Apply current visual frame onto the CLONED filter if in fusion mode (same match_conf gate!)
            det = det_by_id.get(tid)
            if det is not None and self.mode == "ais_vision_fusion" and (tm.last_match_conf is None or tm.last_match_conf >= 0.35):
                b_vis, r_geo, sig_geo, _, _ = self._vision_ray_measure(det, cam)
                if tm.range_ratios and r_geo is not None:
                    ratio = float(np.median(tm.range_ratios[-6:]))
                    db_bias = float(np.median(tm.bearing_biases[-6:])) if tm.bearing_biases else 0.0
                    r_meas = float(np.clip(r_geo * ratio, 40.0, 3500.0))
                    b_vis_corr = _wrap_angle(b_vis + db_bias)
                    sig_r = float(np.clip(min(sig_geo * 0.65, 38.0), self.min_sig_r, 120.0))
                else:
                    r_meas, sig_r, b_vis_corr = r_geo, sig_geo, b_vis
                ais_age_now = ais_age_s if ais_age_s is not None else 9999.0
                has_bias = len(tm.bearing_biases) >= 2
                has_kp = (det.bow_px is not None and det.stern_px is not None)
                sig_b_eff = 0.006 if has_kp else (0.022 if has_bias else 0.040)
                if ais_age_now > max(self.ais_fresh_s, 25.0):
                    if r_meas is not None and sig_geo <= 85.0 and len(tm.range_ratios) >= 3:
                        eff_sig_r = max(sig_r, 40.0)
                        if not imm_c.update_bearing_range(cam.cam_e, cam.cam_n, b_vis_corr, r_meas, sig_b_eff, eff_sig_r, chi2_gate=9.0):
                            if has_bias:
                                imm_c.update_bearing_only(cam.cam_e, cam.cam_n, b_vis_corr, sig_b_eff, chi2_gate=7.5)
                    elif has_bias:
                        imm_c.update_bearing_only(cam.cam_e, cam.cam_n, b_vis_corr, sig_b_eff, chi2_gate=7.5)

            x, P = imm_c.state()
            ve, vn = float(x[2]), float(x[3])
            spd = float(math.hypot(ve, vn))
            crs = float(math.atan2(ve, vn) % (2.0 * math.pi)) if spd > 0.2 else (tm.last_ais_pkt.cog_rad if tm.last_ais_pkt else math.radians(42.0))
            pos_std = float(math.sqrt(max(0.5 * (P[0, 0] + P[1, 1]), 1.0)))
            est_L, n_L = self._progressive_length(tm)
            snaps.append(
                TrackState(
                    track_id=tid,
                    t_ms=int(t_ms),
                    last_observed_ms=int(tm.last_obs_ms),
                    east_m=round(float(x[0]), 2),
                    north_m=round(float(x[1]), 2),
                    ve_mps=round(ve, 3),
                    vn_mps=round(vn, 3),
                    speed_mps=round(spd, 3),
                    course_rad=round(crs, 4),
                    cov_en=[round(float(P[0, 0]), 2), round(float(P[0, 1]), 2), round(float(P[1, 0]), 2), round(float(P[1, 1]), 2)],
                    pos_std_m=round(pos_std, 2),
                    obs_state="EXTRAPOLATED",
                    source_mode=self.mode,
                    ais_age_s=ais_age_s,
                    match_conf=round(float(tm.last_match_conf), 3) if tm.last_match_conf is not None else None,
                    est_length_m=round(est_L, 1) if est_L is not None else 75.0,
                    est_length_n=n_L,
                    length_source="progressive_multi_frame" if est_L is not None else "prior",
                    drift_angle_deg=None,
                    bbox_xywh=[round(float(v), 1) for v in tm.last_bbox] if tm.last_bbox is not None else None,
                    r_geo_m=round(float(tm.last_r_geo), 1) if tm.last_r_geo is not None else None,
                    r_fused_m=round(float(tm.last_r_fused), 1) if tm.last_r_fused is not None else None,
                    imm_p_steady=round(float(imm_c.mu[0]), 3),
                    imm_p_maneuver=round(float(imm_c.mu[1]), 3),
                    quality_status="OK",
                    quality_reason=None,
                )
            )
        return snaps
