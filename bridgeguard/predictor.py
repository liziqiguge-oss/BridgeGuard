"""
Fairway Soft-Constraint + Dual-Branch Anomaly Trajectory Predictor.

Design strictly matches user's engineering decision:
  - Same clean `predict(track_states, site_bundle, horizons_s)` interface switches seamlessly
    between `const_vel` baseline and `soft_fairway_nomoto`.
  - Fairway centerline acts as a SOFT prior stabilizing normal transit, while EXPLICITLY
    decaying off-fairway / high-drift-angle vessels into an unconstrained excursion branch so
    genuine pier-collision trajectories are NEVER suppressed!
  - Explicitly separates `std_init_m` (localization uncertainty) and `std_motion_m` (kinematic growth).
  - Purely read-only on `track_states` (deterministic seed from `track_id, t_ms` -> exact prefix consistency).
"""
from __future__ import annotations

import hashlib
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import Forecast, SiteBundle, TrackState


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _nearest_fairway_tangent_and_offset(
    e: float,
    n: float,
    course_rad: float,
    centerline: np.ndarray,
) -> Tuple[float, float]:
    """
    Return `(lateral_err_m, fairway_course_rad)` where `lateral_err_m` is signed cross-track offset
    to the right of the river centerline oriented in the ship's travel direction (up/down-river).
    """
    if centerline is None or len(centerline) < 2:
        # Fallback nominal 42 deg Yangtze axis
        ax = math.radians(42.0)
        if math.cos(course_rad - ax) < 0:
            ax = (ax + math.pi) % (2.0 * math.pi)
        return 0.0, ax
    diffs = centerline - np.array([e, n], dtype=np.float64)
    dists2 = diffs[:, 0] ** 2 + diffs[:, 1] ** 2
    idx = int(np.argmin(dists2))
    i0 = max(0, idx - 1)
    i1 = min(len(centerline) - 1, idx + 1)
    seg = centerline[i1] - centerline[i0]
    seg_n = float(np.linalg.norm(seg))
    if seg_n < 1e-3:
        return 0.0, course_rad
    fw_crs = math.atan2(seg[0], seg[1]) % (2.0 * math.pi)
    if math.cos(course_rad - fw_crs) < 0.0:
        fw_crs = (fw_crs + math.pi) % (2.0 * math.pi)
    # Right normal of `fw_crs` in EN: [cos(fw_crs), -sin(fw_crs)]
    de = e - centerline[idx, 0]
    dn = n - centerline[idx, 1]
    lat_err = de * math.cos(fw_crs) - dn * math.sin(fw_crs)
    return float(lat_err), float(fw_crs)


class TrajectoryPredictor:
    """Stateless, deterministic trajectory predictor supporting `const_vel` and `soft_fairway_nomoto`."""

    def __init__(self, method: str = "soft_fairway_nomoto", cfg: Optional[Dict[str, Any]] = None):
        assert method in ("const_vel", "soft_fairway_nomoto")
        self.method = method
        self.cfg = cfg or {}
        pcfg = self.cfg.get("prediction", {})
        self.dt_roll = float(pcfg.get("dt_roll_s", 2.0))
        self.n_particles = int(pcfg.get("n_particles", 128))
        self.soft_gain = float(pcfg.get("fairway_soft_gain", 0.14))
        self.anom_lat_m = float(pcfg.get("fairway_anomaly_lateral_m", 180.0))
        self.anom_hdg_deg = float(pcfg.get("fairway_anomaly_heading_deg", 20.0))
        self.anom_drift_deg = float(pcfg.get("drift_angle_anomaly_deg", 22.0))

    @staticmethod
    def _seed_for(track_id: str, t_ms: int) -> int:
        h = hashlib.blake2b(f"{track_id}:{t_ms}".encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(h, "little")

    def predict(
        self,
        track_states: Sequence[TrackState],
        site_bundle: Optional[SiteBundle],
        horizons_s: Sequence[float] = (30.0, 60.0, 120.0),
    ) -> List[Forecast]:
        max_h = max(float(h) for h in horizons_s) if horizons_s else 120.0
        steps = max(2, int(round(max_h / self.dt_roll)))
        times = np.arange(steps + 1, dtype=np.float64) * self.dt_roll
        cl = (
            np.asarray(site_bundle.fairway_centerline_en, dtype=np.float64)
            if (site_bundle is not None and site_bundle.fairway_centerline_en)
            else None
        )

        out: List[Forecast] = []
        for tr in track_states:
            if tr.obs_state == "TERMINATED":
                continue

            if self.method == "const_vel":
                mean_en = np.column_stack([
                    tr.east_m + tr.ve_mps * times,
                    tr.north_m + tr.vn_mps * times,
                ])
                std_init = np.full_like(times, float(tr.pos_std_m))
                # Constant-velocity motion spread grows smoothly with horizon
                std_motion = 1.8 + 0.24 * times + 0.0012 * (times ** 2)
                std_tot = np.hypot(std_init, std_motion)
                out.append(
                    Forecast(
                        track_id=tr.track_id,
                        t_issue_ms=tr.t_ms,
                        predictor_version="const_vel_v1",
                        horizons_s=[float(h) for h in horizons_s],
                        times_s=[round(float(t), 1) for t in times],
                        mean_en=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in mean_en],
                        std_init_m=[round(float(s), 2) for s in std_init],
                        std_motion_m=[round(float(s), 2) for s in std_motion],
                        std_total_m=[round(float(s), 2) for s in std_tot],
                        fairway_regime="CONSTANT_VELOCITY",
                    )
                )
                continue

            # ---- Soft-Fairway Nomoto + Anomaly Excursion Branch ----
            # For uncertain pure-vision tracks (`source_mode == "vision_only"`), Bayesian-regularize noisy
            # radial range-derivative velocity toward the site's training-fold river flow prior while
            # preserving genuine drift/cross-river anomalies (`excursion` branch stays unconstrained)!
            eff_speed = float(tr.speed_mps)
            eff_course = float(tr.course_rad)
            lat0, fw_crs0 = _nearest_fairway_tangent_and_offset(tr.east_m, tr.north_m, eff_course, cl)
            raw_hdg_dev_deg = abs(math.degrees(_wrap_angle(eff_course - fw_crs0)))
            hdg_dev_deg = raw_hdg_dev_deg

            if tr.source_mode == "vision_only":
                # Determine upbound vs downbound direction cleanly: prefer causal horizontal optical flow
                # (`tr.tan_is_downbound`, immune to radial range jitter!) over noisy radial IMM heading!
                riv_ax = math.radians(site_bundle.river_axis_deg if site_bundle is not None else 42.0)
                if tr.tan_is_downbound is not None:
                    is_downbound = bool(tr.tan_is_downbound)
                    # Orient local fairway tangent `fw_crs0` to match verified visual travel direction!
                    if (math.cos(fw_crs0 - riv_ax) >= 0.0) != is_downbound:
                        fw_crs0 = (fw_crs0 + math.pi) % (2.0 * math.pi)
                        lat0 = -lat0
                        raw_hdg_dev_deg = abs(math.degrees(_wrap_angle(eff_course - fw_crs0)))
                        hdg_dev_deg = raw_hdg_dev_deg
                else:
                    is_downbound = math.cos(fw_crs0 - riv_ax) >= 0.0

                if site_bundle is not None:
                    spd_prior = float(site_bundle.river_down_speed_mps if is_downbound else site_bundle.river_up_speed_mps)
                else:
                    spd_prior = 3.8 if is_downbound else 2.6

                # Uncertainty weight: decay regularization smoothly when observable raw course deviates
                # strongly from fairway (`raw_hdg_dev_deg >= anom_hdg_deg`), preserving dark-vessel escape!
                w_base = float(np.clip(tr.pos_std_m / 55.0, 0.40, 0.88))
                exc_gate = float(np.clip(1.0 - max(0.0, raw_hdg_dev_deg - self.anom_hdg_deg) / 14.0, 0.15, 1.0))
                w_reg = w_base * exc_gate
                if tr.tan_speed_mps is not None:
                    # Horizontal optical-flow tangential speed (`r * db/dt / dot`) is 15x cleaner than radial dr/dt!
                    spd_obs = float(np.clip(tr.tan_speed_mps, 0.6, 6.0))
                    # Anchor speed by blending optical-flow speed (0.60) + training-fold directional prior (0.40)
                    eff_speed = float(np.clip(0.60 * spd_obs + 0.40 * spd_prior, 0.8, 5.8))
                    # Align course smoothly toward local fairway tangent unless huge genuine excursion
                    d_ang = _wrap_angle(fw_crs0 - eff_course)
                    eff_course = (eff_course + w_reg * d_ang) % (2.0 * math.pi)
                    hdg_dev_deg = abs(math.degrees(_wrap_angle(eff_course - fw_crs0)))
                elif hdg_dev_deg < 65.0 or eff_speed < 1.2:
                    d_ang = _wrap_angle(fw_crs0 - eff_course)
                    eff_course = (eff_course + w_reg * d_ang) % (2.0 * math.pi)
                    w_spd = 0.55 * w_reg
                    eff_speed = float(np.clip((1.0 - w_spd) * eff_speed + w_spd * spd_prior, 0.8, 5.8))
                    hdg_dev_deg = abs(math.degrees(_wrap_angle(eff_course - fw_crs0)))
                else:
                    eff_speed = float(np.clip(eff_speed, 0.8, 5.5))

            drift_anom = (tr.drift_angle_deg is not None) and (tr.drift_angle_deg >= self.anom_drift_deg)
            vis_hdg_thr = self.anom_hdg_deg * 1.15 if tr.source_mode == "vision_only" else self.anom_hdg_deg
            off_fw_anom = (abs(lat0) > self.anom_lat_m) or (raw_hdg_dev_deg > vis_hdg_thr)

            if drift_anom:
                regime = "DRIFT_EXCURSION"
                soft_alpha = 0.0    # Never pull a drifting ship artificially back into fairway!
            elif off_fw_anom:
                regime = "OFF_FAIRWAY_ANOMALY"
                soft_alpha = 0.15 * self.soft_gain  # Preserve actual off-fairway course!
            else:
                regime = "NORMAL_FAIRWAY"
                soft_alpha = self.soft_gain * (1.8 if tr.source_mode == "vision_only" else 1.0)

            # Nomoto time constant scales with vessel length L
            L_m = float(tr.est_length_m or 75.0)
            T_nom = float(np.clip(0.32 * L_m, 12.0, 55.0))
            omega_max = float(np.clip(0.032 * (75.0 / max(L_m, 30.0)), 0.009, 0.04))

            # Generate 3 interpretable trajectory modes:
            #   Mode 0: Nominal soft-fairway guided Nomoto path
            #   Mode 1: Unconstrained current-course excursion branch (protects against missed pier strikes!)
            #   Mode 2: Port/Starboard steering continuation branch
            def rollout_single(alpha_fw: float, om_bias: float, use_raw_kin: bool = False) -> np.ndarray:
                pts = np.zeros((steps + 1, 2), dtype=np.float64)
                e, n = tr.east_m, tr.north_m
                U = max(tr.speed_mps if use_raw_kin else eff_speed, 0.25)
                psi = tr.course_rad if use_raw_kin else eff_course
                om = 0.0
                pts[0] = [e, n]
                for k in range(1, steps + 1):
                    if alpha_fw > 1e-4 and cl is not None and U >= 0.6:
                        lat_k, fw_k = _nearest_fairway_tangent_and_offset(e, n, psi, cl)
                        # Follow river bend curvature while respecting parallel upbound/downbound lanes (`lat0`),
                        # never pulling a normal lane-keeping ship across the channel into the single median line!
                        lane_dev = lat_k - float(np.clip(lat0, -self.anom_lat_m, self.anom_lat_m))
                        steer_back = float(np.clip(-lane_dev / 900.0, -0.10, 0.10))
                        tgt_psi = fw_k + steer_back
                        err_psi = _wrap_angle(tgt_psi - psi)
                        om_cmd = float(np.clip(alpha_fw * err_psi + om_bias, -omega_max, omega_max))
                    else:
                        om_cmd = float(np.clip(om_bias, -omega_max, omega_max))
                    om = om + ((om_cmd - om) / T_nom) * self.dt_roll
                    psi = (psi + om * self.dt_roll) % (2.0 * math.pi)
                    e = e + U * math.sin(psi) * self.dt_roll
                    n = n + U * math.cos(psi) * self.dt_roll
                    pts[k] = [e, n]
                return pts

            m_nom = rollout_single(soft_alpha, 0.0, use_raw_kin=False)
            m_exc = rollout_single(0.0, 0.0, use_raw_kin=(tr.source_mode != "vision_only"))
            # Symmetric maneuver excursion branch kept for risk envelope; mean stays unbiased on straight transit!
            p_man = float(tr.imm_p_maneuver if tr.imm_p_maneuver is not None else 0.2)
            sign_turn = -1.0 if _wrap_angle(eff_course - fw_crs0) < 0 else 1.0
            m_turn = rollout_single(0.0, sign_turn * 0.18 * omega_max, use_raw_kin=False)

            if regime == "NORMAL_FAIRWAY":
                w_modes = [0.75, 0.25, 0.0] if tr.source_mode == "vision_only" else [0.65, 0.35, 0.0]
                mean_en = w_modes[0] * m_nom + w_modes[1] * m_exc
            elif regime == "OFF_FAIRWAY_ANOMALY":
                w_modes = [0.25, 0.60, 0.15] if tr.source_mode == "vision_only" else [0.15, 0.70, 0.15]
                mean_en = (0.35 if tr.source_mode == "vision_only" else 0.15) * m_nom + (0.65 if tr.source_mode == "vision_only" else 0.85) * m_exc
            else:
                w_modes = [0.05, 0.75, 0.20]
                mean_en = 0.05 * m_nom + 0.95 * m_exc

            # Explicitly separated initial-position uncertainty vs motion-evolution uncertainty
            std_init = np.full_like(times, float(tr.pos_std_m))
            # Maneuvering / off-fairway / high-AIS-age vessels naturally widen motion spread
            man_mult = 1.0 + 0.7 * p_man + (0.45 if regime != "NORMAL_FAIRWAY" else 0.0)
            std_motion = (2.0 + 0.20 * times + 0.0010 * (times ** 2)) * man_mult
            std_tot = np.hypot(std_init, std_motion)

            out.append(
                Forecast(
                    track_id=tr.track_id,
                    t_issue_ms=tr.t_ms,
                    predictor_version="soft_fairway_nomoto_v1",
                    horizons_s=[float(h) for h in horizons_s],
                    times_s=[round(float(t), 1) for t in times],
                    mean_en=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in mean_en],
                    std_init_m=[round(float(s), 2) for s in std_init],
                    std_motion_m=[round(float(s), 2) for s in std_motion],
                    std_total_m=[round(float(s), 2) for s in std_tot],
                    fairway_regime=regime,
                    modes_en=[
                        [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in m_nom[::2]],
                        [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in m_exc[::2]],
                        [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in m_turn[::2]],
                    ],
                    mode_weights=w_modes,
                )
            )
        return out
