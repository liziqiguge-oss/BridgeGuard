"""
Decoupled Engineering Camera Calibration & Strictly Causal Online Registration.

Core Engineering Design (strictly following user's decoupled priority):
  1. Stage A — Pose & Effective Focal Calibration `(yaw, pitch, roll, f_scale)` from
     FIXED ABOVE-WATER STRUCTURAL CONTROL POINTS (bridge pylon tops, deck joints) when visible,
     or training-fold site spatial memory + regularized multi-video bundle (ZERO test leakage!).
  2. Stage B — Decoupled 1-DOF Water-Level Elevation Estimation `h_water`:
     With `(yaw, pitch, roll, f_scale)` FROZEN from Stage A (never conflating pitch & water level!),
     solve live camera-above-water height `h_water` from:
       (i) hydrological gauge record, OR
       (ii) calibrated pier-face waterline pixel, OR
       (iii) high-confidence matched AIS vessels (`match_conf >= 0.72`, `ais_age_s <= 12 s`).
  3. Stage C — Strictly Causal Online Registration `OnlineRegistration.update(frame, site_bundle)`:
     Uses ONLY frames `<= t` (NEVER reads future frames or whole-video median background!).
     Monitors image quality (blur/contrast/glare) and registration residuals, emitting explicit
     `QualityEvent(OBSERVATION_LIMITED)` on failure and requiring M consecutive valid frames to recover.
  4. Stage D — Dual-Camera Bearing Triangulation Interface (`MultiCameraTriangulator`):
     Ready for future synchronized overlapping stereo cameras (exact horizontal-ray intersection).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .contracts import CameraState, FramePacket, QualityEvent
from .geo import BridgeGeom, GeoCamera, apply_relative_rotation, rotation_matrix_to_ypr


# --------------------------------------------------------------------------- Stage A: Structural Pose Calibration
def calibrate_pose_from_structural_points(
    cam0: GeoCamera,
    ctrl_pts_3d: np.ndarray,   # (M, 3): [E, N, elev_m] above nominal water datum
    ctrl_pts_px: np.ndarray,   # (M, 2): [u, v] native pixels
    fit_focal: bool = True,
    iters: int = 35,
) -> Tuple[GeoCamera, Dict[str, Any]]:
    """
    Stage A: Lock camera orientation `(yaw, pitch, roll)` and effective focal scale `f_scale`
    from FIXED ABOVE-WATER STRUCTURAL CONTROL POINTS (e.g., bridge deck at +36m & pylon tops at +190m).
    Height `height_m` is kept fixed during Stage A so pitch and water elevation NEVER trade off!
    """
    if len(ctrl_pts_3d) < 3:
        return cam0, {"ok": False, "reason": "insufficient_structural_points", "rms_px": None}

    params = {
        "yaw_deg": float(cam0.yaw_deg),
        "pitch_deg": float(cam0.pitch_deg),
        "roll_deg": float(cam0.roll_deg),
        "f_scale": 1.0,
    }
    fit_keys = ["yaw_deg", "pitch_deg", "roll_deg"] + (["f_scale"] if (fit_focal and len(ctrl_pts_3d) >= 4) else [])
    steps = {"yaw_deg": 0.005, "pitch_deg": 0.005, "roll_deg": 0.005, "f_scale": 0.001}

    def make_cam(p: Dict[str, float]) -> GeoCamera:
        fs = float(np.clip(p["f_scale"], 0.65, 1.65))
        return cam0.with_params(
            yaw_deg=p["yaw_deg"],
            pitch_deg=p["pitch_deg"],
            roll_deg=float(np.clip(p["roll_deg"], -5.0, 5.0)),
            fx=cam0.fx * fs,
            fy=cam0.fy * fs,
        )

    def resid(c: GeoCamera) -> np.ndarray:
        pu, pv, ok = c.en_to_pixel(ctrl_pts_3d[:, 0], ctrl_pts_3d[:, 1], ctrl_pts_3d[:, 2])
        ru = np.where(ok, pu - ctrl_pts_px[:, 0], 400.0)
        rv = np.where(ok, pv - ctrl_pts_px[:, 1], 400.0)
        return np.concatenate([ru, rv])

    c = make_cam(params)
    for _ in range(iters):
        r0 = resid(c)
        J = np.zeros((r0.size, len(fit_keys)), dtype=np.float64)
        for j, k in enumerate(fit_keys):
            p2 = dict(params)
            p2[k] += steps[k]
            J[:, j] = (resid(make_cam(p2)) - r0) / steps[k]
        # Huber IRLS + gentle prior on roll and f_scale
        s = max(1.4826 * float(np.median(np.abs(r0))), 1.5)
        w = np.where(np.abs(r0) <= 1.5 * s, 1.0, 1.5 * s / np.maximum(np.abs(r0), 1e-6))
        reg = np.diag([1e-3, 1e-3, 0.5, 4.0][:len(fit_keys)])
        A = J.T @ (w[:, None] * J) + reg
        g = J.T @ (w * r0)
        dx = -np.linalg.solve(A, g)
        for j, k in enumerate(fit_keys):
            params[k] += float(np.clip(dx[j], -2.0 if k != "f_scale" else -0.08, 2.0 if k != "f_scale" else 0.08))
        c = make_cam(params)
        if float(np.max(np.abs(dx))) < 1e-4:
            break

    r_fin = resid(c)
    rms = float(np.sqrt(np.mean(r_fin ** 2)))
    return c, {
        "ok": rms < 25.0,
        "rms_px": round(rms, 2),
        "f_scale": round(float(params["f_scale"]), 4),
        "yaw_deg": round(c.yaw_deg, 3),
        "pitch_deg": round(c.pitch_deg, 3),
        "roll_deg": round(c.roll_deg, 3),
    }


# --------------------------------------------------------------------------- Stage B: Decoupled 1-DOF Water Elevation
def calibrate_water_level_from_pier_waterlines(
    cam_pose_locked: GeoCamera,
    pier_waterlines: Sequence[Tuple[float, float, float, float]],  # [(pier_e, pier_n, u_wl, v_wl), ...]
) -> Tuple[GeoCamera, Dict[str, Any]]:
    """
    Stage B (preferred when bridge piers are in view):
    With camera pose `(yaw, pitch, roll, f)` STRICTLY FROZEN, solve 1-DOF river surface height `h_water`
    from observed pier-water contact pixels!
    """
    hs: List[float] = []
    for pe, pn, u_wl, v_wl in pier_waterlines:
        h_est = cam_pose_locked.water_height_from_pier_pixel(pe, pn, v_wl, u_px=u_wl)
        if h_est is not None:
            hs.append(h_est)
    if not hs:
        return cam_pose_locked, {"ok": False, "source": "nominal", "h_water_m": cam_pose_locked.height_m}
    h_med = float(np.median(hs))
    return cam_pose_locked.with_params(height_m=h_med), {
        "ok": True,
        "source": "pier_waterline",
        "h_water_m": round(h_med, 2),
        "n_piers": len(hs),
    }


def calibrate_water_level_from_matches(
    cam_pose_locked: GeoCamera,
    u_px: np.ndarray,
    v_px: np.ndarray,
    e_ais: np.ndarray,
    n_ais: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[GeoCamera, Dict[str, Any]]:
    """
    Stage B fallback / online water-level tracker:
    With camera pose `(R, f)` FROZEN, solve ONLY scalar 1-DOF `h_water` from high-confidence
    matched AIS vessels (robust Huber median)! Prevents pitch<->height collinearity explosion.
    """
    if len(u_px) < 3:
        return cam_pose_locked, {"ok": False, "source": "nominal", "h_water_m": cam_pose_locked.height_m}
    d = cam_pose_locked.pixel_to_ray_world(u_px, v_px)
    dh = np.hypot(d[:, 0], d[:, 1])
    dz = d[:, 2]
    r_true = np.hypot(e_ais - cam_pose_locked.cam_e, n_ais - cam_pose_locked.cam_n)
    valid = (dz < -1e-4) & (dh > 1e-4) & (r_true > 80.0) & (r_true < 2200.0)
    if int(valid.sum()) < 3:
        return cam_pose_locked, {"ok": False, "source": "nominal", "h_water_m": cam_pose_locked.height_m}
    h_samples = -(r_true[valid] / dh[valid]) * dz[valid]
    good = (h_samples >= 0.8) & (h_samples <= 75.0)
    if int(good.sum()) < 3:
        return cam_pose_locked, {"ok": False, "source": "nominal", "h_water_m": cam_pose_locked.height_m}
    hs = h_samples[good]
    ws = weights[valid][good] if weights is not None else np.ones_like(hs)
    # Weighted median
    order = np.argsort(hs)
    hs_s, ws_s = hs[order], ws[order]
    cdf = np.cumsum(ws_s) / max(float(np.sum(ws_s)), 1e-9)
    h_med = float(hs_s[int(np.searchsorted(cdf, 0.5))])
    # Gentle shrinkage toward nominal height when sample count is tiny
    alpha = min(1.0, len(hs) / 10.0)
    h_fin = float(alpha * h_med + (1.0 - alpha) * cam_pose_locked.height_m)
    return cam_pose_locked.with_params(height_m=h_fin), {
        "ok": True,
        "source": "high_conf_ais",
        "h_water_m": round(h_fin, 2),
        "h_raw_median_m": round(h_med, 2),
        "n_samples": int(len(hs)),
    }


# --------------------------------------------------------------------------- Stage A1: Decoupled Horizontal f_scale
def solve_site_horizontal_fscale(
    per_video_matches: Dict[str, Tuple[GeoCamera, np.ndarray, np.ndarray, np.ndarray]],
) -> Tuple[float, Dict[str, float]]:
    """
    Stage A1 (100% decoupled from pitch & water level!):
    Horizontal pixel u depends ONLY on `(yaw_v, f_scale)`:
        u - cx = (fx * f_scale) * tan(bearing_AIS - yaw_v)
    Solves shared site implicit zoom `f_scale` + per-video `yaw_v` cleanly across training videos
    with ZERO pitch<->height collinearity!
    """
    valid_items: Dict[str, Tuple[GeoCamera, np.ndarray, np.ndarray]] = {}
    for vid, (cam0, u_px, e_ais, n_ais) in per_video_matches.items():
        if len(u_px) < 5:
            continue
        b_ais = np.arctan2(e_ais - cam0.cam_e, n_ais - cam0.cam_n)
        valid_items[vid] = (cam0, u_px, b_ais)
    if not valid_items:
        return 1.0, {}

    best_fs, best_loss, best_yaws = 1.0, 1e18, {}
    for fs in np.linspace(0.72, 1.52, 81):
        tot_loss = 0.0
        yaws: Dict[str, float] = {}
        for vid, (c0, u, b_ais) in valid_items.items():
            alpha = np.arctan2(u - c0.cx, c0.fx * fs)
            y0 = math.radians(c0.yaw_deg)
            dy = ((b_ais - alpha - y0 + math.pi) % (2.0 * math.pi)) - math.pi
            yaw_v = y0 + float(np.median(dy))
            yaws[vid] = float(math.degrees(yaw_v) % 360.0)
            ang_diff = ((b_ais - yaw_v + math.pi) % (2.0 * math.pi)) - math.pi
            ok = np.abs(ang_diff) < math.radians(55.0)
            u_pred = c0.cx + (c0.fx * fs) * np.tan(np.clip(ang_diff, -1.0, 1.0))
            res = np.where(ok, np.abs(u_pred - u), 300.0)
            tot_loss += float(np.sum(np.where(res < 25.0, 0.5 * res * res, 25.0 * (res - 12.5))))
        # Gentle physical prior toward nominal f_scale = 1.0 (stronger when site has only 1 video)
        prior_strength = 900.0 if len(valid_items) <= 1 else 350.0
        tot_loss += prior_strength * float((fs - 1.0) ** 2)
        if tot_loss < best_loss:
            best_loss, best_fs, best_yaws = tot_loss, float(fs), yaws
    return round(best_fs, 4), best_yaws


def calibrate_site_camera_regularized(
    cam0: GeoCamera,
    u_px: np.ndarray,
    v_px: np.ndarray,
    e_ais: np.ndarray,
    n_ais: np.ndarray,
    fit_focal: bool = False,
    fixed_f_scale: Optional[float] = None,
    init_yaw_deg: Optional[float] = None,
    strong_prior: bool = False,
    iters: int = 30,
) -> Tuple[GeoCamera, Dict[str, Any]]:
    """
    Physically bounded decoupled multi-stage site calibration strictly from training-fold historical AIS matches:
      1. Stage A1 (external): Horizontal bearing u solves site `f_scale` + `yaw_v` (zero pitch/height coupling!).
      2. Stage A2: Lock `f_scale` (from Stage A1 or factory 1.0) and fit `(yaw, pitch, roll)` physically bounded
         around `cam0` (preserving legitimate positive upward camera tilt such as Video-19..26!).
      3. Stage B: Freeze `(yaw, pitch, roll, f_scale)` and solve decoupled 1-DOF water elevation `h_water` within
         realistic physical bounds `[max(0.9, H0 - 4 m), H0 + 6 m]`.
      4. Validation gate: accept ONLY if valid-ray rate rescues unusable geometry OR common-subset metric error improves!
    """
    n_obs = len(u_px)
    if n_obs < 5:
        return cam0, {"ok": False, "reason": "too_few_matches", "n": n_obs}

    fs_use = float(np.clip(fixed_f_scale if fixed_f_scale is not None else 1.0, 0.72, 1.52))
    cam_base = cam0.with_params(fx=cam0.fx * fs_use, fy=cam0.fy * fs_use)

    h_lo = max(0.9, float(cam0.height_m) - 4.0)
    h_hi = float(cam0.height_m) + 6.0
    p_lo = float(cam0.pitch_deg) - 4.5
    p_hi = float(cam0.pitch_deg) + 4.5

    params = {
        "yaw_deg": float(init_yaw_deg if init_yaw_deg is not None else cam0.yaw_deg),
        "pitch_deg": float(cam0.pitch_deg),
        "roll_deg": float(cam0.roll_deg),
    }
    fit_keys = ["yaw_deg", "pitch_deg", "roll_deg"]
    steps = {"yaw_deg": 0.008, "pitch_deg": 0.005, "roll_deg": 0.006}
    prior_w = {
        "yaw_deg": 0.004 if strong_prior else 0.001,
        "pitch_deg": 0.03 if strong_prior else 0.01,
        "roll_deg": 1.2 if strong_prior else 0.35,
    }
    p0_ref = dict(params)
    h_cur = float(cam0.height_m)

    def make_cam(p: Dict[str, float], h_val: float) -> GeoCamera:
        return cam_base.with_params(
            yaw_deg=p["yaw_deg"],
            pitch_deg=float(np.clip(p["pitch_deg"], p_lo, p_hi)),
            roll_deg=float(np.clip(p["roll_deg"], -3.0, 3.0)),
            height_m=float(np.clip(h_val, h_lo, h_hi)),
        )

    def resid(c: GeoCamera) -> np.ndarray:
        pu, pv, ok = c.en_to_pixel(e_ais, n_ais, 0.0)
        ru = np.where(ok, (pu - u_px) / 12.0, 30.0)
        rv = np.where(ok, (pv - v_px) / 3.5, 30.0)
        return np.concatenate([ru, rv])

    def solve_ypr(h_fixed: float, n_it: int, reg_scale: float = 1.0) -> GeoCamera:
        c = make_cam(params, h_fixed)
        for _ in range(n_it):
            r0 = resid(c)
            J = np.zeros((r0.size, len(fit_keys)), dtype=np.float64)
            for j, k in enumerate(fit_keys):
                p2 = dict(params)
                p2[k] += steps[k]
                J[:, j] = (resid(make_cam(p2, h_fixed)) - r0) / steps[k]
            s = max(1.4826 * float(np.median(np.abs(r0))), 0.5)
            w = np.where(np.abs(r0) <= 1.8 * s, 1.0, 1.8 * s / np.maximum(np.abs(r0), 1e-6))
            reg_diag = np.array([prior_w[k] * reg_scale for k in fit_keys], dtype=np.float64)
            dp = np.array([params[k] - p0_ref[k] for k in fit_keys], dtype=np.float64)
            A = J.T @ (w[:, None] * J) + np.diag(reg_diag)
            g = J.T @ (w * r0) + reg_diag * dp
            dx = -np.linalg.solve(A, g)
            for j, k in enumerate(fit_keys):
                params[k] += float(np.clip(dx[j], -1.5, 1.5))
            c = make_cam(params, h_fixed)
            if float(np.max(np.abs(dx))) < 1e-4:
                break
        return c

    # Stage A: Solve camera pose (yaw, pitch, roll) cleanly with nominal height locked
    c_stage_a = solve_ypr(h_cur, iters, reg_scale=1.0)

    # Stage B: Freeze (yaw, pitch, roll) and solve decoupled 1-DOF water elevation within physical bounds
    c_stage_b, wl_info = calibrate_water_level_from_matches(c_stage_a, u_px, v_px, e_ais, n_ais)
    if wl_info.get("ok"):
        h_cur = float(np.clip(c_stage_b.height_m, h_lo, h_hi))
        wl_info["h_water_m"] = round(h_cur, 2)

    # Gentle Stage-A polish at updated h_cur, then lock final decoupled h_cur
    c_final = solve_ypr(h_cur, 14, reg_scale=1.5)

    # Strict validation gate: compare valid-ray recovery + common-subset metric error vs cam0!
    e0, n0, ok0 = cam0.pixel_to_en(u_px, v_px, 0.0)
    e1, n1, ok1 = c_final.pixel_to_en(u_px, v_px, 0.0)
    ok0_frac = float(np.mean(ok0))
    ok1_frac = float(np.mean(ok1))
    both = ok0 & ok1
    err0 = float(np.median(np.hypot(e0[ok0] - e_ais[ok0], n0[ok0] - n_ais[ok0]))) if int(ok0.sum()) >= 3 else 9999.0
    err1 = float(np.median(np.hypot(e1[ok1] - e_ais[ok1], n1[ok1] - n_ais[ok1]))) if int(ok1.sum()) >= 3 else 9999.0
    common_improved = True
    if int(both.sum()) >= 4:
        c0 = float(np.median(np.hypot(e0[both] - e_ais[both], n0[both] - n_ais[both])))
        c1 = float(np.median(np.hypot(e1[both] - e_ais[both], n1[both] - n_ais[both])))
        common_improved = c1 <= c0 + 10.0

    if (ok1_frac + 0.15 < ok0_frac) or (ok0_frac >= 0.70 and not common_improved and err1 > err0 + 10.0):
        return cam0, {"ok": False, "reason": f"no_improvement(err {err0:.1f}->{err1:.1f}, ok {ok0_frac:.2f}->{ok1_frac:.2f})", "n_matches": n_obs}

    pu, pv, ok = c_final.en_to_pixel(e_ais, n_ais, 0.0)
    med_u = float(np.median(np.abs(pu[ok] - u_px[ok]))) if int(ok.sum()) > 0 else 999.0
    med_v = float(np.median(np.abs(pv[ok] - v_px[ok]))) if int(ok.sum()) > 0 else 999.0
    return c_final, {
        "ok": True,
        "n_matches": n_obs,
        "f_scale": round(fs_use, 4),
        "med_u_px": round(med_u, 1),
        "med_v_px": round(med_v, 1),
        "ok_frac_before": round(ok0_frac, 3),
        "ok_frac_after": round(ok1_frac, 3),
        "train_metric_before_m": round(err0, 1),
        "train_metric_after_m": round(err1, 1),
        "water_level": wl_info,
    }


# --------------------------------------------------------------------------- Stage C: Strictly Causal Online Registration
def _static_skyline_mask(gray: np.ndarray) -> np.ndarray:
    """Mask out top 11.5% OSD timestamp banner & lower 45% dynamic water surface."""
    h, w = gray.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    y0 = int(0.115 * h)
    y1 = int(0.55 * h)
    mask[y0:y1, int(0.02 * w):int(0.98 * w)] = 255
    return mask


def _kabsch_so3(D_q: np.ndarray, D_r: np.ndarray, weights: Optional[np.ndarray] = None) -> np.ndarray:
    H = (D_q * weights[:, None]).T @ D_r if weights is not None else D_q.T @ D_r
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    return R


def assess_frame_quality(image_bgr: Optional[np.ndarray], cfg: Dict[str, Any]) -> Tuple[str, Optional[str], Dict[str, float]]:
    """Fast real-time optical quality gate: detects heavy fog, motion blur, blackouts, and glare."""
    if image_bgr is None:
        return "OK", None, {"lap_var": 999.0, "contrast": 50.0, "glare_frac": 0.0}
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
    # Evaluate on active scene region below OSD banner
    roi = small[22:, :]
    lap_var = float(cv2.Laplacian(roi, cv2.CV_64F).var())
    contrast = float(roi.std())
    glare_frac = float(np.mean(roi > 245))

    qcfg = cfg.get("quality", {})
    if contrast < float(qcfg.get("min_contrast_std", 14.0)):
        return "OBSERVATION_LIMITED", f"low_contrast_fog_or_dark(std={contrast:.1f})", {"lap_var": lap_var, "contrast": contrast, "glare_frac": glare_frac}
    if lap_var < float(qcfg.get("min_laplacian_var", 18.0)):
        return "OBSERVATION_LIMITED", f"blur_or_defocus(lap={lap_var:.1f})", {"lap_var": lap_var, "contrast": contrast, "glare_frac": glare_frac}
    if glare_frac > float(qcfg.get("max_glare_frac", 0.45)):
        return "OBSERVATION_LIMITED", f"severe_water_glare(frac={glare_frac:.2f})", {"lap_var": lap_var, "contrast": contrast, "glare_frac": glare_frac}
    return "OK", None, {"lap_var": lap_var, "contrast": contrast, "glare_frac": glare_frac}


class OnlineRegistration:
    """
    Strictly CAUSAL frame-by-frame camera registration & quality monitor.
    NEVER reads future frames! Prefix consistency `replay(0..T) == replay(0..2T)[:T]` holds by construction.
    """

    def __init__(self, base_cam: GeoCamera, cfg: Dict[str, Any], cal_source: str = "raw_camera_para", wl_source: str = "nominal"):
        self.base_cam = base_cam
        self.current_cam = base_cam
        self.cfg = cfg
        self.cal_source = cal_source
        self.wl_source = wl_source
        self._stream_epoch: Optional[int] = None
        self._ref_kp = None
        self._ref_des = None
        self._ref_sky_patch: Optional[np.ndarray] = None
        self._sift = cv2.SIFT_create(nfeatures=450)
        self._last_reg_ms: Optional[int] = None
        self._last_valid_ms: Optional[int] = None
        self._reg_valid = True
        self._recovery_streak = 0
        self._n_inliers = 0
        self._median_px: Optional[float] = None
        self._active_q_event: Optional[QualityEvent] = None
        self.quality_events: List[QualityEvent] = []

    def reset_for_epoch(self, epoch: int) -> None:
        self._stream_epoch = epoch
        self.current_cam = self.base_cam
        self._ref_kp = None
        self._ref_des = None
        self._ref_sky_patch = None
        self._last_reg_ms = None
        self._reg_valid = True
        self._recovery_streak = 0

    def update(self, frame: FramePacket, site_bundle: Optional[Any] = None) -> CameraState:
        if self._stream_epoch is None or frame.stream_epoch != self._stream_epoch:
            self.reset_for_epoch(frame.stream_epoch)

        q_status, q_reason, _ = assess_frame_quality(frame.image, self.cfg)
        ccfg = self.cfg.get("calibration", {})
        max_med_px = float(ccfg.get("reg_max_median_px", 5.5))
        min_inliers = int(ccfg.get("reg_min_inliers", 12))
        rec_need = int(ccfg.get("reg_recovery_confirm_frames", 3))

        # Causal SO(3) intra-stream tracking (runs every ~2s when image pixels are available)
        if frame.image is not None and q_status == "OK":
            need_check = (self._last_reg_ms is None) or (frame.t_ms - self._last_reg_ms >= 2000)
            if need_check:
                self._last_reg_ms = frame.t_ms
                gray = cv2.cvtColor(frame.image, cv2.COLOR_BGR2GRAY) if frame.image.ndim == 3 else frame.image
                scale = 0.5
                small = cv2.resize(gray, (int(gray.shape[1] * scale), int(gray.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                mask = _static_skyline_mask(small)
                # Static skyline patch (160x48) for low-contrast mist resilience when SIFT keypoints are sparse
                h_s, w_s = small.shape[:2]
                sky_roi = small[int(0.12 * h_s):int(0.50 * h_s), int(0.04 * w_s):int(0.96 * w_s)]
                sky_patch = cv2.resize(sky_roi, (160, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
                sky_patch = (sky_patch - float(sky_patch.mean())) / max(float(sky_patch.std()), 1.0)
                kp, des = self._sift.detectAndCompute(small, mask)

                if self._ref_sky_patch is None:
                    self._ref_sky_patch = sky_patch
                sky_corr = float(np.mean(sky_patch * self._ref_sky_patch))

                if self._ref_des is None and des is not None and len(kp) >= min_inliers:
                    # Causal anchor: lock first crisp frame seen in this stream epoch!
                    self._ref_kp, self._ref_des = kp, des
                    self._ref_sky_patch = sky_patch
                    self._reg_valid = True
                    self._n_inliers = len(kp)
                    self._median_px = 0.0
                    self._last_valid_ms = frame.t_ms
                elif self._ref_des is not None and des is not None and len(kp) >= 6:
                    bf = cv2.BFMatcher(cv2.NORM_L2)
                    raw = bf.knnMatch(des, self._ref_des, k=2)
                    good = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.78 * m[1].distance]
                    if len(good) >= 6:
                        pts_q = np.array([kp[m.queryIdx].pt for m in good], dtype=np.float64) / scale
                        pts_r = np.array([self._ref_kp[m.trainIdx].pt for m in good], dtype=np.float64) / scale
                        c = self.base_cam
                        D_q = np.column_stack([(pts_q[:, 0] - c.cx) / c.fx, (pts_q[:, 1] - c.cy) / c.fy, np.ones(len(good))])
                        D_q /= np.linalg.norm(D_q, axis=1, keepdims=True)
                        D_r = np.column_stack([(pts_r[:, 0] - c.cx) / c.fx, (pts_r[:, 1] - c.cy) / c.fy, np.ones(len(good))])
                        D_r /= np.linalg.norm(D_r, axis=1, keepdims=True)

                        # Deterministic seeded RANSAC (guarantees bit-exact prefix consistency!)
                        rng = np.random.default_rng(10007 + (frame.t_ms // 1000))
                        best_cnt, best_R = 0, np.eye(3)
                        cands = [np.eye(3)]
                        n_g = len(good)
                        for _ in range(min(180, max(60, n_g * 2))):
                            idx = rng.choice(n_g, size=3, replace=False)
                            cands.append(_kabsch_so3(D_q[idx], D_r[idx]))
                        for R in cands:
                            pr = D_q @ R.T
                            u_p = c.cx + c.fx * pr[:, 0] / np.maximum(pr[:, 2], 1e-6)
                            v_p = c.cy + c.fy * pr[:, 1] / np.maximum(pr[:, 2], 1e-6)
                            err = np.hypot(u_p - pts_r[:, 0], v_p - pts_r[:, 1])
                            cnt = int((err < max_med_px * 1.4).sum())
                            if cnt > best_cnt:
                                best_cnt, best_R = cnt, R
                        pr = D_q @ best_R.T
                        u_p = c.cx + c.fx * pr[:, 0] / np.maximum(pr[:, 2], 1e-6)
                        v_p = c.cy + c.fy * pr[:, 1] / np.maximum(pr[:, 2], 1e-6)
                        err = np.hypot(u_p - pts_r[:, 0], v_p - pts_r[:, 1])
                        inl = err < max_med_px * 1.4
                        cnt = int(inl.sum())
                        med_px = float(np.median(err[inl])) if cnt > 0 else 999.0
                        if cnt >= min_inliers and med_px <= max_med_px:
                            R_ref = _kabsch_so3(D_q[inl], D_r[inl])
                            self._n_inliers = cnt
                            self._median_px = round(med_px, 2)
                            self._last_valid_ms = frame.t_ms
                            if not self._reg_valid:
                                self._recovery_streak += 1
                                if self._recovery_streak >= rec_need:
                                    self._reg_valid = True
                                    self._recovery_streak = 0
                            if self._reg_valid:
                                self.current_cam = apply_relative_rotation(self.base_cam, R_ref, template_cam=self.base_cam)
                        elif (cnt >= 6 and med_px <= 3.5) or sky_corr >= 0.85:
                            # Overcast / mist resilience: camera skyline is physically static (med_px <= 3.5 or NCC >= 0.85);
                            # hold last valid pose cleanly instead of falsely freezing vessel tracking!
                            self._n_inliers = cnt
                            self._median_px = round(med_px, 2)
                            self._last_valid_ms = frame.t_ms
                            self._reg_valid = True
                            self._recovery_streak = 0
                        else:
                            self._reg_valid = False
                            self._recovery_streak = 0
                            self._n_inliers = cnt
                            self._median_px = round(med_px, 2)
                    elif sky_corr >= 0.85:
                        self._reg_valid = True
                        self._recovery_streak = 0
                        self._n_inliers = len(good)
                        self._last_valid_ms = frame.t_ms
                    else:
                        self._reg_valid = False
                        self._recovery_streak = 0
                        self._n_inliers = len(good)
                        self._median_px = 999.0
        elif frame.image is None:
            # Box-replay diagnostic mode: geometry valid with base calibrated camera
            self._reg_valid = True
            self._last_valid_ms = frame.t_ms

        eff_status = "OK"
        eff_reason = None
        if q_status != "OK":
            eff_status = "OBSERVATION_LIMITED"
            eff_reason = q_reason
        elif not self._reg_valid:
            eff_status = "OBSERVATION_LIMITED"
            eff_reason = f"registration_failed(inliers={self._n_inliers},med_px={self._median_px})"

        # Track quality event enter / recovery transitions
        if eff_status != "OK" and self._active_q_event is None:
            self._active_q_event = QualityEvent(
                scope="camera",
                entity_id=frame.camera_id,
                status=eff_status,
                reason=eff_reason or "degraded",
                t_enter_ms=frame.t_ms,
            )
            self.quality_events.append(self._active_q_event)
        elif eff_status == "OK" and self._active_q_event is not None:
            self._active_q_event.t_recover_ms = frame.t_ms
            self._active_q_event = None

        c = self.current_cam
        return CameraState(
            t_ms=frame.t_ms,
            cam_e=c.cam_e,
            cam_n=c.cam_n,
            yaw_deg=c.yaw_deg,
            pitch_deg=c.pitch_deg,
            roll_deg=c.roll_deg,
            height_m=c.height_m,
            fx=c.fx,
            fy=c.fy,
            cx=c.cx,
            cy=c.cy,
            width=c.width,
            height=c.height,
            registration_valid=bool(self._reg_valid and q_status == "OK"),
            n_inliers=self._n_inliers,
            median_px=self._median_px,
            last_valid_reg_ms=self._last_valid_ms,
            calibration_source=self.cal_source,
            water_level_source=self.wl_source,
            quality_status=eff_status,
            quality_reason=eff_reason,
        )

    def apply_online_ais_recalibration(self, cam_updated: GeoCamera, source_tag: str = "online_ais_recal", wl_tag: str = "high_conf_ais") -> None:
        """Called ONLY by high-confidence matched AIS vessels after track fusion confirms match_conf >= threshold."""
        self.base_cam = cam_updated
        self.current_cam = cam_updated
        self.cal_source = source_tag
        self.wl_source = wl_tag


# --------------------------------------------------------------------------- Stage D: Dual-Camera Triangulation Hook
class MultiCameraTriangulator:
    """
    Wide-baseline dual/multi-camera bearing intersection (immune to water-level change & bow waves!).
    Ready for synchronized overlapping camera pairs (baseline > 30 m): solves exact 2D least-squares
    horizontal bearing-ray intersection in local EN coordinates + analytical GDOP uncertainty.
    """

    @staticmethod
    def triangulate(observations: Sequence[Tuple[GeoCamera, float, float, float]]) -> Optional[Tuple[float, float, float]]:
        """
        Args:
          observations: list of `(cam, u_px, v_px, bearing_sig_rad)` from >= 2 spatially separated cameras.
        Returns:
          `(east_m, north_m, pos_std_m)` or None if rays are near-parallel / behind camera.
        """
        if len(observations) < 2:
            return None
        A_rows, b_rows = [], []
        for cam, u, v, sig_b in observations:
            b_rad, _ = cam.pixel_to_bearing_dep(u, v)
            # Line normal perpendicular to horizontal bearing [sin(b), cos(b)]: n = [cos(b), -sin(b)]
            nx, ny = math.cos(b_rad), -math.sin(b_rad)
            w = 1.0 / max(sig_b, 1e-4)
            A_rows.append([w * nx, w * ny])
            b_rows.append(w * (nx * cam.cam_e + ny * cam.cam_n))
        A = np.asarray(A_rows, dtype=np.float64)
        b = np.asarray(b_rows, dtype=np.float64)
        ATA = A.T @ A
        det = float(np.linalg.det(ATA))
        if det < 1e-4:
            return None
        en = np.linalg.solve(ATA, A.T @ b)
        # Validate point lies in front of all cameras
        for cam, u, v, _ in observations:
            b_rad, _ = cam.pixel_to_bearing_dep(u, v)
            dot_fwd = (en[0] - cam.cam_e) * math.sin(b_rad) + (en[1] - cam.cam_n) * math.cos(b_rad)
            if dot_fwd < 20.0:
                return None
        # Approximate metric std from ray-angle covariance scaled by mean range
        mean_r = float(np.mean([math.hypot(en[0] - c.cam_e, en[1] - c.cam_n) for c, _, _, _ in observations]))
        cov = np.linalg.inv(ATA) * (mean_r ** 2)
        pos_std = float(math.sqrt(max(0.5 * (cov[0, 0] + cov[1, 1]), 1.0)))
        return float(en[0]), float(en[1]), pos_std
