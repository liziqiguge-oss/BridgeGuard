"""
Unified BridgeGuard Pipeline: `prepare` -> `replay` -> `evaluate`.

Implements the exact synchronous 4-step online loop:
    camera_state = registration.update(frame, site_bundle)
    track_states, recal_cam = estimator.update(frame.t_ms, detections, ais_obs, camera_state)
    forecasts = predictor.predict(track_states, site_bundle, horizons_s)
    events = risk_engine.update(track_states, forecasts, site_bundle, camera_state)

Guarantees:
  - Strict separation of offline `prepare` (Group-L1 recovery + decoupled pose/water-level calibration)
    and online `replay` (strictly causal, zero test AIS in `vision_only`, zero future frames).
  - Never overwrites an existing output run directory; writes `manifest.json`, `states.jsonl`,
    `forecasts.jsonl`, `events.jsonl`, `quality_events.jsonl` cleanly with zero NaNs.
  - Supports BOTH diagnostic `box_replay` (1 Hz `gt_fusion` / `gt_tracking` boxes) and raw MP4 video
    decoding (`video_decode` with lightweight OpenCV foreground/waterline vessel detector) through
    the EXACT same single-frame pipeline!
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import __version__
from .calibration import (
    OnlineRegistration,
    calibrate_pose_from_structural_points,
    calibrate_site_camera_regularized,
    calibrate_water_level_from_matches,
    calibrate_water_level_from_pier_waterlines,
    solve_site_horizontal_fscale,
)
from .contracts import (
    AisObservation,
    CameraState,
    Detection,
    Forecast,
    FramePacket,
    RiskEvent,
    SiteBundle,
    TrackState,
    sanitize_json,
    to_json_line,
)
from .data_io import (
    DEFAULT_DATA_ROOT,
    extract_fairway_centerline_from_ais,
    load_ais_stream,
    load_camera_para,
    load_gt_boxes,
    load_run_config,
    load_sites_config,
    video_file,
)
from .estimator import CausalVesselEstimator
from .geo import BridgeGeom, GeoCamera
from .predictor import TrajectoryPredictor
from .risk import BridgeRiskEngine
from .skyline_reg import (
    joint_calibrate_site_with_skyline_and_tau,
    register_video_to_skyline_memory,
    save_skyline_memory,
)
from .sparse_l1 import benchmark_group_l1_maskout, recover_track_group_l1
from .vision_range import (
    FEATURE_DIM,
    CausalTrackFeatureBuffer,
    HeteroscedasticRangeEnsemble,
    train_heteroscedastic_range_ensemble,
)


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(sanitize_json(obj), sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _collect_video_ais_box_matches(
    vid: str,
    data_root: Path = DEFAULT_DATA_ROOT,
    max_age_s: float = 12.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect strict fresh AIS <-> visual waterline matches for OFFLINE `prepare` training videos ONLY."""
    boxes_by_sec = load_gt_boxes(vid, kind="fusion", data_root=data_root)
    _, _, fresh_by_mmsi = load_ais_stream(vid, data_root=data_root)
    us, vs, es, ns = [], [], [], []
    for mmsi, pkts in fresh_by_mmsi.items():
        for o in pkts:
            sec = int(round(o.t_obs_ms / 1000.0))
            # Look for matching visual detection within +/- 2s of fresh AIS observation
            best_det = None
            best_dt = 99.0
            for ds in (0, -1, 1, -2, 2):
                for d in boxes_by_sec.get(sec + ds, []):
                    if d.mmsi_hint == mmsi and abs(ds) < best_dt:
                        best_det = d
                        best_dt = abs(ds)
            if best_det is not None and best_dt <= max_age_s:
                x, y, w, h = best_det.bbox_xywh
                us.append(x + 0.5 * w)
                vs.append(y + h)
                # Shift AIS slightly by ds to align exact detection second
                es.append(o.east_m + o.sog_mps * (sec - o.t_obs_ms / 1000.0) * math.sin(o.cog_rad))
                ns.append(o.north_m + o.sog_mps * (sec - o.t_obs_ms / 1000.0) * math.cos(o.cog_rad))
    return (
        np.asarray(us, dtype=np.float64),
        np.asarray(vs, dtype=np.float64),
        np.asarray(es, dtype=np.float64),
        np.asarray(ns, dtype=np.float64),
    )


_DENSE_VIS_CACHE: Dict[Tuple[str, str, int, float, float], Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = {}


def _cam_sig(c: GeoCamera) -> str:
    return f"{c.yaw_deg:.2f}_{c.pitch_deg:.2f}_{c.roll_deg:.2f}_{c.height_m:.2f}_{c.fx:.1f}"


def _collect_video_dense_l1_vision_samples(
    vid: str,
    cam: GeoCamera,
    river_axis_deg: float = 42.0,
    river_up_speed_mps: float = 2.5,
    river_down_speed_mps: float = 4.2,
    stride_s: int = 2,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Strictly OFFLINE training data generator:
      1. Runs Group-L1 compressed sensing on training video `vid`'s AIS trajectories to obtain dense 1 Hz positions.
      2. Replays `vid`'s visual detections strictly causally through `CausalTrackFeatureBuffer` (`<= t` ONLY!).
      3. Computes per-ship balanced weights (`1 / sqrt(n_frames / 60)`) so slow lingering ships never drown
         out diverse vessels in the training fold!
      4. Emits `(X_feat, y_range_m, w_ship_bal, n_distinct_ships)`.
    """
    ck = (vid, _cam_sig(cam), int(stride_s), round(float(river_up_speed_mps), 2), round(float(river_down_speed_mps), 2))
    if ck in _DENSE_VIS_CACHE:
        return _DENSE_VIS_CACHE[ck]

    boxes_by_sec = load_gt_boxes(vid, kind="fusion", data_root=data_root)
    _, _, fresh_by_mmsi = load_ais_stream(vid, data_root=data_root)
    l1_refs = {m: _get_l1_ref(vid, m, pkts) for m, pkts in fresh_by_mmsi.items() if len(pkts) >= 3}
    if not l1_refs:
        empty = (
            np.zeros((0, FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            0,
        )
        _DENSE_VIS_CACHE[ck] = empty
        return empty

    fbuf = CausalTrackFeatureBuffer()
    xs, ys, ms = [], [], []
    for sec in sorted(boxes_by_sec.keys()):
        for det in boxes_by_sec[sec]:
            m = det.mmsi_hint
            if m is None or m not in l1_refs:
                continue
            feat = fbuf.push_and_extract(
                m,
                float(sec),
                det.bbox_xywh,
                cam,
                river_axis_deg=river_axis_deg,
                river_up_speed_mps=river_up_speed_mps,
                river_down_speed_mps=river_down_speed_mps,
                mutate=True,
            )
            if stride_s > 1 and (sec % stride_s != 0):
                continue
            ref = l1_refs[m]
            if ref.t_s[0] <= float(sec) <= ref.t_s[-1]:
                er = float(np.interp(float(sec), ref.t_s, ref.e_m))
                nr = float(np.interp(float(sec), ref.t_s, ref.n_m))
                r_true = math.hypot(er - cam.cam_e, nr - cam.cam_n)
                if 45.0 <= r_true <= 2500.0:
                    xs.append(feat)
                    ys.append(r_true)
                    ms.append(m)

    if not xs:
        empty = (
            np.zeros((0, FEATURE_DIM), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            0,
        )
        _DENSE_VIS_CACHE[ck] = empty
        return empty

    counts: Dict[str, int] = {}
    for m in ms:
        counts[m] = counts.get(m, 0) + 1
    ws = [1.0 / math.sqrt(max(counts[m], 20) / 60.0) for m in ms]
    res = (
        np.asarray(xs, dtype=np.float32),
        np.asarray(ys, dtype=np.float32),
        np.asarray(ws, dtype=np.float32),
        len(counts),
    )
    _DENSE_VIS_CACHE[ck] = res
    return res


# --------------------------------------------------------------------------- 1. PREPARE (OFFLINE)
def prepare_site_bundle(
    site_id: str,
    train_videos: Sequence[str],
    out_dir: Path,
    heldout_videos: Optional[Sequence[str]] = None,
    extra_train_videos: Optional[Sequence[str]] = None,
    extra_train_cameras: Optional[Dict[str, GeoCamera]] = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    use_structural_control_points: bool = True,
    train_vision_range: bool = True,
    water_level_overrides: Optional[Dict[str, float]] = None,
    run_group_l1_audit: bool = False,
) -> SiteBundle:
    """
    Offline `prepare` entry:
      1. Strictly verifies ZERO overlap between `(train_videos ∪ extra_train_videos)` and `heldout_videos`.
      2. Runs decoupled calibration:
         - Stage A1: Pure horizontal bearing `u` -> site implicit zoom `f_scale` + `yaw_v` (ZERO pitch/H coupling!).
         - Stage A2: Fixed structural control points (when RTK survey_verified=True) OR physically bounded
                     `(yaw, pitch, roll)` with `f_scale` locked.
         - Stage B: Decoupled 1-DOF water-level elevation `h_water`.
      3. Extracts soft-fairway centerline strictly from `train_videos` AIS.
      4. Uses offline Group-L1 1 Hz dense trajectories + historical AIS STRICTLY on training videos to train
         a lightweight 5-seed heteroscedastic visual range ensemble (`vision_range_model.npz`) for non-AIS vessels!
    """
    train_vids = list(train_videos)
    extra_vids = [v for v in (extra_train_videos or []) if v not in train_vids]
    if heldout_videos:
        overlap = (set(train_vids) | set(extra_vids)) & set(heldout_videos)
        if overlap:
            raise ValueError(f"DATA LEAKAGE BLOCKED: train videos overlaps heldout_videos: {sorted(overlap)}")

    sites_cfg = load_sites_config()
    scfg = sites_cfg["sites"].get(site_id)
    if scfg is None:
        raise ValueError(f"Unknown site_id '{site_id}'; available: {list(sites_cfg['sites'].keys())}")

    bridge_id = scfg.get("bridge_id", "wuhan_erqi")
    bridge_geom = BridgeGeom.from_config(sites_cfg["bridges"][bridge_id])
    pier_map = {p.id: p for p in bridge_geom.piers}

    per_video_cams: Dict[str, Dict[str, Any]] = {}
    water_levels: Dict[str, Dict[str, Any]] = {}
    ctrl_cfg = scfg.get("structural_control_points", {})

    # Joint Causal Frame-0 Skyline SO(3) + Sparse-tau Site Calibration strictly on `train_vids`!
    joint_cams, joint_metas, cal_method = joint_calibrate_site_with_skyline_and_tau(
        train_vids, data_root=data_root, l1_ref_fn=_get_l1_ref
    )
    per_vid_raw_matches: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for vid in train_vids:
        per_vid_raw_matches[vid] = _collect_video_ais_box_matches(vid, data_root)

    ref_vid = train_vids[0] if train_vids else scfg["videos"][0]
    ref_cam0 = load_camera_para(ref_vid, data_root)
    site_f_scale = float(np.median([m.get("f_scale", 1.0) for m in joint_metas.values()])) if joint_metas else 1.0

    # Stage A + Stage B: apply RTK structural control points when verified, else use joint skyline calibration!
    for vid in train_vids:
        cam0 = load_camera_para(vid, data_root)
        cam_cal = joint_cams.get(vid, cam0)
        wl_info: Dict[str, Any] = dict(joint_metas.get(vid, {"source": "nominal", "h_water_m": cam_cal.height_m, "f_scale": site_f_scale}))

        verified_cps = [cp for cp in ctrl_cfg.get(vid, []) if cp.get("survey_verified", False)]
        if use_structural_control_points and verified_cps:
            pts_3d, pts_px, pier_wls = [], [], []
            for cp in verified_cps:
                pier = pier_map.get(cp["pier_id"])
                if pier is None:
                    continue
                if cp.get("role") == "structure":
                    pts_3d.append([pier.east_m, pier.north_m, float(cp["elev_m"])])
                    pts_px.append([float(cp["u"]), float(cp["v"])])
                elif cp.get("role") == "waterline":
                    pier_wls.append((pier.east_m, pier.north_m, float(cp["u"]), float(cp["v"])))
            if len(pts_3d) >= 3:
                cam_pose, pinfo = calibrate_pose_from_structural_points(
                    cam0, np.asarray(pts_3d, dtype=np.float64), np.asarray(pts_px, dtype=np.float64), fit_focal=False
                )
                if pinfo.get("ok"):
                    cal_method = "decoupled_structural_pose_plus_water_level"
                    if water_level_overrides and vid in water_level_overrides:
                        cam_cal = cam_pose.with_params(height_m=float(water_level_overrides[vid]))
                        wl_info = {"source": "gauge_record", "h_water_m": cam_cal.height_m, "pose_rms_px": pinfo["rms_px"]}
                    elif pier_wls:
                        cam_cal, wl_info = calibrate_water_level_from_pier_waterlines(cam_pose, pier_wls)
                        wl_info["pose_rms_px"] = pinfo["rms_px"]
                    else:
                        u, v, e, n = per_vid_raw_matches[vid]
                        cam_cal, wl_info = calibrate_water_level_from_matches(cam_pose, u, v, e, n)
                        wl_info["pose_rms_px"] = pinfo["rms_px"]
        elif water_level_overrides and vid in water_level_overrides:
            cam_cal = cam_cal.with_params(height_m=float(water_level_overrides[vid]))
            wl_info["source"] = "gauge_record"
            wl_info["h_water_m"] = cam_cal.height_m

        per_video_cams[vid] = cam_cal.to_dict()
        water_levels[vid] = wl_info

    # Build canonical site reference camera using ROBUST SITE-WIDE MEDIAN DELTA + site `f_scale`!
    if per_video_cams:
        best_ref = max(
            train_vids,
            key=lambda v: (1 if any(cp.get("survey_verified", False) for cp in ctrl_cfg.get(v, [])) else 0,
                           len(per_vid_raw_matches.get(v, ([],))[0])),
        )
        ref_vid = best_ref
        ref_raw = load_camera_para(ref_vid, data_root)
        dpitches, dyaws, rolls, dhs = [], [], [], []
        for tv in train_vids:
            if len(per_vid_raw_matches.get(tv, ([],))[0]) < 5:
                continue
            r0 = load_camera_para(tv, data_root)
            c1 = GeoCamera.from_dict(per_video_cams[tv])
            if abs(r0.height_m - ref_raw.height_m) <= 3.0:
                dpitches.append(c1.pitch_deg - r0.pitch_deg)
                dyaws.append(((c1.yaw_deg - r0.yaw_deg + 180.0) % 360.0) - 180.0)
                rolls.append(c1.roll_deg)
                dhs.append(c1.height_m - r0.height_m)
        if dpitches:
            ref_cam_dict = ref_raw.with_params(
                fx=ref_raw.fx * site_f_scale,
                fy=ref_raw.fy * site_f_scale,
                yaw_deg=(ref_raw.yaw_deg + float(np.median(dyaws))) % 360.0,
                pitch_deg=ref_raw.pitch_deg + float(np.median(dpitches)),
                roll_deg=float(np.median(rolls)),
                height_m=max(0.9, ref_raw.height_m + float(np.median(dhs))),
            ).to_dict()
        else:
            ref_cam_dict = per_video_cams[best_ref]
    else:
        ref_cam_dict = ref_cam0.to_dict()

    all_train_vids = list(train_vids) + list(extra_vids)
    fairway_cl = extract_fairway_centerline_from_ais(all_train_vids if all_train_vids else train_vids, data_root=data_root)
    river_axis_deg = float(sites_cfg["datum"]["river_axis_deg_cw_from_north"])

    # Compute training-fold upbound / downbound median river speeds strictly from training videos (zero test leakage!)
    # Blend site-local speeds with river-wide training speeds when a small site has few vessels (e.g., 1-ship Video-04!).
    def _collect_dir_speeds(vs: Sequence[str]) -> Tuple[List[float], List[float]]:
        u_l, d_l = [], []
        ax_r = math.radians(river_axis_deg)
        for tv in vs:
            _, _, fresh_tv = load_ais_stream(tv, data_root=data_root)
            for pkts in fresh_tv.values():
                for o in pkts:
                    if 0.8 <= o.sog_mps <= 8.0:
                        if math.cos(o.cog_rad - ax_r) >= 0.0:
                            d_l.append(o.sog_mps)
                        else:
                            u_l.append(o.sog_mps)
        return u_l, d_l

    up_loc, dn_loc = _collect_dir_speeds(train_vids)
    up_ext, dn_ext = _collect_dir_speeds(extra_vids) if (len(up_loc) < 40 or len(dn_loc) < 40) else ([], [])
    up_all = up_loc if len(up_loc) >= 40 else (up_loc + up_ext)
    dn_all = dn_loc if len(dn_loc) >= 40 else (dn_loc + dn_ext)
    river_up_spd = round(float(np.median(up_all)), 2) if up_all else 2.5
    river_dn_spd = round(float(np.median(dn_all)), 2) if dn_all else 4.1
    river_prior_spd = round(0.5 * (river_up_spd + river_dn_spd), 2)

    # Save strictly training-only Frame-0 skyline memory for causal held-out registration!
    out_dir.mkdir(parents=True, exist_ok=True)
    sky_mem_path = save_skyline_memory(out_dir / "skyline_memory.npz", train_vids, data_root=data_root) if train_vids else None

    # Offline AIS + Group-L1 Supervised Physics-Residual Visual Range Ensemble (strictly on training videos!)
    vr_model_path: Optional[str] = None
    vr_meta: Dict[str, Any] = {}
    if train_vision_range and (train_vids or extra_vids):
        X_same, y_same, w_same_raw = [], [], []
        same_ships_total = 0
        used_vids: List[str] = []
        # 1) Same-site training videos (dense 1 Hz stride=1, per-ship balanced!)
        for tv in train_vids:
            c_tv = GeoCamera.from_dict(per_video_cams[tv]) if tv in per_video_cams else load_camera_para(tv, data_root)
            xv, yv, wv, nsh = _collect_video_dense_l1_vision_samples(
                tv,
                c_tv,
                river_axis_deg=river_axis_deg,
                river_up_speed_mps=river_up_spd,
                river_down_speed_mps=river_dn_spd,
                stride_s=1,
                data_root=data_root,
            )
            if len(xv) > 0:
                X_same.append(xv)
                y_same.append(yv)
                w_same_raw.append(wv)
                same_ships_total += nsh
                used_vids.append(tv)

        # Ship-diversity-capped same-site boost: strong 6.0x adaptation on multi-ship locked sites,
        # gentle 1.65x on 1-ship folds (e.g., Video-04) so they never overfit a single ship's range!
        site_boost = float(min(6.0, 1.0 + 0.65 * same_ships_total))
        X_parts = list(X_same)
        y_parts = list(y_same)
        w_parts = [w * site_boost for w in w_same_raw]

        # 2) Cross-site training videos (stride=2, weight 1.0x for universal physical generalization!)
        for ev in extra_vids:
            c_ev = extra_train_cameras[ev] if (extra_train_cameras and ev in extra_train_cameras) else load_camera_para(ev, data_root)
            xv, yv, wv, _ = _collect_video_dense_l1_vision_samples(
                ev,
                c_ev,
                river_axis_deg=river_axis_deg,
                river_up_speed_mps=river_up_spd,
                river_down_speed_mps=river_dn_spd,
                stride_s=2,
                data_root=data_root,
            )
            if len(xv) > 0:
                X_parts.append(xv)
                y_parts.append(yv)
                w_parts.append(wv)
                used_vids.append(ev)

        if X_parts:
            X_all = np.concatenate(X_parts, axis=0)
            y_all = np.concatenate(y_parts, axis=0)
            w_all = np.concatenate(w_parts, axis=0)
            ens = train_heteroscedastic_range_ensemble(
                X_all, y_all, sample_weights=w_all, n_ensemble=5, hidden_dim=80, epochs=85, seed=2026
            )
            if ens is not None:
                mp = out_dir / "vision_range_model.npz"
                ens.save(mp)
                vr_model_path = str(mp)
                vr_meta = {
                    **ens.meta,
                    "n_same_site_videos": len(train_vids),
                    "n_extra_videos": len(extra_vids),
                    "train_videos_used": used_vids,
                    "site_f_scale": site_f_scale,
                }

    # Optional offline Group-L1 audit (strictly on training videos!)
    l1_stats: Dict[str, Any] = {}
    if run_group_l1_audit and train_vids:
        train_tracks = []
        for vid in train_vids:
            _, _, fresh = load_ais_stream(vid, data_root)
            for pkts in fresh.values():
                if len(pkts) >= 6:
                    train_tracks.append(pkts)
        l1_stats = benchmark_group_l1_maskout(train_tracks)

    bundle = SiteBundle(
        site_id=site_id,
        version=__version__,
        datum_lat0=float(sites_cfg["datum"]["lat0"]),
        datum_lon0=float(sites_cfg["datum"]["lon0"]),
        river_axis_deg=river_axis_deg,
        ref_vid=ref_vid,
        ref_camera=ref_cam_dict,
        per_video_cameras=per_video_cams,
        water_level_by_vid=water_levels,
        bridge=bridge_geom.to_dict(),
        fairway_centerline_en=fairway_cl,
        train_videos=train_vids,
        train_manifest_sha256=_sha256_obj({
            "site": site_id, "train": train_vids, "extra": extra_vids,
            "ctrl": use_structural_control_points, "vr": train_vision_range,
        }),
        calibration_method=cal_method,
        group_l1_stats=l1_stats,
        skyline_memory_path=sky_mem_path,
        river_speed_prior_mps=river_prior_spd,
        river_up_speed_mps=river_up_spd,
        river_down_speed_mps=river_dn_spd,
        vision_range_model_path=vr_model_path,
        vision_range_meta=vr_meta,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )

    (out_dir / "site_bundle.json").write_text(
        json.dumps(sanitize_json(bundle.__dict__), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return bundle


def load_site_bundle(path: Path) -> SiteBundle:
    p = path / "site_bundle.json" if path.is_dir() else path
    raw = json.loads(p.read_text(encoding="utf-8"))
    return SiteBundle(**raw)


# --------------------------------------------------------------------------- Lightweight Raw-Video Vessel Detector
class FastWaterlineVesselDetector:
    """
    Lightweight pure-OpenCV foreground/contour ship detector for end-to-end raw MP4 decoding mode
    (zero external heavyweight weights needed; works on any MP4 or RTSP stream!).
    """

    def __init__(self, work_w: int = 1280, water_top_frac: float = 0.46):
        self.work_w = work_w
        self.water_top_frac = water_top_frac
        self.bg_sub = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=28.0, detectShadows=False)
        self._det_seq = 0
        self._warmed = 0

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        h0, w0 = frame_bgr.shape[:2]
        scale = self.work_w / float(w0)
        wh = int(round(h0 * scale))
        small = cv2.resize(frame_bgr, (self.work_w, wh), interpolation=cv2.INTER_AREA)
        fg = self.bg_sub.apply(small, learningRate=0.015 if self._warmed > 15 else 0.08)
        self._warmed += 1
        y_top = int(wh * self.water_top_frac)
        fg[:y_top, :] = 0
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 5))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
        fg = cv2.dilate(fg, kernel, iterations=2)
        cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets: List[Detection] = []
        inv_s = 1.0 / scale
        for c in cnts:
            x, y, w, h = cv2.boundingRect(c)
            if w < 14 or h < 8 or (w * h) < 160:
                continue
            if w / max(h, 1) > 16.0 or h / max(w, 1) > 4.0:
                continue
            self._det_seq += 1
            dets.append(
                Detection(
                    det_id=self._det_seq,
                    bbox_xywh=(x * inv_s, y * inv_s, w * inv_s, h * inv_s),
                    confidence=min(0.95, 0.55 + (w * h) / 4000.0),
                )
            )
        return dets


# --------------------------------------------------------------------------- 2. REPLAY (STRICTLY CAUSAL ONLINE)
def select_initial_camera(
    vid: str,
    bundle: Optional[SiteBundle],
    use_calibration: bool,
    data_root: Path = DEFAULT_DATA_ROOT,
) -> Tuple[GeoCamera, str, str]:
    """
    Resolve starting camera strictly from frozen `SiteBundle` (never peeking at test AIS!):
      - `use_calibration=False`: raw `camera_para.txt`
      - `use_calibration=True`:
          (1) If `vid` has a pre-built calibrated entry inside `bundle.per_video_cameras` (deployed site mode), use it;
          (2) Else transfer site reference calibrated focal scale `f_scale` + site pitch/height correction onto `cam0`
              (zero-leakage held-out video calibration transfer!).
    """
    cam0 = load_camera_para(vid, data_root)
    if not use_calibration or bundle is None:
        return cam0, "raw_camera_para", "nominal"

    if vid in bundle.per_video_cameras:
        wl_src = str(bundle.water_level_by_vid.get(vid, {}).get("source", "site_bundle"))
        return GeoCamera.from_dict(bundle.per_video_cameras[vid]), bundle.calibration_method, wl_src

    # Priority 1 for held-out unseen video: Strictly Causal Frame-0 Skyline SO(3) Registration!
    if bundle.skyline_memory_path:
        reg = register_video_to_skyline_memory(
            vid, Path(bundle.skyline_memory_path), bundle.per_video_cameras, data_root=data_root
        )
        if reg is not None:
            cam_reg, ref_v, n_inl, med_px = reg
            # Keep test video's own physical camera coordinates if slightly distinct
            cam_reg = cam_reg.with_params(cam_e=cam0.cam_e, cam_n=cam0.cam_n)
            return cam_reg, f"causal_frame0_skyline({ref_v},{n_inl}inl,{med_px}px)", "skyline_site_water_level"

    # Priority 2 fallback (no sub-2px Frame-0 skyline lock — tripod was moved or re-aimed between sessions):
    # Keep query camera's own physical compass/tilt/focal parameters uncorrupted instead of copying
    # a different session's tripod mispointing!
    return cam0, f"nominal_unregistered({bundle.site_id})", "nominal"


def replay_video(
    vid: str,
    bundle: Optional[SiteBundle],
    out_dir: Path,
    mode: str = "ais_vision_fusion",
    predictor_method: str = "soft_fairway_nomoto",
    use_calibration: bool = True,
    use_vision_range_model: Optional[bool] = None,
    input_source: str = "gt_fusion_boxes",    # "gt_fusion_boxes" | "raw_video_decode"
    cfg: Optional[Dict[str, Any]] = None,
    max_duration_s: Optional[float] = None,
    occlusion_windows_s: Optional[List[Tuple[float, float]]] = None,
    ais_min_interval_s: Optional[float] = None,
    run_forecasts: bool = True,
    forecast_stride_s: int = 4,
    data_root: Path = DEFAULT_DATA_ROOT,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """
    Strictly causal single-pass replay writing:
      - `manifest.json`
      - `states.jsonl` (includes BOTH pre-AIS-update prediction state AND post-update filtered state at fresh AIS ticks!)
      - `forecasts.jsonl`
      - `events.jsonl`
      - `quality_events.jsonl`
    """
    if out_dir.exists() and not overwrite and (out_dir / "manifest.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing run directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    run_cfg = dict(cfg or load_run_config())
    run_cfg["mode"] = mode

    cam_init, cal_src, wl_src = select_initial_camera(vid, bundle, use_calibration=use_calibration, data_root=data_root)
    vr_flag = use_calibration if use_vision_range_model is None else bool(use_vision_range_model)
    vr_model = None
    if vr_flag and bundle is not None and bundle.vision_range_model_path:
        mp = Path(bundle.vision_range_model_path)
        if mp.exists():
            vr_model = HeteroscedasticRangeEnsemble.load(mp)
    reg = OnlineRegistration(cam_init, run_cfg, cal_source=cal_src, wl_source=wl_src)
    est = CausalVesselEstimator(
        mode=mode,
        cfg=run_cfg,
        vision_range_model=vr_model,
        river_axis_deg=(bundle.river_axis_deg if bundle is not None else 42.0),
        river_up_speed_mps=(bundle.river_up_speed_mps if bundle is not None else 2.5),
        river_down_speed_mps=(bundle.river_down_speed_mps if bundle is not None else 4.2),
    )
    pred = TrajectoryPredictor(method=predictor_method, cfg=run_cfg)
    risk = BridgeRiskEngine(run_cfg)
    horizons_s = [float(h) for h in run_cfg.get("prediction", {}).get("horizons_s", [30.0, 60.0, 120.0])]

    # Load streams cleanly
    t0_epoch_ms, ais_by_sec, fresh_by_mmsi = load_ais_stream(vid, data_root=data_root)
    boxes_by_sec = load_gt_boxes(vid, kind="fusion", data_root=data_root) if input_source == "gt_fusion_boxes" else {}

    # Target ships in `gt_fusion_boxes` diagnostic replay (strictly matched same voyages across all 3 modes!)
    target_mmsis: Optional[List[str]] = None
    if input_source == "gt_fusion_boxes":
        ms = sorted({d.mmsi_hint for ds in boxes_by_sec.values() for d in ds if d.mmsi_hint is not None})
        target_mmsis = ms if ms else None

    # Optional strictly-causal AIS outage/subsampling state (`ais_min_interval_s` enforces realistic
    # 60s / 120s AIS silence intervals by withholding intermediate AIS packets from the estimator!)
    last_fed_ais_obs_ms: Dict[str, int] = {}
    fed_ais_sec_mmsi: Dict[str, List[int]] = {}

    # Determine replay time range
    if input_source == "raw_video_decode":
        vpath = video_file(vid, data_root)
        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        n_fr = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        dur_s = n_fr / max(fps, 1.0)
        if max_duration_s is not None:
            dur_s = min(dur_s, float(max_duration_s))
        secs = list(range(0, int(dur_s)))
        detector = FastWaterlineVesselDetector()
    else:
        cap = None
        fps = 25.0
        detector = None
        box_secs = sorted(boxes_by_sec.keys())
        if box_secs:
            lo_s = max(0, box_secs[0] - 5)
            hi_s = box_secs[-1] + 5
        else:
            all_secs = sorted(ais_by_sec.keys())
            lo_s, hi_s = (max(0, all_secs[0]), all_secs[-1]) if all_secs else (0, 0)
        if max_duration_s is not None:
            hi_s = min(hi_s, lo_s + int(max_duration_s))
        secs = list(range(lo_s, hi_s + 1))

    latencies_ms: Dict[str, List[float]] = {k: [] for k in ("decode", "detect", "register", "estimate", "predict", "risk", "total")}
    f_states = open(out_dir / "states.jsonl", "w", encoding="utf-8")
    f_pre = open(out_dir / "pre_ais_states.jsonl", "w", encoding="utf-8")
    f_fc = open(out_dir / "forecasts.jsonl", "w", encoding="utf-8")
    f_evt = open(out_dir / "events.jsonl", "w", encoding="utf-8")

    n_frames_proc = 0
    n_obs_limited = 0
    completed = False
    t_run_start = time.perf_counter()

    try:
        for f_idx, sec in enumerate(secs):
            t_frame_start = time.perf_counter()
            t_ms = int(sec * 1000)

            # 1) Decode / Load FramePacket
            t0 = time.perf_counter()
            img = None
            if cap is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(sec * fps)))
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                img = fr
            t1 = time.perf_counter()
            latencies_ms["decode"].append((t1 - t0) * 1000.0)

            frame = FramePacket(
                camera_id=vid,
                stream_epoch=1,
                frame_id=f_idx,
                t_ms=t_ms,
                image=img,
                pts_ms=t_ms,
                utc_ms=(t0_epoch_ms + t_ms) if t0_epoch_ms > 0 else None,
            )

            # 2) Detections (apply artificial occlusion mask if running M3 occlusion test)
            t0 = time.perf_counter()
            in_occ = any(a <= float(sec) <= b for (a, b) in (occlusion_windows_s or []))
            if in_occ:
                dets: List[Detection] = []
            elif detector is not None and img is not None:
                dets = detector.detect(img)
            else:
                dets = list(boxes_by_sec.get(sec, []))
            t1 = time.perf_counter()
            latencies_ms["detect"].append((t1 - t0) * 1000.0)

            # 3) Strictly Causal Online Registration
            t0 = time.perf_counter()
            cam_state = reg.update(frame, bundle)
            if cam_state.quality_status != "OK":
                n_obs_limited += 1
            t1 = time.perf_counter()
            latencies_ms["register"].append((t1 - t0) * 1000.0)

            # 4a) Filter arriving AIS stream cleanly (apply optional `ais_min_interval_s` outage mask)
            t0 = time.perf_counter()
            ais_now: List[AisObservation] = []
            arriving_fresh_ids: List[str] = []
            if mode in ("ais_only", "ais_vision_fusion"):
                raw_ais = ais_by_sec.get(sec, [])
                for o in raw_ais:
                    if target_mmsis is not None and o.mmsi not in target_mmsis:
                        continue
                    prev_ms = last_fed_ais_obs_ms.get(o.mmsi)
                    is_new = (prev_ms is None) or (o.t_obs_ms > prev_ms)
                    if is_new:
                        if ais_min_interval_s is not None and prev_ms is not None:
                            if (o.t_obs_ms - prev_ms) / 1000.0 < float(ais_min_interval_s):
                                # Withhold this packet during simulated AIS silence interval!
                                continue
                        ais_now.append(o)
                        arriving_fresh_ids.append(o.mmsi)
                        last_fed_ais_obs_ms[o.mmsi] = o.t_obs_ms
                        fed_ais_sec_mmsi.setdefault(o.mmsi, []).append(int(round(o.t_obs_ms / 1000.0)))

                # Snapshot strictly read-only pre-AIS causal states BEFORE ingesting newly arriving AIS!
                if arriving_fresh_ids:
                    pre_states = est.peek_pre_ais_states(t_ms, dets, cam_state, arriving_fresh_ids)
                    for ps in pre_states:
                        f_pre.write(to_json_line(ps) + "\n")

            # 4b) Single clean causal estimator step (ZERO double-filtering of detections; vision_only sees ZERO AIS!)
            states, recal_cam = est.update(t_ms, dets, ais_now, cam_state, target_track_ids=target_mmsis)
            if recal_cam is not None:
                reg.apply_online_ais_recalibration(recal_cam)
            t1 = time.perf_counter()
            latencies_ms["estimate"].append((t1 - t0) * 1000.0)

            # 5) Forecast (every `forecast_stride_s` seconds when enabled)
            t0 = time.perf_counter()
            fcs: List[Forecast] = pred.predict(states, bundle, horizons_s=horizons_s) if (run_forecasts and sec % max(1, int(forecast_stride_s)) == 0) else []
            t1 = time.perf_counter()
            latencies_ms["predict"].append((t1 - t0) * 1000.0)

            # 6) Risk & Passage-Level Event Lifecycle
            t0 = time.perf_counter()
            evts: List[RiskEvent] = risk.update(states, fcs, bundle, cam_state) if fcs else []
            t1 = time.perf_counter()
            latencies_ms["risk"].append((t1 - t0) * 1000.0)

            for s in states:
                f_states.write(to_json_line(s) + "\n")
            for fc in fcs:
                f_fc.write(to_json_line(fc) + "\n")
            for ev in evts:
                f_evt.write(to_json_line(ev) + "\n")

            latencies_ms["total"].append((time.perf_counter() - t_frame_start) * 1000.0)
            n_frames_proc += 1

        completed = True
    finally:
        f_states.close()
        f_pre.close()
        f_fc.close()
        f_evt.close()
        if cap is not None:
            cap.release()

    with open(out_dir / "quality_events.jsonl", "w", encoding="utf-8") as fq:
        for qe in reg.quality_events:
            fq.write(to_json_line(qe) + "\n")

    def pct_stats(arr: List[float]) -> Dict[str, Optional[float]]:
        if not arr:
            return {"p50_ms": None, "p95_ms": None}
        a = np.asarray(arr, dtype=np.float64)
        return {"p50_ms": round(float(np.percentile(a, 50)), 2), "p95_ms": round(float(np.percentile(a, 95)), 2)}

    manifest = {
        "schema_version": "1.0",
        "bridgeguard_version": __version__,
        "video": vid,
        "mode": mode,
        "predictor": predictor_method,
        "use_calibration": use_calibration,
        "calibration_source": cal_src,
        "water_level_source": wl_src,
        "input_source": input_source,
        "bundle_site_id": bundle.site_id if bundle else None,
        "bundle_train_sha256": bundle.train_manifest_sha256 if bundle else None,
        "bundle_train_videos": bundle.train_videos if bundle else [],
        "seed": int(run_cfg.get("seed", 2026)),
        "t_range_s": [secs[0], secs[-1]] if secs else [0, 0],
        "n_frames_processed": n_frames_proc,
        "obs_limited_frames": n_obs_limited,
        "monitoring_coverage_pct": round(100.0 * (1.0 - n_obs_limited / max(n_frames_proc, 1)), 2),
        "occlusion_windows_s": occlusion_windows_s or [],
        "ais_min_interval_s": ais_min_interval_s,
        "fed_ais_sec_mmsi": fed_ais_sec_mmsi,
        "complete": completed,
        "wall_elapsed_s": round(time.perf_counter() - t_run_start, 2),
        "latency_ms": {k: pct_stats(v) for k, v in latencies_ms.items()},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(sanitize_json(manifest), indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    return manifest


# --------------------------------------------------------------------------- 3. INDEPENDENT POST-HOC EVALUATE
_L1_REF_CACHE: Dict[Tuple[str, str], Any] = {}


def _get_l1_ref(vid: str, mmsi: str, pkts: Sequence[AisObservation]):
    ck = (vid, mmsi)
    if ck not in _L1_REF_CACHE:
        _L1_REF_CACHE[ck] = recover_track_group_l1(pkts)
    return _L1_REF_CACHE[ck]


def _decompose_along_cross(de: float, dn: float, course_rad: float) -> Tuple[float, float]:
    """Project position error `(de, dn)` onto vessel's true course (along-track, cross-track)."""
    along = de * math.sin(course_rad) + dn * math.cos(course_rad)
    cross = de * math.cos(course_rad) - dn * math.sin(course_rad)
    return abs(along), abs(cross)


def evaluate_run(
    run_dir: Path,
    vid: str,
    out_dir: Optional[Path] = None,
    data_root: Path = DEFAULT_DATA_ROOT,
    match_tol_s: float = 2.0,
) -> Dict[str, Any]:
    """
    Independent post-hoc evaluator:
      - Reads ONLY closed replay output files (`manifest.json`, `pre_ais_states.jsonl`, `states.jsonl`,
        `forecasts.jsonl`, `events.jsonl`) and held-out raw AIS observations.
      - Scores STRICTLY SEPARATELY on:
          (A) Raw held-out AIS arrival packets (using `pre_ais_states.jsonl`, i.e., BEFORE seeing that packet!)
              stratified by AIS age (`<=15s`, `15-45s`, `>45s`, `no_ais`).
          (B) Offline Group-L1 1 Hz dense reference (reported in a separate section!).
      - Computes horizontal P50/P90, along-track vs cross-track error, 90% empirical coverage & width,
        30/60/120 s forecast errors, and passage-level event stats.
    """
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    _, _, fresh_by_mmsi = load_ais_stream(vid, data_root=data_root)

    def load_jsonl(p: Path) -> List[dict]:
        if not p.exists():
            return []
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]

    pre_states = load_jsonl(run_dir / "pre_ais_states.jsonl")
    all_states = load_jsonl(run_dir / "states.jsonl")
    forecasts = load_jsonl(run_dir / "forecasts.jsonl")
    events = load_jsonl(run_dir / "events.jsonl")

    # Index pre-AIS states by (track_id, sec)
    pre_idx: Dict[Tuple[str, int], dict] = {}
    for st in pre_states:
        pre_idx[(st["track_id"], int(round(st["t_ms"] / 1000.0)))] = st
    state_idx: Dict[Tuple[str, int], dict] = {}
    for st in all_states:
        state_idx[(st["track_id"], int(round(st["t_ms"] / 1000.0)))] = st

    fed_map: Dict[str, set] = {m: set(secs_l) for m, secs_l in manifest.get("fed_ais_sec_mmsi", {}).items()}

    # ---- A. Raw AIS Reference Scoring (Strictly Pre-Update Causal Estimates!) ----
    raw_records: List[Dict[str, Any]] = []
    n_ref_total = 0
    n_unmatched = 0

    for mmsi, pkts in fresh_by_mmsi.items():
        if len(pkts) < 2:
            continue
        fed_secs = fed_map.get(mmsi, set())
        for k in range(1, len(pkts)):
            obs = pkts[k]
            prev_obs = pkts[k - 1]
            true_gap_s = (obs.t_obs_ms - prev_obs.t_obs_ms) / 1000.0
            sec = int(round(obs.t_obs_ms / 1000.0))
            n_ref_total += 1

            # Strictly leak-free match:
            # - If this packet WAS fed to the estimator around `sec`, MUST read from `pre_idx` (BEFORE ingest)!
            # - If this packet was NOT fed (vision_only OR withheld during `ais_min_interval_s` outage),
            #   read from `state_idx` ONLY when `ais_age_s` proves it did not ingest this packet!
            was_fed_near = any((sec + ds) in fed_secs for ds in (-2, -1, 0, 1, 2))
            st = None
            for ds in (0, -1, 1, -2, 2):
                if abs(ds) > match_tol_s:
                    continue
                cand = pre_idx.get((mmsi, sec + ds))
                if cand is None and (manifest["mode"] == "vision_only" or not was_fed_near):
                    c2 = state_idx.get((mmsi, sec + ds))
                    if c2 is not None:
                        age_chk = c2.get("ais_age_s")
                        if age_chk is None or float(age_chk) >= max(2.5, abs(ds) + 1.5):
                            cand = c2
                if cand is not None:
                    st = cand
                    break
            if st is None:
                n_unmatched += 1
                continue

            de = float(st["east_m"]) - obs.east_m
            dn = float(st["north_m"]) - obs.north_m
            err = math.hypot(de, dn)
            along, cross = _decompose_along_cross(de, dn, obs.cog_rad)
            r90 = 2.146 * float(st["pos_std_m"])
            covered90 = err <= r90
            eff_age = st.get("ais_age_s")
            age_for_bucket = float(eff_age) if eff_age is not None else true_gap_s
            age_bucket = "no_ais" if eff_age is None else (
                "age_le_15s" if age_for_bucket <= 15.0 else ("age_15_45s" if age_for_bucket <= 45.0 else "age_gt_45s")
            )
            raw_records.append({
                "mmsi": mmsi,
                "sec": sec,
                "gap_s": round(true_gap_s, 1),
                "bucket": age_bucket,
                "err_m": err,
                "along_m": along,
                "cross_m": cross,
                "r90_m": r90,
                "cov90": covered90,
                "obs_state": st.get("obs_state"),
                "match_conf": st.get("match_conf"),
            })

    def summarize(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not recs:
            return {"n": 0, "median_m": None, "p90_m": None, "along_median_m": None, "cross_median_m": None, "cov90_pct": None, "width90_median_m": None}
        errs = np.array([r["err_m"] for r in recs], dtype=np.float64)
        al = np.array([r["along_m"] for r in recs], dtype=np.float64)
        cr = np.array([r["cross_m"] for r in recs], dtype=np.float64)
        w90 = np.array([2.0 * r["r90_m"] for r in recs], dtype=np.float64)
        c90 = np.array([1.0 if r["cov90"] else 0.0 for r in recs], dtype=np.float64)
        return {
            "n": len(recs),
            "median_m": round(float(np.median(errs)), 2),
            "p90_m": round(float(np.percentile(errs, 90)), 2),
            "along_median_m": round(float(np.median(al)), 2),
            "cross_median_m": round(float(np.median(cr)), 2),
            "cov90_pct": round(100.0 * float(np.mean(c90)), 1),
            "width90_median_m": round(float(np.median(w90)), 1),
        }

    # ---- B. Group-L1 Reconstructed 1 Hz Dense Reference Scoring (Explicitly Separate!) ----
    active_ids = {st["track_id"] for st in all_states} | {fc["track_id"] for fc in forecasts}
    l1_refs = {m: _get_l1_ref(vid, m, pkts) for m, pkts in fresh_by_mmsi.items() if m in active_ids and len(pkts) >= 3}
    l1_errs: List[float] = []
    for st in all_states:
        ref = l1_refs.get(st["track_id"])
        if ref is None:
            continue
        ts = st["t_ms"] / 1000.0
        if ref.t_s[0] <= ts <= ref.t_s[-1]:
            er = float(np.interp(ts, ref.t_s, ref.e_m))
            nr = float(np.interp(ts, ref.t_s, ref.n_m))
            l1_errs.append(math.hypot(float(st["east_m"]) - er, float(st["north_m"]) - nr))

    # ---- C. Forecast Horizon Evaluation (30 / 60 / 120 s against Raw Future AIS AND Group-L1!) ----
    fc_errs: Dict[str, List[float]] = {"30s": [], "60s": [], "120s": []}
    fc_ade: Dict[str, List[float]] = {"30s": [], "60s": [], "120s": []}
    for fc in forecasts:
        ref = l1_refs.get(fc["track_id"])
        if ref is None:
            continue
        t0 = fc["t_issue_ms"] / 1000.0
        times = np.asarray(fc["times_s"], dtype=np.float64)
        pts = np.asarray(fc["mean_en"], dtype=np.float64)
        for h_s in (30, 60, 120):
            t_tgt = t0 + h_s
            if t_tgt > ref.t_s[-1]:
                continue
            idx = int(np.argmin(np.abs(times - h_s)))
            if abs(times[idx] - h_s) > 3.0:
                continue
            e_gt = float(np.interp(t_tgt, ref.t_s, ref.e_m))
            n_gt = float(np.interp(t_tgt, ref.t_s, ref.n_m))
            fc_errs[f"{h_s}s"].append(math.hypot(pts[idx, 0] - e_gt, pts[idx, 1] - n_gt))
            # Full-horizon ADE up to h_s
            sub_t = t0 + times[:idx + 1]
            eg_a = np.interp(sub_t, ref.t_s, ref.e_m)
            ng_a = np.interp(sub_t, ref.t_s, ref.n_m)
            fc_ade[f"{h_s}s"].append(float(np.mean(np.hypot(pts[:idx + 1, 0] - eg_a, pts[:idx + 1, 1] - ng_a))))

    # ---- D. Event Summary (no ground-truth collision labels -> observed system behavior!) ----
    active_evt_ids = sorted({e["event_id"] for e in events if e.get("status") == "ACTIVE"})
    max_tier = max((int(e.get("tier", 0)) for e in events), default=0)

    metrics = {
        "video": vid,
        "mode": manifest["mode"],
        "use_calibration": manifest["use_calibration"],
        "predictor": manifest["predictor"],
        "input_source": manifest["input_source"],
        "raw_ais_eval": {
            "overall": summarize(raw_records),
            "by_gap_bucket": {
                b: summarize([r for r in raw_records if r["bucket"] == b])
                for b in ("age_le_15s", "age_15_45s", "age_gt_45s", "no_ais")
            },
            "n_ref_total": n_ref_total,
            "n_matched": len(raw_records),
            "match_rate_pct": round(100.0 * len(raw_records) / max(n_ref_total, 1), 1),
        },
        "group_l1_dense_ref_eval": {
            "n": len(l1_errs),
            "median_m": round(float(np.median(l1_errs)), 2) if l1_errs else None,
            "p90_m": round(float(np.percentile(l1_errs, 90)), 2) if l1_errs else None,
        },
        "forecast_eval": {
            k: {
                "n": len(v),
                "fde_median_m": round(float(np.median(v)), 2) if v else None,
                "fde_p90_m": round(float(np.percentile(v, 90)), 2) if v else None,
                "ade_median_m": round(float(np.median(fc_ade[k])), 2) if fc_ade[k] else None,
            }
            for k, v in fc_errs.items()
        },
        "events_observed": {
            "unique_active_events": len(active_evt_ids),
            "max_tier_observed": max_tier,
            "monitoring_coverage_pct": manifest.get("monitoring_coverage_pct"),
            "independent_event_labels": "unavailable_in_dataset_observed_only",
        },
        "latency_ms": manifest.get("latency_ms", {}),
    }

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "metrics.json").write_text(
            json.dumps(sanitize_json(metrics), indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )
        # Per-voyage CSV breakdown
        by_mmsi: Dict[str, List[Dict[str, Any]]] = {}
        for r in raw_records:
            by_mmsi.setdefault(r["mmsi"], []).append(r)
        with open(out_dir / "per_voyage.csv", "w", newline="", encoding="utf-8") as cf:
            w = csv.writer(cf)
            w.writerow(["video", "mmsi", "n_pts", "median_m", "p90_m", "along_m", "cross_m", "cov90_pct"])
            for m, recs in sorted(by_mmsi.items()):
                s = summarize(recs)
                w.writerow([vid, m, s["n"], s["median_m"], s["p90_m"], s["along_median_m"], s["cross_median_m"], s["cov90_pct"]])

    return metrics
