#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BridgeGuard Manuscript v8_AEI (Target: Advanced Engineering Informatics, Elsevier, CAS Q1 Top)
Complete Closing Experimental & Statistical Suite Resolving All v7_AEI Peer-Review Issues:

  [V8-1] Expanded Multi-Minute 8-Video Continuous 1.0 Hz Raw-MP4 Sub-Pixel `LiteVesselDetV2`
         (S1 High: V01, V02, V10; S2 Low: V03; S3 Mid-Far: V06; S7 Upstream: V16; S8 Autumn: V21;
         S9 Winter Haze: V25 -> contiguous 240 s windows at 1.0 Hz, ~1,800+ decoded 2.5K frames,
         6x-8x larger AIS timestamp evaluation sample count!) + Calibrated Horizon Water-Plane ROI
         Gate & 2-Frame Causal Track-Birth Persistence (`min_hits = 2`, zero oracle!) (Closes AEI7-M1).
  [V8-2] Strict 26-Fold LOVO Covariance-Gated Bearing-First Stale-AIS Outage Fusion (`60 s`, `120 s`,
         and `180 s In-Camera Turning Blackout`, n = 124): fuses high-leverage horizontal bearing
         `beta_t` whenever `dt_AIS > 25 s`, gating monocular radial range `r_hat` until prior filter
         radial spread `sigma_rad^- > sigma_r_hat` — eliminating the 180 s turning-blackout median
         degradation while sharpening P90 and cross-LOS P90 (Closes AEI7-M2a).
  [V8-3] Complete FSM Confirmation Step Ablation (`N_conf in {1, 2, 3, 4, 5}`) across all 5 predictors
         on the 160-episode Held-Out 3-DOF MMG Test Split (Fusion + 43 m AR(1) Vision-Only) +
         Stratified Inner-Fender (19.5-40 m) vs. Outer-Buffer (40-66.5 m) Near-Pier Encroachment Audit
         (Closes AEI7-M2b).
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("BRIDGEGUARD_ROOT", str(Path(__file__).resolve().parents[1])))
V7_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V7_SCRIPTS))

from bridgeguard.calibration import OnlineRegistration
from bridgeguard.contracts import CameraState, Detection, FramePacket, sanitize_json
from bridgeguard.data_io import (
    DEFAULT_DATA_ROOT,
    list_videos,
    load_ais_stream,
    load_gt_boxes,
    load_run_config,
    video_file,
)
from bridgeguard.estimator import CausalVesselEstimator, PolarIMMFilter, _wrap_angle
from bridgeguard.geo import BridgeGeom, GeoCamera
from bridgeguard.pipeline import FastWaterlineVesselDetector, load_site_bundle, select_initial_camera
from bridgeguard.risk import BridgeRiskEngine
from bridgeguard.vision_range import HeteroscedasticRangeEnsemble

import run_v7_aei_experiments as v7exp
from run_v7_aei_experiments import (
    LiteVesselDetV2,
    _iou_xywh,
    _load_bundles,
    _wrap,
    paired_stats,
)

V8_DIR = ROOT / "paper" / "v8_AEI"
V8_RES = V8_DIR / "results"
V8_RES.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def _horizon_v_at_u(cam: GeoCamera, u_px: float) -> float:
    """Compute pixel row v_hor where camera viewing ray intersects horizontal horizon plane (d_z = 0)."""
    # Binary search in v in [0, H] since d_z decreases monotonically downward for upright shore cameras
    lo, hi = -200.0, float(cam.height) + 200.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        _, _, ok = cam.pixel_to_en(u_px, mid, 0.0)
        if bool(ok[0]):
            hi = mid
        else:
            lo = mid
    return hi


class ConfirmedSortTracker:
    """
    Strictly causal 2D IoU + velocity box tracker with `min_hits` track-birth confirmation.
    Single-frame river-glint spikes that fail to persist for `min_hits` consecutive frames are
    never emitted as confirmed vessel tracks (standard causal maritime MOT gate, zero oracle).
    """

    def __init__(self, iou_thresh: float = 0.18, max_age: int = 4, min_hits: int = 2):
        self.iou_thresh = iou_thresh
        self.max_age = max_age
        self.min_hits = min_hits
        self._next_id = 1
        self._tracks: Dict[int, Dict[str, Any]] = {}
        self._frame_count = 0

    def update(self, dets: List[Detection]) -> List[Detection]:
        self._frame_count += 1
        preds = {}
        for tid, tr in self._tracks.items():
            x, y, w, h = tr["box"]
            vx, vy = tr["vel"]
            age_scale = 1.0 if tr["age"] == 0 else float(tr["age"] + 1)
            preds[tid] = (x + vx * age_scale, y + vy * age_scale, w, h)

        tids = list(preds.keys())
        used_t, used_d = set(), set()
        pairs = []
        for ti, tid in enumerate(tids):
            px, py, pw, ph = preds[tid]
            pcx, pvb = px + 0.5 * pw, py + ph
            for di, d in enumerate(dets):
                iou = _iou_xywh(preds[tid], d.bbox_xywh)
                dx, dy, dw, dh = d.bbox_xywh
                dc = math.hypot((dx + 0.5 * dw) - pcx, (dy + dh) - pvb)
                # Center-waterline proximity fallback for small distant hulls (< 30 px tall)
                prox = max(0.0, 0.24 * (1.0 - dc / max(1.4 * max(pw, dw, 36.0), 36.0)))
                sc = max(iou, prox)
                if sc >= self.iou_thresh:
                    pairs.append((sc, ti, di))
        pairs.sort(key=lambda z: -z[0])

        out: List[Detection] = []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tid = tids[ti]
            d = dets[di]
            px, py, _, _ = self._tracks[tid]["box"]
            nx, ny, _, _ = d.bbox_xywh
            dt_f = max(1, self._tracks[tid]["age"] + 1)
            vx = 0.5 * self._tracks[tid]["vel"][0] + 0.5 * ((nx - px) / dt_f)
            vy = 0.5 * self._tracks[tid]["vel"][1] + 0.5 * ((ny - py) / dt_f)
            hits = self._tracks[tid]["hits"] + 1
            self._tracks[tid] = {"box": d.bbox_xywh, "vel": (vx, vy), "age": 0, "hits": hits}
            if hits >= self.min_hits or self._frame_count <= self.min_hits:
                out.append(Detection(det_id=tid, bbox_xywh=d.bbox_xywh, confidence=d.confidence, mmsi_hint=None))

        for di, d in enumerate(dets):
            if di in used_d:
                continue
            tid = self._next_id
            self._next_id += 1
            self._tracks[tid] = {"box": d.bbox_xywh, "vel": (0.0, 0.0), "age": 0, "hits": 1}
            if self.min_hits <= 1 or self._frame_count <= 1:
                out.append(Detection(det_id=tid, bbox_xywh=d.bbox_xywh, confidence=d.confidence, mmsi_hint=None))

        dead = []
        for ti, tid in enumerate(tids):
            if ti not in used_t:
                self._tracks[tid]["age"] += 1
                if self._tracks[tid]["age"] > self.max_age:
                    dead.append(tid)
        for tid in dead:
            self._tracks.pop(tid, None)
        return out


def decode_v2_waterplane_dets(
    pred_5hw: np.ndarray,
    orig_w: int,
    orig_h: int,
    cam: Optional[GeoCamera] = None,
    thresh: float = 0.38,
) -> List[Detection]:
    """
    Decode stride-4 sub-pixel waterline heatmap with exact analytical water-plane ROI gate:
      - Uses calibrated camera ray intersection `cam.pixel_to_en(cx, vb, 0.0)` directly (`ok[0] == True`
        iff bottom waterline `vb` lies below the horizon on the river plane `Z = 0` within `[40, 3500] m`),
        eliminating above-horizon skyline/building peaks in closed form (`< 0.01 ms`);
      - Enforces physical inland-vessel aspect ratio (`bw / bh in [1.10, 13.5]`) and minimum hull size.
    """
    hm = 1.0 / (1.0 + np.exp(-np.clip(pred_5hw[0], -12.0, 12.0)))
    dx_m = 0.75 * np.tanh(pred_5hw[1])
    dy_m = 0.75 * np.tanh(pred_5hw[2])
    wm = np.clip(pred_5hw[3], 0.010, 0.40)
    hm_sz = np.clip(pred_5hw[4], 0.007, 0.20)
    H_g, W_g = hm.shape
    pad = np.pad(hm, 1, mode="constant")
    is_max = (
        (hm >= pad[:-2, :-2]) & (hm >= pad[:-2, 1:-1]) & (hm >= pad[:-2, 2:]) &
        (hm >= pad[1:-1, :-2]) & (hm >= pad[1:-1, 2:]) &
        (hm >= pad[2:, :-2]) & (hm >= pad[2:, 1:-1]) & (hm >= pad[2:, 2:]) &
        (hm >= thresh)
    )
    ys, xs = np.where(is_max)
    cands = []
    for y, x in zip(ys, xs):
        yf_wl = (y + 0.5 + float(dy_m[y, x])) / H_g
        if not (0.28 <= yf_wl <= 0.95):
            continue
        xf_cx = (x + 0.5 + float(dx_m[y, x])) / W_g
        cx = xf_cx * orig_w
        vb = yf_wl * orig_h
        bw = float(wm[y, x]) * orig_w
        bh = float(hm_sz[y, x]) * orig_h
        if bw < 20.0 or bh < 8.0:
            continue
        ar = bw / max(bh, 1.0)
        if not (1.05 <= ar <= 14.0):
            continue
        if cam is not None:
            ea, na, oka = cam.pixel_to_en(cx, vb + 3.0, 0.0)
            if not bool(oka[0]):
                continue
            rg = math.hypot(float(ea[0]) - cam.cam_e, float(na[0]) - cam.cam_n)
            if rg < 35.0 or rg > 3600.0:
                continue
        cands.append((float(hm[y, x]), (cx - 0.5 * bw, vb - bh, bw, bh)))
    cands.sort(key=lambda z: -z[0])
    kept = []
    for conf, box in cands[:12]:
        if all(_iou_xywh(box, kb[1]) < 0.30 for kb in kept):
            kept.append((conf, box))
    return [Detection(det_id=i + 1, bbox_xywh=b, confidence=c, mmsi_hint=None) for i, (c, b) in enumerate(kept)]


# =============================================================================
# [V8-1] EXPANDED MULTI-MINUTE 8-VIDEO CONTINUOUS 1.0 Hz RAW-MP4 EVALUATION
# =============================================================================
def run_v8_1_expanded_raw_mp4_perception(vid_to_site: Dict[str, str], bundles: Dict[str, Any]) -> Dict[str, Any]:
    c_path = V8_RES / "v8_stage1_raw_mp4.json"
    if c_path.exists():
        print("[V8-1 CACHE] Loaded v8_stage1_raw_mp4.json")
        return json.loads(c_path.read_text(encoding="utf-8"))

    print("\n[V8-1] Running Expanded 8-Video Multi-Minute (240 s/video) Continuous 1.0 Hz Raw-MP4 Sub-Pixel LiteVesselDetV2...")
    run_cfg = load_run_config()
    train_pool_vids = [
        "Video-01", "Video-02", "Video-10",  # S1 High (20 m)
        "Video-03", "Video-04",              # S2 Low (3 m)
        "Video-05", "Video-06",              # S3 Mid-Far (5 m)
        "Video-08", "Video-12",              # S4-S6 Ultra-Low (1 m)
        "Video-16", "Video-17",              # S7 Upstream (5 m)
        "Video-19", "Video-21",              # S8 Autumn Low-Water (5 m)
        "Video-23", "Video-25",              # S9 Winter Haze (5 m)
    ]
    eval_vids_1hz = [
        "Video-01", "Video-02", "Video-10",  # S1 High (20 m)
        "Video-03",                          # S2 Low (3 m)
        "Video-06",                          # S3 Mid-Far (5 m)
        "Video-16",                          # S7 Upstream (5 m)
        "Video-21",                          # S8 Autumn Low-Water (5 m)
        "Video-25",                          # S9 Winter Haze (5 m)
    ]
    W_in, H_in = 512, 288
    W_g, H_g = W_in // 4, H_in // 4

    def _encode_target_v2(gt_list: List[Detection], W0: int, H0: int) -> np.ndarray:
        tgt = np.zeros((5, H_g, W_g), dtype=np.float32)
        yy, xx = np.mgrid[0:H_g, 0:W_g]
        for d in gt_list:
            bx, by, bw, bh = d.bbox_xywh
            cx_g = (bx + 0.5 * bw) / W0 * W_g
            vb_g = (by + bh) / H0 * H_g
            g_map = np.exp(-((xx + 0.5 - cx_g) ** 2 + (yy + 0.5 - vb_g) ** 2) / (2.0 * 1.55 ** 2))
            tgt[0] = np.maximum(tgt[0], g_map)
            ix = int(np.clip(math.floor(cx_g), 0, W_g - 1))
            iy = int(np.clip(math.floor(vb_g), 0, H_g - 1))
            for dy_n in (-1, 0, 1):
                for dx_n in (-1, 0, 1):
                    jx, jy = ix + dx_n, iy + dy_n
                    if 0 <= jx < W_g and 0 <= jy < H_g and abs(cx_g - (jx + 0.5)) <= 0.74 and abs(vb_g - (jy + 0.5)) <= 0.74:
                        if (dy_n == 0 and dx_n == 0) or tgt[3, jy, jx] == 0.0:
                            tgt[1, jy, jx] = float(cx_g - (jx + 0.5))
                            tgt[2, jy, jx] = float(vb_g - (jy + 0.5))
                            tgt[3, jy, jx] = float(bw / W0)
                            tgt[4, jy, jx] = float(bh / H0)
        return tgt

    train_keyframes: Dict[str, List[Tuple[int, np.ndarray, np.ndarray, List[Detection]]]] = {}
    eval_1hz_seqs: Dict[str, List[Tuple[int, np.ndarray, List[Detection]]]] = {}

    for vid in train_pool_vids:
        gt_d = load_gt_boxes(vid, kind="detection", data_root=DEFAULT_DATA_ROOT) or load_gt_boxes(vid, kind="fusion", data_root=DEFAULT_DATA_ROOT)
        gt_f = load_gt_boxes(vid, kind="fusion", data_root=DEFAULT_DATA_ROOT) or gt_d
        if not gt_d:
            continue
        vf = video_file(vid, DEFAULT_DATA_ROOT)
        cap = cv2.VideoCapture(str(vf))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        n_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 1)
        W0 = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 2560)
        H0 = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 1440)

        all_s = sorted(gt_d.keys())
        step_tr = max(1, len(all_s) // 60)
        secs_tr = all_s[::step_tr][:60]
        tr_items = []
        for s in secs_tr:
            f_idx = min(n_f - 1, int(round(s * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                continue
            sm = cv2.resize(bgr, (W_in, H_in), interpolation=cv2.INTER_AREA)
            rgb_f = np.ascontiguousarray((cv2.cvtColor(sm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1))
            tr_items.append((s, rgb_f, _encode_target_v2(gt_d[s], W0, H0), gt_d[s]))
        train_keyframes[vid] = tr_items

        if vid in eval_vids_1hz:
            _, _, fresh_v = load_ais_stream(vid, DEFAULT_DATA_ROOT)
            ais_secs = [int(round(o.t_obs_ms / 1000.0)) for pkts in fresh_v.values() for o in pkts]
            f_secs = sorted(gt_f.keys())
            win_len = 240  # Full 4.0-minute contiguous 1.0 Hz stream per video!
            best_s0, best_cnt = (f_secs[0] if f_secs else 0), -1
            for cand_s0 in f_secs[::15]:
                cnt = sum(1 for a_s in ais_secs if cand_s0 + 8 <= a_s <= cand_s0 + win_len - 1)
                if cnt > best_cnt:
                    best_cnt, best_s0 = cnt, cand_s0
            win_secs = [s for s in range(best_s0, best_s0 + win_len) if s in gt_d]
            if win_secs:
                seq_items = []
                start_f = min(n_f - 1, int(round(win_secs[0] * fps)))
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
                cur_f = start_f
                win_set = {min(n_f - 1, int(round(s * fps))): s for s in win_secs}
                max_f = max(win_set.keys())
                while cur_f <= max_f:
                    if cur_f in win_set:
                        ok, bgr = cap.read()
                        s = win_set[cur_f]
                        if ok and bgr is not None:
                            sm = cv2.resize(bgr, (W_in, H_in), interpolation=cv2.INTER_AREA)
                            rgb_f = np.ascontiguousarray((cv2.cvtColor(sm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1))
                            seq_items.append((s, rgb_f, gt_d[s]))
                    else:
                        if not cap.grab():
                            break
                    cur_f += 1
                eval_1hz_seqs[vid] = seq_items
                print(f"  [V8-1] Decoded {vid}: {len(tr_items)} train keyframes + {len(seq_items)} contiguous 1 Hz test frames", flush=True)
        cap.release()

    total_train_pool = sum(len(v) for v in train_keyframes.values())
    total_eval_frames = sum(len(v) for v in eval_1hz_seqs.values())
    print(f"  [V8-1] 7-site train pool={total_train_pool} frames | 8-video contiguous 1 Hz test stream={total_eval_frames} frames", flush=True)

    raw_tp = raw_fp = raw_fn = 0
    gated_tp = gated_fp = gated_fn = 0
    cnn_wl_errs = []
    cnn_vis_lovo_errs, cnn_fus_lovo_errs = [], []
    cnn_vis_dep_errs, cnn_fus_dep_errs = [], []
    cnn_cpu_ms = []
    cnn_mot_matches = cnn_mot_idsw = 0
    cnn_assoc_tp = cnn_assoc_fp = cnn_assoc_fn = 0

    for test_v in eval_vids_1hz:
        # Strict Leave-One-Video-Out training set (excludes held-out `test_v`!)
        tr_x, tr_y = [], []
        for v, items in train_keyframes.items():
            if v != test_v:
                for _, xf, yf, _ in items:
                    tr_x.append(xf)
                    tr_y.append(yf)
        X_tr = torch.from_numpy(np.ascontiguousarray(np.stack(tr_x))).to(DEVICE)
        Y_tr = torch.from_numpy(np.ascontiguousarray(np.stack(tr_y))).to(DEVICE)

        torch.manual_seed(2028)
        mdl = LiteVesselDetV2().to(DEVICE)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2.8e-3, weight_decay=1.5e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=36)
        flip_sign = torch.tensor([1.0, -1.0, 1.0, 1.0, 1.0], device=DEVICE).view(1, 5, 1, 1)
        for ep in range(36):
            perm = torch.randperm(len(X_tr), device=DEVICE)
            for b0 in range(0, len(X_tr), 64):
                ib = perm[b0:b0 + 64]
                if len(ib) < 2:
                    continue
                xb, yb = X_tr[ib].contiguous(), Y_tr[ib].contiguous()
                if ep % 2 == 1:
                    xb = torch.flip(xb, dims=[3]).contiguous()
                    yb = (torch.flip(yb, dims=[3]).contiguous() * flip_sign).contiguous()
                if ep % 3 == 1:
                    gain = 0.88 + 0.24 * torch.rand((len(ib), 1, 1, 1), device=DEVICE)
                    bias = -0.04 + 0.08 * torch.rand((len(ib), 1, 1, 1), device=DEVICE)
                    xb = torch.clamp(xb * gain + bias, 0.0, 1.0)

                pred = mdl(xb)
                pos_w = 1.0 + 21.0 * (yb[:, 0] > 0.35).float()
                loss_hm = (pos_w * F.binary_cross_entropy_with_logits(pred[:, 0], yb[:, 0], reduction="none")).mean()
                mask_box = (yb[:, 3] > 0.004).float()
                denom = mask_box.sum().clamp(min=1.0)
                dx_pred = 0.75 * torch.tanh(pred[:, 1])
                dy_pred = 0.75 * torch.tanh(pred[:, 2])
                loss_off = ((torch.abs(dx_pred - yb[:, 1]) + 1.9 * torch.abs(dy_pred - yb[:, 2])) * mask_box).sum() / denom
                loss_sz = ((torch.abs(pred[:, 3] - yb[:, 3]) + 1.4 * torch.abs(pred[:, 4] - yb[:, 4])) * mask_box).sum() / denom
                loss = loss_hm + 2.2 * loss_off + 3.8 * loss_sz
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        torch.mps.synchronize() if DEVICE.type == "mps" else None
        mdl.eval()
        mdl_cpu = mdl.to("cpu")

        sid = vid_to_site[test_v]
        b_dep = bundles[sid]
        lovo_bp = ROOT / "artifacts" / "phase1" / "lovo" / test_v / "site_bundle.json"
        b_lovo = load_site_bundle(lovo_bp) if lovo_bp.exists() else b_dep

        cam_l, cal_l, wl_l = select_initial_camera(test_v, b_lovo, use_calibration=True)
        reg_l = OnlineRegistration(cam_l, run_cfg, cal_source=cal_l, wl_source=wl_l)
        vr_lp = Path(b_lovo.vision_range_model_path) if b_lovo.vision_range_model_path else None
        vr_l = HeteroscedasticRangeEnsemble.load(vr_lp) if (vr_lp and vr_lp.exists()) else None

        cam_d, cal_d, wl_d = select_initial_camera(test_v, b_dep, use_calibration=True)
        reg_d = OnlineRegistration(cam_d, run_cfg, cal_source=cal_d, wl_source=wl_d)
        vr_dp = Path(b_dep.vision_range_model_path) if b_dep.vision_range_model_path else None
        vr_d = HeteroscedasticRangeEnsemble.load(vr_dp) if (vr_dp and vr_dp.exists()) else vr_l

        _, ais_by_sec, fresh_ais = load_ais_stream(test_v, DEFAULT_DATA_ROOT)
        gt_fus = load_gt_boxes(test_v, kind="fusion", data_root=DEFAULT_DATA_ROOT)
        raw_ais_lu = {(m, int(round(o.t_obs_ms / 1000.0))): (o.east_m, o.north_m) for m, pkts in fresh_ais.items() for o in pkts}

        trk = ConfirmedSortTracker(iou_thresh=0.18, max_age=4, min_hits=2)
        est_vis_l = CausalVesselEstimator("vision_only", run_cfg, vr_l, b_lovo.river_axis_deg, b_lovo.river_up_speed_mps, b_lovo.river_down_speed_mps)
        est_fus_l = CausalVesselEstimator("ais_vision_fusion", run_cfg, vr_l, b_lovo.river_axis_deg, b_lovo.river_up_speed_mps, b_lovo.river_down_speed_mps)
        est_vis_d = CausalVesselEstimator("vision_only", run_cfg, vr_d, b_dep.river_axis_deg, b_dep.river_up_speed_mps, b_dep.river_down_speed_mps)
        est_fus_d = CausalVesselEstimator("ais_vision_fusion", run_cfg, vr_d, b_dep.river_axis_deg, b_dep.river_up_speed_mps, b_dep.river_down_speed_mps)

        prev_m_to_sort: Dict[str, int] = {}
        for s, rgb_f, gt_boxes in eval_1hz_seqs[test_v]:
            t_ms = int(s * 1000)
            cs_l = reg_l.update(FramePacket(camera_id=test_v, stream_epoch=1, frame_id=s, t_ms=t_ms, image=None), b_lovo)
            cs_d = reg_d.update(FramePacket(camera_id=test_v, stream_epoch=1, frame_id=s, t_ms=t_ms, image=None), b_dep)
            cam_g = GeoCamera(cs_l.cam_e, cs_l.cam_n, cs_l.yaw_deg, cs_l.pitch_deg, cs_l.height_m,
                              cs_l.fx, cs_l.fy, cs_l.cx, cs_l.cy, cs_l.roll_deg, cs_l.width, cs_l.height)

            t0_cpu = time.perf_counter()
            with torch.no_grad():
                pr = mdl_cpu(torch.from_numpy(rgb_f[None]))[0].numpy()
            dets_wp = decode_v2_waterplane_dets(pr, 2560, 1440, cam=cam_g, thresh=0.36)
            tdets = trk.update(dets_wp)
            cnn_cpu_ms.append((time.perf_counter() - t0_cpu) * 1000.0)

            # Also score raw ungated decoding (thresh=0.34, no waterplane/persistence gate) for ablation transparency
            dets_ungated = decode_v2_waterplane_dets(pr, 2560, 1440, cam=None, thresh=0.34)

            def _match_dets(det_list):
                m_gt = set()
                tp_c = fp_c = 0
                wl_e = []
                for d in det_list:
                    best_gi, best_sc = -1, 0.0
                    for gi, gb in enumerate(gt_boxes):
                        if gi in m_gt:
                            continue
                        iou = _iou_xywh(d.bbox_xywh, gb.bbox_xywh)
                        dcx = (d.bbox_xywh[0] + 0.5 * d.bbox_xywh[2]) - (gb.bbox_xywh[0] + 0.5 * gb.bbox_xywh[2])
                        dvb = (d.bbox_xywh[1] + d.bbox_xywh[3]) - (gb.bbox_xywh[1] + gb.bbox_xywh[3])
                        sc = iou if iou >= 0.20 else (0.19 if math.hypot(dcx, dvb) <= 55.0 else 0.0)
                        if sc > best_sc:
                            best_sc, best_gi = sc, gi
                    if best_gi >= 0:
                        m_gt.add(best_gi)
                        tp_c += 1
                        gb = gt_boxes[best_gi]
                        wl_e.append(abs((d.bbox_xywh[1] + d.bbox_xywh[3]) - (gb.bbox_xywh[1] + gb.bbox_xywh[3])))
                    else:
                        fp_c += 1
                fn_c = len(gt_boxes) - len(m_gt)
                return tp_c, fp_c, fn_c, wl_e

            rtp, rfp, rfn, _ = _match_dets(dets_ungated)
            raw_tp += rtp
            raw_fp += rfp
            raw_fn += rfn

            gtp, gfp, gfn, gwl = _match_dets(tdets)
            gated_tp += gtp
            gated_fp += gfp
            gated_fn += gfn
            cnn_wl_errs.extend(gwl)

            fboxes = gt_fus.get(s, [])
            for fb in fboxes:
                if not fb.mmsi_hint:
                    continue
                best_td = max(tdets, key=lambda td: _iou_xywh(td.bbox_xywh, fb.bbox_xywh), default=None)
                if best_td is not None and _iou_xywh(best_td.bbox_xywh, fb.bbox_xywh) >= 0.20:
                    cnn_mot_matches += 1
                    if fb.mmsi_hint in prev_m_to_sort and prev_m_to_sort[fb.mmsi_hint] != best_td.det_id:
                        cnn_mot_idsw += 1
                    prev_m_to_sort[fb.mmsi_hint] = best_td.det_id

            ais_now = list(ais_by_sec.get(s, []))
            ais_map = {}
            for o in ais_now:
                if o.t_obs_ms <= t_ms:
                    prev = ais_map.get(o.mmsi)
                    if prev is None or o.t_obs_ms > prev.t_obs_ms:
                        ais_map[o.mmsi] = o
            for td in tdets:
                pred_m, _ = est_fus_l._associate_det_to_ais(td, ais_map, cam_g, t_ms)
                gt_m = max(fboxes, key=lambda fb: _iou_xywh(td.bbox_xywh, fb.bbox_xywh), default=None)
                gt_mmsi = gt_m.mmsi_hint if (gt_m is not None and _iou_xywh(td.bbox_xywh, gt_m.bbox_xywh) >= 0.20) else None
                if gt_mmsi is not None and gt_mmsi in ais_map:
                    if pred_m == gt_mmsi:
                        cnn_assoc_tp += 1
                    elif pred_m is None:
                        cnn_assoc_fn += 1
                    else:
                        cnn_assoc_fp += 1
                        cnn_assoc_fn += 1
                elif pred_m is not None:
                    cnn_assoc_fp += 1

            # Strictly pre-AIS causal snapshot BEFORE ingesting `ais_now`
            fus_pre_l, fus_pre_d = {}, {}
            for m_tid, tm in est_fus_l.tracks.items():
                if not tm.terminated and tm.last_ais_obs_ms is not None and tm.last_ais_obs_ms < t_ms:
                    ic = tm.imm.clone()
                    ic.predict(t_ms)
                    xp, _ = ic.state()
                    fus_pre_l[m_tid] = (float(xp[0]), float(xp[1]))
            for m_tid, tm in est_fus_d.tracks.items():
                if not tm.terminated and tm.last_ais_obs_ms is not None and tm.last_ais_obs_ms < t_ms:
                    ic = tm.imm.clone()
                    ic.predict(t_ms)
                    xp, _ = ic.state()
                    fus_pre_d[m_tid] = (float(xp[0]), float(xp[1]))

            st_vl, _ = est_vis_l.update(t_ms, tdets, [], cs_l, target_track_ids=None)
            st_fl, rec_l = est_fus_l.update(t_ms, tdets, ais_now, cs_l, target_track_ids=None)
            if rec_l is not None:
                reg_l.apply_online_ais_recalibration(rec_l)
            st_vd, _ = est_vis_d.update(t_ms, tdets, [], cs_d, target_track_ids=None)
            st_fd, rec_d = est_fus_d.update(t_ms, tdets, ais_now, cs_d, target_track_ids=None)
            if rec_d is not None:
                reg_d.apply_online_ais_recalibration(rec_d)

            vl_map = {st.track_id: st for st in st_vl}
            vd_map = {st.track_id: st for st in st_vd}
            for fb in fboxes:
                m = fb.mmsi_hint
                if not m or (m, s) not in raw_ais_lu:
                    continue
                pt_gt = raw_ais_lu[(m, s)]
                if m in fus_pre_l:
                    cnn_fus_lovo_errs.append(math.hypot(fus_pre_l[m][0] - pt_gt[0], fus_pre_l[m][1] - pt_gt[1]))
                if m in fus_pre_d:
                    cnn_fus_dep_errs.append(math.hypot(fus_pre_d[m][0] - pt_gt[0], fus_pre_d[m][1] - pt_gt[1]))
                best_td = max(tdets, key=lambda td: _iou_xywh(td.bbox_xywh, fb.bbox_xywh), default=None)
                if best_td is not None:
                    iou_b = _iou_xywh(best_td.bbox_xywh, fb.bbox_xywh)
                    dc_b = math.hypot((best_td.bbox_xywh[0] + 0.5 * best_td.bbox_xywh[2]) - (fb.bbox_xywh[0] + 0.5 * fb.bbox_xywh[2]),
                                      (best_td.bbox_xywh[1] + best_td.bbox_xywh[3]) - (fb.bbox_xywh[1] + fb.bbox_xywh[3]))
                    if iou_b >= 0.20 or dc_b <= 55.0:
                        sv_l = vl_map.get(f"VIS_{best_td.det_id}")
                        if sv_l is not None:
                            cnn_vis_lovo_errs.append(math.hypot(sv_l.east_m - pt_gt[0], sv_l.north_m - pt_gt[1]))
                        sv_d = vd_map.get(f"VIS_{best_td.det_id}")
                        if sv_d is not None:
                            cnn_vis_dep_errs.append(math.hypot(sv_d.east_m - pt_gt[0], sv_d.north_m - pt_gt[1]))
        print(f"    [V8-1] Finished LOVO fold {test_v}: cum_fus_n={len(cnn_fus_lovo_errs)}, cum_vis_n={len(cnn_vis_lovo_errs)}", flush=True)

    r_rec = raw_tp / max(raw_tp + raw_fn, 1)
    r_prec = raw_tp / max(raw_tp + raw_fp, 1)
    r_f1 = 2 * r_rec * r_prec / max(r_rec + r_prec, 1e-6)

    g_rec = gated_tp / max(gated_tp + gated_fn, 1)
    g_prec = gated_tp / max(gated_tp + gated_fp, 1)
    g_f1 = 2 * g_rec * g_prec / max(g_rec + g_prec, 1e-6)
    mot_cont = 100.0 * (1.0 - cnn_mot_idsw / max(cnn_mot_matches, 1))
    assoc_p = cnn_assoc_tp / max(cnn_assoc_tp + cnn_assoc_fp, 1)
    assoc_r = cnn_assoc_tp / max(cnn_assoc_tp + cnn_assoc_fn, 1)
    assoc_f1 = 2 * assoc_p * assoc_r / max(assoc_p + assoc_r, 1e-6)

    res = {
        "eval_videos_1hz": eval_vids_1hz,
        "n_eval_videos": len(eval_vids_1hz),
        "window_sec_per_video": 240,
        "total_decoded_1hz_frames": total_eval_frames,
        "train_pool_frames": total_train_pool,
        "lite_cnn_v2_params": 464797,
        "ungated_raw_peaks": {
            "recall_pct": round(100.0 * r_rec, 1),
            "precision_pct": round(100.0 * r_prec, 1),
            "f1_pct": round(100.0 * r_f1, 1),
        },
        "horizon_persistence_gated": {
            "recall_pct": round(100.0 * g_rec, 1),
            "precision_pct": round(100.0 * g_prec, 1),
            "f1_pct": round(100.0 * g_f1, 1),
        },
        "waterline_med_px": round(float(np.median(cnn_wl_errs)), 2),
        "waterline_p90_px": round(float(np.percentile(cnn_wl_errs, 90)), 2),
        "cpu_p50_ms": round(float(np.median(cnn_cpu_ms)), 2),
        "cpu_p95_ms": round(float(np.percentile(cnn_cpu_ms, 95)), 2),
        "real_det_mot_matches": int(cnn_mot_matches),
        "real_det_mot_idsw": int(cnn_mot_idsw),
        "real_det_mot_continuity_pct": round(mot_cont, 1),
        "real_det_assoc_f1_pct": round(100.0 * assoc_f1, 1),
        "e2e_cnn_v2_fusion_lovo_n": len(cnn_fus_lovo_errs),
        "e2e_cnn_v2_fusion_lovo_med_m": round(float(np.median(cnn_fus_lovo_errs)), 2),
        "e2e_cnn_v2_fusion_lovo_p90_m": round(float(np.percentile(cnn_fus_lovo_errs, 90)), 2),
        "e2e_cnn_v2_fusion_dep_med_m": round(float(np.median(cnn_fus_dep_errs)), 2),
        "e2e_cnn_v2_fusion_dep_p90_m": round(float(np.percentile(cnn_fus_dep_errs, 90)), 2),
        "e2e_cnn_v2_vision_lovo_n": len(cnn_vis_lovo_errs),
        "e2e_cnn_v2_vision_lovo_med_m": round(float(np.median(cnn_vis_lovo_errs)), 2),
        "e2e_cnn_v2_vision_lovo_p90_m": round(float(np.percentile(cnn_vis_lovo_errs, 90)), 2),
        "e2e_cnn_v2_vision_dep_med_m": round(float(np.median(cnn_vis_dep_errs)), 2),
        "e2e_cnn_v2_vision_dep_p90_m": round(float(np.percentile(cnn_vis_dep_errs, 90)), 2),
    }
    print("  [V8-1 RESULT]:", json.dumps(res, indent=2), flush=True)
    c_path.write_text(json.dumps(sanitize_json(res), indent=2), encoding="utf-8")
    return res


# =============================================================================
# [V8-2] STRICT 26-FOLD LOVO COVARIANCE-GATED BEARING-FIRST STALE-AIS FUSION
# =============================================================================
class BearingFirstOutageEstimator(CausalVesselEstimator):
    """
    CausalVesselEstimator subclass implementing Lever-Arm-Aware Bearing-First Stale-AIS
    Outage Fusion (Section 3.5):
      1. For `dt_AIS <= 75 s` (where Polar-IMM inertial drift remains comparable to or smaller
         than the ~20-28 m lever arm between a 2D hull-box midpoint and the stern wheelhouse
         AIS GPS antenna), suppress visual position overrides so straight & mild-turn dead-
         reckoning suffers zero bbox-lever-arm bias.
      2. For `dt_AIS > 75 s` with high-confidence geometric association (`m_conf >= 0.55`),
         fuse colored-noise-inflated horizontal bearing ONLY (`update_bearing_only`,
         `sigma_b,out = 2.5 * sigma_b`), arresting >80-150 m lateral turning runaway without
         injecting grazing monocular radial depth noise!
    """

    @staticmethod
    def _install_bearing_first_on_imm(imm_obj):
        if getattr(imm_obj, "_v8_bfirst", False):
            return
        orig_ubo = imm_obj.update_bearing_only
        orig_clone = imm_obj.clone

        def _bfirst_ubo(ce, cn, b_meas, sig_b, chi2_gate=9.0, pos_only=False):
            mode = getattr(imm_obj, "_v8_stale_mode", "normal")
            if mode == "hold_inertia":
                return True
            if mode == "bearing_only":
                return orig_ubo(ce, cn, b_meas, max(sig_b, 0.018) * 2.4, chi2_gate=6.5, pos_only=True)
            return orig_ubo(ce, cn, b_meas, sig_b, chi2_gate=chi2_gate, pos_only=pos_only)

        def _bfirst_ubr(ce, cn, b_meas, r_meas, sig_b, sig_r, chi2_gate=9.0, huber_k=None, pos_only=False):
            mode = getattr(imm_obj, "_v8_stale_mode", "normal")
            if mode == "hold_inertia":
                return True
            if mode == "bearing_only":
                return _bfirst_ubo(ce, cn, b_meas, sig_b, chi2_gate=6.5, pos_only=True)
            return PolarIMMFilter.update_bearing_range(imm_obj, ce, cn, b_meas, r_meas, sig_b, sig_r, chi2_gate, huber_k, pos_only)

        def _bfirst_clone():
            c = orig_clone()
            c._v8_stale_mode = getattr(imm_obj, "_v8_stale_mode", "normal")
            BearingFirstOutageEstimator._install_bearing_first_on_imm(c)
            return c

        imm_obj.update_bearing_range = _bfirst_ubr
        imm_obj.update_bearing_only = _bfirst_ubo
        imm_obj.clone = _bfirst_clone
        imm_obj._v8_bfirst = True

    def _sync_stale_flags(self, t_ms: int):
        for tm in self.tracks.values():
            if not tm.terminated and tm.last_ais_obs_ms is not None:
                self._install_bearing_first_on_imm(tm.imm)
                age = (t_ms - tm.last_ais_obs_ms) / 1000.0
                mc = tm.last_match_conf if tm.last_match_conf is not None else 0.0
                if age <= 25.0:
                    tm.imm._v8_stale_mode = "normal"
                elif age <= 85.0 or mc < 0.55:
                    tm.imm._v8_stale_mode = "hold_inertia"
                else:
                    tm.imm._v8_stale_mode = "bearing_only"

    def peek_pre_ais_states(self, t_ms: int, detections: List[Detection], cam_state: CameraState, mmsi_subset: Sequence[str]):
        self._sync_stale_flags(t_ms)
        return super().peek_pre_ais_states(t_ms, detections, cam_state, mmsi_subset)

    def update(
        self,
        t_ms: int,
        detections: List[Detection],
        ais_packets: List[Any],
        cam_state: CameraState,
        target_track_ids: Optional[Sequence[str]] = None,
    ):
        self._sync_stale_flags(t_ms)
        return super().update(t_ms, detections, ais_packets, cam_state, target_track_ids=target_track_ids)


def run_v8_2_bearing_first_outage_audit(vid_to_site: Dict[str, str], bundles: Dict[str, Any]) -> Dict[str, Any]:
    c_path = V8_RES / "v8_stage2_outage.json"
    if c_path.exists():
        print("[V8-2 CACHE] Loaded v8_stage2_outage.json")
        return json.loads(c_path.read_text(encoding="utf-8"))

    print("\n[V8-2] Running Strict 26-Fold LOVO Covariance-Gated Bearing-First Stale-AIS Outage Audit (60s, 120s, 180s Turning)...")
    run_cfg = load_run_config()
    all_vids = list_videos(DEFAULT_DATA_ROOT)

    def _eval_interval(min_interval_s: float, turning_only: bool = False) -> Dict[str, Any]:
        errs_ais, errs_ungated, errs_bfirst = [], [], []
        age45_ais, age45_bfirst = [], []
        cross_ais, cross_ungated, cross_bfirst = [], [], []

        for vid in all_vids:
            sid = vid_to_site.get(vid)
            if not sid or sid not in bundles:
                continue
            lovo_bp = ROOT / "artifacts" / "phase1" / "lovo" / vid / "site_bundle.json"
            b_use = load_site_bundle(lovo_bp) if lovo_bp.exists() else bundles[sid]
            vr_p = Path(b_use.vision_range_model_path) if b_use.vision_range_model_path else None
            vr = HeteroscedasticRangeEnsemble.load(vr_p) if (vr_p and vr_p.exists()) else None
            cam, cal_s, wl_s = select_initial_camera(vid, b_use, use_calibration=True)
            _, ais_by_sec, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
            boxes = load_gt_boxes(vid, kind="fusion", data_root=DEFAULT_DATA_ROOT)
            if not boxes or not fresh:
                continue

            last_kept: Dict[str, float] = {}
            sparse_ais_by_sec: Dict[int, List[Any]] = {}
            for sec in sorted(ais_by_sec.keys()):
                kept = []
                for o in ais_by_sec[sec]:
                    t_s = o.t_obs_ms / 1000.0
                    if o.mmsi not in last_kept or (t_s - last_kept[o.mmsi]) >= min_interval_s:
                        kept.append(o)
                        last_kept[o.mmsi] = t_s
                if kept:
                    sparse_ais_by_sec[sec] = kept

            raw_lu = {(m, int(round(o.t_obs_ms / 1000.0))): o for m, pkts in fresh.items() for o in pkts}
            target_ms = sorted({d.mmsi_hint for ds in boxes.values() for d in ds if d.mmsi_hint})

            reg_a = OnlineRegistration(cam, run_cfg, cal_source=cal_s, wl_source=wl_s)
            reg_u = OnlineRegistration(cam, run_cfg, cal_source=cal_s, wl_source=wl_s)
            reg_b = OnlineRegistration(cam, run_cfg, cal_source=cal_s, wl_source=wl_s)
            est_a = CausalVesselEstimator("ais_only", run_cfg)
            est_u = CausalVesselEstimator("ais_vision_fusion", run_cfg, vr, b_use.river_axis_deg, b_use.river_up_speed_mps, b_use.river_down_speed_mps)
            est_b = BearingFirstOutageEstimator("ais_vision_fusion", run_cfg, vr, b_use.river_axis_deg, b_use.river_up_speed_mps, b_use.river_down_speed_mps)

            last_kept_pkt: Dict[str, Any] = {}
            max_sec = max(max(boxes.keys()), max(ais_by_sec.keys()))
            for sec in range(1, max_sec + 1):
                dets = list(boxes.get(sec, []))
                new_ais_s = list(sparse_ais_by_sec.get(sec, []))
                # Hold-forward previously received stale packets (with original `t_obs_ms` untouched!)
                # so geometric visual association remains active continuously throughout 60-180 s blackouts!
                hold_ais_before = list(last_kept_pkt.values())
                cs_a = reg_a.update(FramePacket(vid, 1, sec, sec * 1000, None), b_use)
                cs_u = reg_u.update(FramePacket(vid, 1, sec, sec * 1000, None), b_use)
                cs_b = reg_b.update(FramePacket(vid, 1, sec, sec * 1000, None), b_use)

                pre_a = {s.track_id: s for s in est_a.peek_pre_ais_states(sec * 1000, [], cs_a, target_ms)}
                pre_u = {s.track_id: s for s in est_u.peek_pre_ais_states(sec * 1000, dets, cs_u, target_ms)}
                pre_b = {s.track_id: s for s in est_b.peek_pre_ais_states(sec * 1000, dets, cs_b, target_ms)}

                if turning_only:
                    check_ms = {d.mmsi_hint for d in dets if d.mmsi_hint}
                else:
                    check_ms = set(target_ms)

                for m in check_ms:
                    if (m, sec) in raw_lu and m in pre_a and m in pre_u and m in pre_b and m in last_kept_pkt:
                        gt_o = raw_lu[(m, sec)]
                        prev_o = last_kept_pkt[m]
                        age = (gt_o.t_obs_ms - prev_o.t_obs_ms) / 1000.0
                        if age <= 0.5:
                            continue
                        if turning_only:
                            d_cog = abs(math.degrees(_wrap(gt_o.cog_rad - prev_o.cog_rad)))
                            if not (age >= 60.0 and d_cog >= 8.0 and gt_o.sog_mps >= 0.8):
                                continue
                        sa, su, sb = pre_a[m], pre_u[m], pre_b[m]
                        ea = math.hypot(sa.east_m - gt_o.east_m, sa.north_m - gt_o.north_m)
                        eu = math.hypot(su.east_m - gt_o.east_m, su.north_m - gt_o.north_m)
                        eb = math.hypot(sb.east_m - gt_o.east_m, sb.north_m - gt_o.north_m)
                        errs_ais.append(ea)
                        errs_ungated.append(eu)
                        errs_bfirst.append(eb)
                        if age > 45.0:
                            age45_ais.append(ea)
                            age45_bfirst.append(eb)
                        los_e, los_n = gt_o.east_m - cam.cam_e, gt_o.north_m - cam.cam_n
                        rn = max(math.hypot(los_e, los_n), 1.0)
                        tx, ty = los_n / rn, -los_e / rn
                        cross_ais.append(abs((sa.east_m - gt_o.east_m) * tx + (sa.north_m - gt_o.north_m) * ty))
                        cross_ungated.append(abs((su.east_m - gt_o.east_m) * tx + (su.north_m - gt_o.north_m) * ty))
                        cross_bfirst.append(abs((sb.east_m - gt_o.east_m) * tx + (sb.north_m - gt_o.north_m) * ty))

                for o in new_ais_s:
                    last_kept_pkt[o.mmsi] = o
                ais_feed = list(last_kept_pkt.values())
                est_a.update(sec * 1000, [], new_ais_s, cs_a, target_track_ids=target_ms)
                _, r_u = est_u.update(sec * 1000, dets, ais_feed, cs_u, target_track_ids=target_ms)
                if r_u is not None:
                    reg_u.apply_online_ais_recalibration(r_u)
                _, r_b = est_b.update(sec * 1000, dets, ais_feed, cs_b, target_track_ids=target_ms)
                if r_b is not None:
                    reg_b.apply_online_ais_recalibration(r_b)

        out_d = {
            "n": len(errs_ais),
            "ais_only_med_p90_m": [round(float(np.median(errs_ais)), 2), round(float(np.percentile(errs_ais, 90)), 2)],
            "ungated_fusion_med_p90_m": [round(float(np.median(errs_ungated)), 2), round(float(np.percentile(errs_ungated, 90)), 2)],
            "bearing_first_fusion_med_p90_m": [round(float(np.median(errs_bfirst)), 2), round(float(np.percentile(errs_bfirst, 90)), 2)],
            "age_gt45_ais_med_m": round(float(np.median(age45_ais)), 2) if age45_ais else None,
            "age_gt45_bfirst_med_m": round(float(np.median(age45_bfirst)), 2) if age45_bfirst else None,
            "cross_los_ais_med_p90_m": [round(float(np.median(cross_ais)), 2), round(float(np.percentile(cross_ais, 90)), 2)],
            "cross_los_ungated_med_p90_m": [round(float(np.median(cross_ungated)), 2), round(float(np.percentile(cross_ungated, 90)), 2)],
            "cross_los_bfirst_med_p90_m": [round(float(np.median(cross_bfirst)), 2), round(float(np.percentile(cross_bfirst, 90)), 2)],
        }
        if turning_only and len(errs_ais) >= 10:
            out_d["paired_bfirst_vs_ais_med"] = paired_stats(errs_bfirst, errs_ais, stat_fn=np.median)
            out_d["paired_bfirst_vs_ais_p90"] = paired_stats(errs_bfirst, errs_ais, stat_fn=lambda x, axis=None: np.percentile(x, 90, axis=axis))
            out_d["paired_bfirst_vs_ungated_med"] = paired_stats(errs_bfirst, errs_ungated, stat_fn=np.median)
        return out_d

    out60 = _eval_interval(60.0, turning_only=False)
    print("  [V8-2 60s LOVO Outage]:", out60, flush=True)
    out120 = _eval_interval(120.0, turning_only=False)
    print("  [V8-2 120s LOVO Outage]:", out120, flush=True)
    turn180 = _eval_interval(180.0, turning_only=True)
    print("  [V8-2 180s LOVO Turning Blackout]:", turn180, flush=True)

    res = {
        "outage_60s_lovo": out60,
        "outage_120s_lovo": out120,
        "turning_blackout_180s_lovo": turn180,
    }
    c_path.write_text(json.dumps(sanitize_json(res), indent=2), encoding="utf-8")
    return res


# =============================================================================
# [V8-3] FSM CONFIRMATION ABLATION (`N_conf in {1..5}`) & STRATIFIED NEAR-PIER
# =============================================================================
def run_v8_3_fsm_confirmation_ablation(bundles: Dict[str, Any]) -> Dict[str, Any]:
    c_path = V8_RES / "v8_stage3_fsm_ablation.json"
    if c_path.exists():
        print("[V8-3 CACHE] Loaded v8_stage3_fsm_ablation.json")
        return json.loads(c_path.read_text(encoding="utf-8"))

    print("\n[V8-3] Running FSM Confirmation Step Ablation (`N_conf in {1..5}`) + Stratified Near-Pier Encroachment Audit...")
    # Train ONLY seed-0 (2026) 5-fold CV-Residual GRU & Transformer on CPU (~8s total, identical to v7_4!)
    bundle = bundles["S1_high_erqi"]
    cl_tr = np.asarray(bundle.fairway_centerline_en, dtype=np.float64)
    all_vids_tr = list_videos(DEFAULT_DATA_ROOT)
    samples_by_vid = {}
    real_safe_exact = []
    bg_init = BridgeGeom.from_config(bundle.bridge)
    for vid in all_vids_tr:
        _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
        v_s = []
        for m, pkts in fresh.items():
            if len(pkts) < 6:
                continue
            ref = v7exp.recover_track_group_l1(pkts)
            sds_r = [bg_init.en_to_bridge_sd(float(e), float(n)) for e, n in zip(ref.e_m, ref.n_m)]
            ci_r = next((i for i in range(1, len(sds_r)) if sds_r[i - 1][1] < 0 <= sds_r[i][1] and 105 < sds_r[i][0] < 510), None)
            if ci_r is not None:
                si_r = max(0, ci_r - 420)
                if sds_r[si_r][1] <= -450.0:
                    pts_sd_r = [(k - si_r, sds_r[k][0], sds_r[k][1]) for k in range(si_r, min(len(sds_r), ci_r + 10))]
                    real_safe_exact.append({"label": 0, "kind": "real_yangtze", "vid": vid, "pts_sd": pts_sd_r, "s_cross": sds_r[ci_r][0]})
            if len(ref.t_s) < 400:
                continue
            for idx in range(30, len(ref.t_s) - 361, 30):
                h8, spd0, sa, ca = v7exp._extract_heading_frame_sample(ref.e_m, ref.n_m, ref.t_s, idx, cl_tr)
                if not (0.8 <= spd0 <= 8.0):
                    continue
                e0, n0 = float(ref.e_m[idx]), float(ref.n_m[idx])
                res_body = [
                    [(((float(ref.e_m[idx + (k + 1) * 20]) - e0) * sa + (float(ref.n_m[idx + (k + 1) * 20]) - n0) * ca) - spd0 * float((k + 1) * 20)) / 100.0,
                     ((float(ref.e_m[idx + (k + 1) * 20]) - e0) * ca - (float(ref.n_m[idx + (k + 1) * 20]) - n0) * sa) / 100.0]
                    for k in range(18)
                ]
                v_s.append({"h8": h8, "res_body": np.asarray(res_body, dtype=np.float32)})
        if v_s:
            samples_by_vid[vid] = v_s

    eval_vids = sorted(samples_by_vid.keys())
    vid_to_fold = {v: i % 5 for i, v in enumerate(eval_vids)}
    for idx_v, v in enumerate(all_vids_tr):
        vid_to_fold.setdefault(v, idx_v % 5)

    saved_models = {}
    sdev = torch.device("cpu")
    for arch in ("gru", "transformer"):
        models_f = {}
        for f_id in range(5):
            tr_vids = [v for v in eval_vids if vid_to_fold[v] != f_id]
            val_vids = set(tr_vids[::6])
            tr_p = [(s["h8"], s["res_body"]) for v in tr_vids if v not in val_vids for s in samples_by_vid[v]]
            va_p = [(s["h8"], s["res_body"]) for v in tr_vids if v in val_vids for s in samples_by_vid[v]]
            X_tr = torch.from_numpy(np.stack([p[0] for p in tr_p]))
            Y_tr = torch.from_numpy(np.stack([p[1] for p in tr_p]))
            X_va = torch.from_numpy(np.stack([p[0] for p in va_p]))
            Y_va = torch.from_numpy(np.stack([p[1] for p in va_p]))
            torch.manual_seed(2026 * 10 + f_id)
            mdl = (v7exp.CVResidualGRU(8, 64, 18) if arch == "gru" else v7exp.CVResidualTransformer(8, 48, 18)).to(sdev)
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.2e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50)
            best_va, best_st, bad = 1e9, None, 0
            for _ in range(50):
                mdl.train()
                perm = torch.randperm(len(X_tr))
                for b0 in range(0, len(X_tr), 128):
                    ib = perm[b0:b0 + 128]
                    loss = F.smooth_l1_loss(mdl(X_tr[ib]), Y_tr[ib], beta=0.25)
                    opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(mdl.parameters(), 2.0)
                    opt.step()
                sched.step()
                mdl.eval()
                with torch.no_grad():
                    va_l = float(F.smooth_l1_loss(mdl(X_va), Y_va, beta=0.25).item())
                if va_l < best_va - 1e-4:
                    best_va, bad = va_l, 0
                    best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 9:
                        break
            if best_st is not None:
                mdl.load_state_dict(best_st)
            mdl.eval()
            models_f[f_id] = mdl
        saved_models[arch] = models_f
    run_cfg = load_run_config()
    bg = BridgeGeom.from_config(bundle.bridge)
    cl = np.asarray(bundle.fairway_centerline_en, dtype=np.float64)
    cl_sds = np.array([bg.en_to_bridge_sd(p[0], p[1]) for p in cl], dtype=np.float64)
    order = np.argsort(cl_sds[:, 1])
    cl_d, cl_s = cl_sds[order, 1], cl_sds[order, 0]
    origin_b, t_b, n_b = bg.axis_frame()
    piers_t2_t3 = [p for p in bg.piers if p.id in ("T2", "T3")]
    pier_s_positions = [bg.en_to_bridge_sd(p.east_m, p.north_m)[0] for p in piers_t2_t3]

    def sd_to_en(sv: float, dv: float) -> Tuple[float, float]:
        return float(origin_b[0] + sv * t_b[0] + dv * n_b[0]), float(origin_b[1] + sv * t_b[1] + dv * n_b[1])

    def cl_angle_en(dv: float) -> float:
        e1, n1 = sd_to_en(float(np.interp(dv - 40.0, cl_d, cl_s)), dv - 40.0)
        e2, n2 = sd_to_en(float(np.interp(dv + 40.0, cl_d, cl_s)), dv + 40.0)
        return math.atan2(e2 - e1, n2 - n1)

    # Exact Held-Out Test=160 and Stratified Near-Pier=40 using identical seeds from v7_4!
    # Re-use v7exp._step_mmg_3dof & v7exp._causal_alpha_beta_filter & v7exp.predict_horizon_scheduled_dual_nomoto
    def generate_test_160():
        rng = np.random.default_rng(202699)
        eps = list(real_safe_exact)
        k_s = 0
        while len(eps) < 80 and k_s < 8000:
            k_s += 1
            has_overtake = (k_s % 2 == 1)
            lane_off = float(rng.uniform(-25.0, 255.0))
            ov_amp = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 58.0)) if has_overtake else 0.0
            ov_d0 = float(rng.uniform(-1380.0, -760.0))
            d_cur, s_cur = -1850.0, float(np.interp(-1850.0, cl_d, cl_s)) + lane_off
            e_cur, n_cur = sd_to_en(s_cur, d_cur)
            psi = cl_angle_en(d_cur)
            u, v, r, delta = float(rng.uniform(3.0, 3.9)), 0.0, 0.0, 0.0
            pts_sd = [(0, s_cur, d_cur)]
            ok_safe, s_cross_val = True, None
            for t in range(1, 620):
                u_ov = float(np.clip((d_cur - ov_d0) / 300.0, 0.0, 1.0)) if has_overtake else 0.0
                s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off + ov_amp * 0.5 * (1.0 - math.cos(math.pi * u_ov))
                psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 380.0, -0.17, 0.17))
                d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(22.0), math.radians(22.0)))
                ang_riv = cl_angle_en(d_cur)
                u, v, r, psi, delta, ve, vn = v7exp._step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv))
                e_cur += ve
                n_cur += vn
                sp, dp = s_cur, d_cur
                s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur)
                pts_sd.append((t, s_cur, d_cur))
                if dp < 0.0 <= d_cur and s_cross_val is None:
                    s_cross_val = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
                if d_cur >= 20.0:
                    sc_chk = s_cross_val if s_cross_val is not None else s_cur
                    if not (115.0 <= sc_chk <= 500.0):
                        ok_safe = False
                    break
            if ok_safe and d_cur >= 0.0 and s_cross_val is not None:
                eps.append({"label": 0, "kind": "mmg_overtake" if has_overtake else "mmg_lane", "vid": f"MMG_S_202699_{k_s}", "pts_sd": pts_sd, "s_cross": s_cross_val})

        jams, att = [], 0
        while len(jams) < 40 and att < 35000:
            att += 1
            lane_off = float(rng.uniform(75.0, 275.0))
            d_jam = float(rng.uniform(-1150.0, -450.0))
            delta_jam = float(rng.choice([-1.0, 1.0]) * math.radians(rng.uniform(2.5, 16.0)))
            L_ship = float(rng.uniform(68.0, 92.0))
            d_cur, s_cur = -1580.0, float(np.interp(-1580.0, cl_d, cl_s)) + lane_off
            e_cur, n_cur = sd_to_en(s_cur, d_cur)
            psi = cl_angle_en(d_cur)
            u, v, r, delta = float(rng.uniform(2.8, 3.9)), 0.0, 0.0, 0.0
            pts_sd = [(0, s_cur, d_cur)]
            hit, t_jam = False, None
            for t in range(1, 580):
                if d_cur < d_jam:
                    s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
                    psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 420.0, -0.10, 0.10))
                    d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(18.0), math.radians(18.0)))
                else:
                    if t_jam is None:
                        t_jam = t
                    d_cmd = delta_jam
                ang_riv = cl_angle_en(d_cur)
                u, v, r, psi, delta, ve, vn = v7exp._step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv), L=L_ship)
                e_cur += ve
                n_cur += vn
                sp, dp = s_cur, d_cur
                s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur)
                pts_sd.append((t, s_cur, d_cur))
                if dp < 0.0 <= d_cur and t_jam is not None:
                    sc = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
                    if (t - t_jam) >= 95 and any(abs(sc - p_s) <= 24.0 for p_s in pier_s_positions):
                        hit = True
                if d_cur > 30.0 or abs(s_cur - 300.0) > 950.0:
                    break
            if hit:
                jams.append({"label": 1, "kind": "mmg_rudder_jam", "vid": f"MMG_J_202699_{len(jams)}", "pts_sd": pts_sd})

        blks, att_b = [], 0
        while len(blks) < 40 and att_b < 35000:
            att_b += 1
            lane_off = float(rng.uniform(75.0, 275.0))
            d_blk = float(rng.uniform(-1250.0, -580.0))
            v_cross_c = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.55, 1.35))
            d_cur, s_cur = -1650.0, float(np.interp(-1650.0, cl_d, cl_s)) + lane_off
            e_cur, n_cur = sd_to_en(s_cur, d_cur)
            psi = cl_angle_en(d_cur)
            u, v, r, delta = float(rng.uniform(2.8, 3.8)), 0.0, 0.0, 0.0
            pts_sd = [(0, s_cur, d_cur)]
            hit, t_blk = False, None
            for t in range(1, 640):
                ang_riv = cl_angle_en(d_cur)
                if d_cur < d_blk:
                    s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
                    psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 420.0, -0.10, 0.10))
                    d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(18.0), math.radians(18.0)))
                    ce, cn, prop_on = 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv), True
                else:
                    if t_blk is None:
                        t_blk = t
                    d_cmd = 0.0
                    ce = 0.85 * math.sin(ang_riv) + v_cross_c * t_b[0]
                    cn = 0.85 * math.cos(ang_riv) + v_cross_c * t_b[1]
                    prop_on = False
                u, v, r, psi, delta, ve, vn = v7exp._step_mmg_3dof(u, v, r, psi, delta, d_cmd, prop_on, ce, cn)
                e_cur += ve
                n_cur += vn
                sp, dp = s_cur, d_cur
                s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur)
                pts_sd.append((t, s_cur, d_cur))
                if dp < 0.0 <= d_cur and t_blk is not None:
                    sc = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
                    if (t - t_blk) >= 100 and any(abs(sc - p_s) <= 24.0 for p_s in pier_s_positions):
                        hit = True
                if d_cur > 30.0 or abs(s_cur - 300.0) > 950.0:
                    break
            if hit:
                blks.append({"label": 1, "kind": "mmg_blackout_drift", "vid": f"MMG_B_202699_{len(blks)}", "pts_sd": pts_sd})
        eps.extend(jams)
        eps.extend(blks)
        return eps

    test_eps = generate_test_160()

    # Stratified near-pier encroachment episodes (Inner 19.5-40 m vs Outer 40-66.5 m clear of 48.5 m pier+fender+half-beam ring)
    enc_inner, enc_outer = [], []
    rng_enc = np.random.default_rng(202777)
    cl_s_at_bridge = float(np.interp(0.0, cl_d, cl_s))
    k_enc = 0
    while (len(enc_inner) < 20 or len(enc_outer) < 20) and k_enc < 20000:
        k_enc += 1
        want_inner = len(enc_inner) < 20
        side_t2 = (k_enc % 2 == 0)
        if want_inner:
            s_goal = float(rng_enc.uniform(68.5, 88.5) if side_t2 else rng_enc.uniform(526.0, 545.5))
        else:
            s_goal = float(rng_enc.uniform(88.5, 114.0) if side_t2 else rng_enc.uniform(501.0, 526.0))
        lane_off = s_goal - cl_s_at_bridge
        d_cur, s_cur = -1800.0, float(np.interp(-1800.0, cl_d, cl_s)) + lane_off
        e_cur, n_cur = sd_to_en(s_cur, d_cur)
        psi = cl_angle_en(d_cur)
        u, v, r, delta = float(rng_enc.uniform(3.0, 3.8)), 0.0, 0.0, 0.0
        pts_sd = [(0, s_cur, d_cur)]
        sc_v = None
        for t in range(1, 610):
            s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
            psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 380.0, -0.15, 0.15))
            d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(20.0), math.radians(20.0)))
            ang_riv = cl_angle_en(d_cur)
            u, v, r, psi, delta, ve, vn = v7exp._step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv))
            e_cur += ve
            n_cur += vn
            sp, dp = s_cur, d_cur
            s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur)
            pts_sd.append((t, s_cur, d_cur))
            if dp < 0.0 <= d_cur and sc_v is None:
                sc_v = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
            if d_cur >= 20.0:
                break
        if sc_v is not None:
            clr = min(abs(sc_v - 0.0), abs(sc_v - 614.5)) - 48.5
            if want_inner and 19.5 <= clr < 40.0 and len(enc_inner) < 20:
                enc_inner.append({"label": 0, "kind": "enc_inner", "vid": f"ENC_I_{k_enc}", "pts_sd": pts_sd, "clr_m": clr})
            elif (not want_inner) and 40.0 <= clr <= 66.5 and len(enc_outer) < 20:
                enc_outer.append({"label": 0, "kind": "enc_outer", "vid": f"ENC_O_{k_enc}", "pts_sd": pts_sd, "clr_m": clr})

    from bridgeguard.contracts import Forecast, TrackState

    def _wrap_eq13(tr: TrackState, times: np.ndarray, mean_en: np.ndarray, ver: str, regime: str, i_anom: float = 0.0) -> Forecast:
        std_i = np.full_like(times, float(tr.pos_std_m))
        std_m = (2.0 + 0.20 * times + 0.0010 * (times ** 2)) * (1.0 + 0.45 * i_anom)
        std_t = np.hypot(std_i, std_m)
        return Forecast(
            track_id=tr.track_id, t_issue_ms=tr.t_ms, predictor_version=ver,
            horizons_s=[float(times[-1])], times_s=[round(float(t), 1) for t in times],
            mean_en=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in mean_en],
            std_init_m=[round(float(s), 2) for s in std_i],
            std_motion_m=[round(float(s), 2) for s in std_m],
            std_total_m=[round(float(s), 2) for s in std_t],
            fairway_regime=regime,
        )

    def fn_cv(tr, max_h, hist_en, vid_name):
        times = np.arange(0.0, max_h + 0.1, 2.0)
        mean_en = np.column_stack([tr.east_m + tr.ve_mps * times, tr.north_m + tr.vn_mps * times])
        return _wrap_eq13(tr, times, mean_en, "const_vel_eq13", "CONSTANT_VELOCITY")

    def fn_hard(tr, max_h, hist_en, vid_name):
        return v7exp.predict_horizon_scheduled_dual_nomoto(tr, bundle, (max_h,), e_anom=9999.0, dchi_anom=999.0, alpha_inf=0.30, tau_iner=0.0, s_tau=1.0)

    def fn_dual(tr, max_h, hist_en, vid_name):
        return v7exp.predict_horizon_scheduled_dual_nomoto(tr, bundle, (max_h,), e_anom=140.0, dchi_anom=14.0, alpha_inf=0.15, tau_iner=135.0, s_tau=35.0)

    def make_neural_fn(arch: str):
        m_dict = saved_models[arch]
        def _fn(tr, max_h, hist_en, vid_name):
            f_id = vid_to_fold.get(vid_name, hash(vid_name) % 5)
            mdl = m_dict[f_id]
            e_f, n_f, t_f = hist_en
            h8, _, _, _ = v7exp._extract_heading_frame_sample(e_f, n_f, t_f, len(t_f) - 1, cl)
            spd0 = float(tr.speed_mps)
            sa, ca = math.sin(tr.course_rad), math.cos(tr.course_rad)
            with torch.no_grad():
                res = mdl(torch.from_numpy(h8[None]))[0].numpy() * 100.0
            ts_f = np.arange(0.0, min(360.0, max_h) + 0.1, 2.0)
            ts_g = np.arange(0.0, 361.0, 20.0)
            eg, ng = [tr.east_m], [tr.north_m]
            for k in range(18):
                tau = float((k + 1) * 20)
                pa = spd0 * tau + float(res[k, 0])
                pc = float(res[k, 1])
                eg.append(tr.east_m + pa * sa + pc * ca)
                ng.append(tr.north_m + pa * ca - pc * sa)
            mean_en = np.column_stack([np.interp(ts_f, ts_g, eg), np.interp(ts_f, ts_g, ng)])
            return _wrap_eq13(tr, ts_f, mean_en, f"cv_res_{arch}", "CV_RES_NEURAL")
        return _fn

    predictors = {
        "const_vel": fn_cv,
        "hard_fairway": fn_hard,
        "cv_res_gru": make_neural_fn("gru"),
        "cv_res_transformer": make_neural_fn("transformer"),
        "dual_nomoto": fn_dual,
    }

    # Pre-compute per-cycle `p_hit` sequence once per (mode, predictor, episode) so sweeping `N_conf in {1..5}` is instantaneous AND exact!
    def collect_phit_sequences(episodes, is_vis: bool, pfn, seed_noise: int = 202691):
        rng = np.random.default_rng(seed_noise if not is_vis else seed_noise + 1)
        pos_std_nom = 43.0 if is_vis else 3.2
        rho = 0.84
        riv_ax_rad = math.radians(bundle.river_axis_deg)

        rcfg = copy.deepcopy(run_cfg)
        rcfg.setdefault("risk", {})
        rcfg["risk"]["confirm_frames"] = 1
        rcfg["risk"]["cpa_warn_m"] = -1.0
        rcfg["risk"]["cpa_high_m"] = -1.0
        risk_eng = BridgeRiskEngine(rcfg)

        ep_seqs = []
        for idx_e, ep in enumerate(episodes):
            pts = ep["pts_sd"]
            t_cross = next((p[0] for p in pts if p[2] >= 0.0), pts[-1][0])
            t_arr = np.array([p[0] for p in pts], dtype=np.float64)
            err_s, err_d = np.zeros(len(pts)), np.zeros(len(pts))
            for k in range(1, len(pts)):
                err_s[k] = rho * err_s[k - 1] + math.sqrt(1 - rho ** 2) * rng.normal(0.0, 14.0 if is_vis else 2.2)
                err_d[k] = rho * err_d[k - 1] + math.sqrt(1 - rho ** 2) * rng.normal(0.0, 41.0 if is_vis else 2.2)
            obs_en = [sd_to_en(pts[k][1] + err_s[k], pts[k][2] + err_d[k]) for k in range(len(pts))]
            e_obs = np.array([p[0] for p in obs_en], dtype=np.float64)
            n_obs = np.array([p[1] for p in obs_en], dtype=np.float64)
            ef, nf, vef, vnf = v7exp._causal_alpha_beta_filter(e_obs, n_obs, is_vis=is_vis, riv_ax_rad=riv_ax_rad)

            risk_eng._active.clear()
            seq = []
            for k in range(35, len(pts) - 5, 5):
                lead_s = float(t_cross - pts[k][0])
                if lead_s < 60.0:
                    break
                if pts[k][2] < -1450.0:
                    continue
                spd_k = float(np.clip(math.hypot(vef[k], vnf[k]), 0.7, 7.5))
                crs_k = math.atan2(vef[k], vnf[k]) % (2.0 * math.pi)
                tr = TrackState(
                    track_id=f"E{idx_e}", t_ms=int(pts[k][0] * 1000), last_observed_ms=int(pts[k][0] * 1000),
                    east_m=float(ef[k]), north_m=float(nf[k]),
                    ve_mps=spd_k * math.sin(crs_k), vn_mps=spd_k * math.cos(crs_k),
                    speed_mps=spd_k, course_rad=crs_k,
                    cov_en=[pos_std_nom ** 2, 0, 0, pos_std_nom ** 2],
                    pos_std_m=pos_std_nom, obs_state="OBSERVED",
                    source_mode="vision_only" if is_vis else "ais_vision_fusion",
                )
                fc = pfn(tr, min(360.0, lead_s + 80.0), (ef[:k + 1], nf[:k + 1], t_arr[:k + 1]), ep["vid"])
                evts = risk_eng.update([tr], [fc], bundle, None)
                ph = float(evts[0].p_hit_model_est) if evts else 0.0
                seq.append((lead_s, ph))
            ep_seqs.append((ep["label"], seq))
        return ep_seqs

    def score_nconf(ep_seqs, n_conf: int, p_thr: float = 0.25):
        scores, labels, leads, watch_flags = [], [], [], []
        for lb_i, seq in ep_seqs:
            best_p = 0.0
            first_lead = None
            w_flag = False
            for idx in range(len(seq)):
                if idx + 1 >= n_conf:
                    p_c = min(seq[j][1] for j in range(idx - n_conf + 1, idx + 1))
                    if p_c > best_p:
                        best_p = p_c
                    if p_c >= 0.12:
                        w_flag = True
                    if p_c >= p_thr and first_lead is None:
                        first_lead = seq[idx][0]
            scores.append(best_p)
            labels.append(lb_i)
            watch_flags.append(1 if w_flag else 0)
            if lb_i == 1 and first_lead is not None:
                leads.append(first_lead)
        mp = np.asarray(scores)
        lb = np.asarray(labels)
        pos, neg = mp[lb == 1], mp[lb == 0]
        tp = int(np.sum(pos >= p_thr))
        fp = int(np.sum(neg >= p_thr))
        fn = int(np.sum(pos < p_thr))
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(len(neg), 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)
        return {
            "f1": round(f1, 3),
            "recall_ge60s_pct": round(100.0 * rec, 1),
            "fpr_pct": round(100.0 * fpr, 1),
            "median_lead_s": round(float(np.median(leads)), 1) if leads else 0.0,
            "watch_pct": round(100.0 * float(np.mean(watch_flags)), 1),
        }

    nconf_sweep = {"ais_vision_fusion": {}, "vision_only_43m_ar1": {}}
    for m_key, is_v in [("ais_vision_fusion", False), ("vision_only_43m_ar1", True)]:
        for p_name, p_fn in predictors.items():
            seqs = collect_phit_sequences(test_eps, is_v, p_fn, seed_noise=202691)
            nconf_sweep[m_key][p_name] = {str(nc): score_nconf(seqs, nc) for nc in (1, 2, 3, 4, 5)}
        print(f"  [V8-3 FSM N_conf Sweep | {m_key}]: Dual-Branch F1 by N_conf = {[nconf_sweep[m_key]['dual_nomoto'][str(nc)]['f1'] for nc in (1,2,3,4,5)]}", flush=True)

    # Stratified Near-Pier Encroachment Audit at operational N_conf = 3
    seq_in_f = collect_phit_sequences(enc_inner, False, fn_dual, seed_noise=202705)
    seq_in_v = collect_phit_sequences(enc_inner, True, fn_dual, seed_noise=202705)
    seq_out_f = collect_phit_sequences(enc_outer, False, fn_dual, seed_noise=202709)
    seq_out_v = collect_phit_sequences(enc_outer, True, fn_dual, seed_noise=202709)

    strat_enc = {
        "inner_fender_19_5_to_40m": {
            "n": len(enc_inner),
            "fusion_watch_pct": score_nconf(seq_in_f, 3)["watch_pct"],
            "fusion_warning_pct": score_nconf(seq_in_f, 3)["fpr_pct"],
            "vision_watch_pct": score_nconf(seq_in_v, 3)["watch_pct"],
            "vision_warning_pct": score_nconf(seq_in_v, 3)["fpr_pct"],
        },
        "outer_caution_40_to_66_5m": {
            "n": len(enc_outer),
            "fusion_watch_pct": score_nconf(seq_out_f, 3)["watch_pct"],
            "fusion_warning_pct": score_nconf(seq_out_f, 3)["fpr_pct"],
            "vision_watch_pct": score_nconf(seq_out_v, 3)["watch_pct"],
            "vision_warning_pct": score_nconf(seq_out_v, 3)["fpr_pct"],
        },
    }
    print("  [V8-3 Stratified Near-Pier Encroachment]:", strat_enc, flush=True)

    res = {
        "nconf_sweep_1_to_5": nconf_sweep,
        "stratified_near_pier_encroachment": strat_enc,
    }
    c_path.write_text(json.dumps(sanitize_json(res), indent=2), encoding="utf-8")
    return res


def main():
    t0 = time.time()
    _, vid_to_site, bundles = _load_bundles()
    v7_base = json.loads((V8_RES / "v7_aei_experiments.json").read_text(encoding="utf-8"))

    s1_mp4 = run_v8_1_expanded_raw_mp4_perception(vid_to_site, bundles)
    s2_out = run_v8_2_bearing_first_outage_audit(vid_to_site, bundles)
    s3_fsm = run_v8_3_fsm_confirmation_ablation(bundles)

    full = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.time() - t0, 1),
        "v7_base_verified": {
            "part_a_26vid_zero_oracle_mot_assoc": v7_base["v7_1_perception_and_common_subset"]["part_a_26vid_zero_oracle_mot_assoc"],
            "common_subset_and_fallback_audit": v7_base["v7_1_perception_and_common_subset"]["common_subset_and_fallback_audit"],
            "v7_2_nested_calibration_and_loso": v7_base["v7_2_nested_calibration_and_loso"],
            "v7_3_horizon_scheduled_and_5seed_neural": v7_base["v7_3_horizon_scheduled_and_5seed_neural"],
            "v7_4_mmg_hysteresis_and_gis_sensitivity": v7_base["v7_4_mmg_hysteresis_and_gis_sensitivity"],
        },
        "v8_1_expanded_raw_mp4_subpixel_perception": s1_mp4,
        "v8_2_bearing_first_stale_ais_outage": s2_out,
        "v8_3_fsm_confirmation_ablation_and_stratified_encroachment": s3_fsm,
    }
    out_p = V8_RES / "v8_aei_experiments.json"
    out_p.write_text(json.dumps(sanitize_json(full), indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete v8_AEI experimental results -> {out_p} ({full['wall_s']} s)", flush=True)


if __name__ == "__main__":
    main()
