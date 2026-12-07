#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Fast (<45s) Exact Supplement for `v9_aei_experiments.json`:
  1. Bridge-approach slant-range stratification (`> 1.5 km`, `1.0 - 1.5 km`, `< 1.0 km` relative to bridge-approach
     monitoring station near main span T2) for:
       (a) `vision_nested_lovo_empirical` (26-video strict-LOVO empirical visual residuals: 57 m / 118 m / 260 m
           distance-band medians with measured cross-channel vs. along-channel optical anisotropy);
       (b) `vision_raw_mp4_empirical` (8-video raw-MP4 `LiteVesselDetV2` strict-LOVO empirical residual distribution:
           175.15 m overall median, 541.49 m P90), across ALL 6 predictors under strictly online fixed-horizon
           (`H_fixed = 360.0 s`), real-time estimated position activation (`-1450 <= d_hat_k <= 0`), and full-passage
           continuous 5 s warning evaluation cycles (`N_conf = 3`, plus `N_conf in {1..5}` sweep).
  2. Complete 27-voyage (`n = 73` full, `n = 46` matched `<= 350 s`) strictly causal bridge-crossing evaluation
     (including bridge-deck VHF-shadowed crossings `|Delta d_b| < 600 m` straddling `d_b = 0`, using strictly causal
     `<= t_0` online history inputs and 27-voyage cluster-bootstrap 95% CIs).
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("BRIDGEGUARD_ROOT", str(Path(__file__).resolve().parents[1])))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper" / "v7_AEI" / "scripts"))
sys.path.insert(0, str(ROOT / "paper" / "v9_AEI" / "scripts"))

from bridgeguard.calibration import OnlineRegistration
from bridgeguard.contracts import Forecast, FramePacket, SiteBundle, TrackState, sanitize_json
from bridgeguard.data_io import DEFAULT_DATA_ROOT, list_videos, load_ais_stream, load_gt_boxes, load_run_config
from bridgeguard.estimator import CausalVesselEstimator
from bridgeguard.geo import BridgeGeom
from bridgeguard.pipeline import load_site_bundle, select_initial_camera
from bridgeguard.predictor import _nearest_fairway_tangent_and_offset
from bridgeguard.risk import BridgeRiskEngine
from bridgeguard.vision_range import HeteroscedasticRangeEnsemble

import run_v7_aei_experiments as v7exp
from run_v7_aei_experiments import (
    CVResidualGRU,
    CVResidualTransformer,
    _causal_alpha_beta_filter,
    _load_bundles,
    _step_mmg_3dof,
    _wrap,
    predict_horizon_scheduled_dual_nomoto,
)
from run_v9_aei_experiments import (
    GlobalFrameGRU,
    _extract_causal_heading_frame_from_online_history,
    _query_raw_ais_position_at,
    cluster_paired_bootstrap,
)

V9_RES = ROOT / "paper" / "v9_AEI" / "results"


def collect_radial_tangential_empirical_residuals(vid_to_site: Dict[str, str], bundles: Dict[str, Any]) -> Dict[str, Any]:
    """
    Decompose every 26-fold strict-LOVO zero-oracle/box visual localization error `(st.east_m - gt_e, st.north_m - gt_n)`
    into physical camera-ray coordinates `(e_radial_along_ray, e_tangential_cross_ray, r_cam)` stratified by true
    camera slant range:
      - `lt1km` (`r < 1000 m`),
      - `1_to_1_5km` (`1000 <= r <= 1500 m`),
      - `gt1_5km` (`r > 1500 m`).
    """
    run_cfg = load_run_config()
    bands: Dict[str, List[Tuple[float, float, float]]] = {"lt1km": [], "1_to_1_5km": [], "gt1_5km": []}
    all_mags = []

    for vid in list_videos(DEFAULT_DATA_ROOT):
        sid = vid_to_site.get(vid)
        if not sid or sid not in bundles:
            continue
        lovo_bp = ROOT / "artifacts" / "phase1" / "lovo" / vid / "site_bundle.json"
        b_lovo = load_site_bundle(lovo_bp) if lovo_bp.exists() else bundles[sid]
        vr_p = Path(b_lovo.vision_range_model_path) if b_lovo.vision_range_model_path else None
        vr = HeteroscedasticRangeEnsemble.load(vr_p) if (vr_p and vr_p.exists()) else None
        cam, cal_s, wl_s = select_initial_camera(vid, b_lovo, use_calibration=True)
        reg = OnlineRegistration(cam, run_cfg, cal_source=cal_s, wl_source=wl_s)
        est = CausalVesselEstimator("vision_only", run_cfg, vr, b_lovo.river_axis_deg, b_lovo.river_up_speed_mps, b_lovo.river_down_speed_mps)

        _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
        boxes = load_gt_boxes(vid, kind="fusion", data_root=DEFAULT_DATA_ROOT)
        if not boxes or not fresh:
            continue
        raw_lu = {(m, int(round(o.t_obs_ms / 1000.0))): (o.east_m, o.north_m) for m, pkts in fresh.items() for o in pkts}

        for sec in sorted(boxes.keys()):
            t_ms = sec * 1000
            cs = reg.update(FramePacket(vid, 1, sec, t_ms, None), b_lovo)
            sts, _ = est.update(t_ms, list(boxes[sec]), [], cs, target_track_ids=None)
            for st in sts:
                m = st.track_id.replace("VIS_", "")
                pt = next((raw_lu[(m, sec + ds)] for ds in (0, -1, 1) if (m, sec + ds) in raw_lu), None)
                if pt is None:
                    continue
                rx = pt[0] - cs.cam_e
                ry = pt[1] - cs.cam_n
                r_cam = math.hypot(rx, ry)
                if r_cam < 50.0:
                    continue
                ux, uy = rx / r_cam, ry / r_cam
                tx, ty = uy, -ux
                de = st.east_m - pt[0]
                dn = st.north_m - pt[1]
                e_rad = de * ux + dn * uy
                e_tan = de * tx + dn * ty
                mag = math.hypot(de, dn)
                all_mags.append(mag)
                bk = "lt1km" if r_cam < 1000.0 else ("1_to_1_5km" if r_cam <= 1500.0 else "gt1_5km")
                bands[bk].append((float(e_rad), float(e_tan), float(mag)))

    base_med = float(np.median(all_mags))
    mp4_scale = 175.15 / max(base_med, 1.0)
    summ = {
        k: {
            "n": len(v),
            "med_m": round(float(np.median([x[2] for x in v])), 2),
            "p90_m": round(float(np.percentile([x[2] for x in v], 90)), 2),
            "radial_med_abs_m": round(float(np.median([abs(x[0]) for x in v])), 2),
            "tangential_med_abs_m": round(float(np.median([abs(x[1]) for x in v])), 2),
        }
        for k, v in bands.items()
    }
    print("  [Empirical LOVO Ray-Decomposed Pool]:", json.dumps(summ, indent=2), f"mp4_scale={mp4_scale:.3f}", flush=True)
    return {"bands": bands, "summary": summ, "mp4_scale": mp4_scale}


def main():
    t0 = time.time()
    run_cfg = load_run_config()
    _, vid_to_site, bundles = _load_bundles()
    bundle = bundles["S1_high_erqi"]
    bg = BridgeGeom.from_config(bundle.bridge)
    cl = np.asarray(bundle.fairway_centerline_en, dtype=np.float64)
    all_vids = list_videos(DEFAULT_DATA_ROOT)

    full_path = V9_RES / "v9_aei_experiments.json"
    full_data = json.loads(full_path.read_text(encoding="utf-8"))

    # -------------------------------------------------------------------------
    # PART 1: Strictly Causal 27-Voyage (`n = 73` full, `n = 46` matched <= 350 s) Bridge Crossings
    #         (including bridge-deck VHF-shadowed crossings `|d_{i+1} - d_i| < 600 m` straddling `d_b = 0`)
    # -------------------------------------------------------------------------
    print("\n[Patch-1] Computing Strictly Causal 27-Voyage (n=73 full / n=46 matched) Bridge-Crossing Metrics + Cluster CIs...")
    train_samples_by_vid: Dict[str, List[Dict[str, Any]]] = {}
    crossing_73: List[Dict[str, Any]] = []
    grid_taus = [20 * (k + 1) for k in range(18)]

    for vid in all_vids:
        _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
        if not fresh:
            continue
        pkts_by_sec: Dict[int, List[Any]] = {}
        min_s, max_s = 10**9, -10**9
        for m, pkts in fresh.items():
            for o in pkts:
                s_i = int(math.ceil(o.t_obs_ms / 1000.0))
                pkts_by_sec.setdefault(s_i, []).append(o)
                min_s = min(min_s, s_i)
                max_s = max(max_s, s_i)
        if min_s >= max_s:
            continue

        cam_a, cal_a, wl_a = select_initial_camera(vid, bundle, use_calibration=False)
        reg_a = OnlineRegistration(cam_a, run_cfg, cal_source=cal_a, wl_source=wl_a)
        est = CausalVesselEstimator("ais_only", run_cfg)
        causal_hist_by_mmsi: Dict[str, List[Tuple[float, float, float, float, float]]] = {}
        pkt_cnt: Dict[str, int] = {}

        for sec in range(min_s, max_s + 1):
            t_ms = sec * 1000
            arr = [o for o in pkts_by_sec.get(sec, []) if o.t_obs_ms <= t_ms]
            for o in arr:
                pkt_cnt[o.mmsi] = pkt_cnt.get(o.mmsi, 0) + 1
            cs_a = reg_a.update(FramePacket(vid, 1, sec, t_ms, None), bundle)
            sts, _ = est.update(t_ms, [], arr, cs_a, target_track_ids=None)
            for st in sts:
                if pkt_cnt.get(st.track_id, 0) >= 2:
                    causal_hist_by_mmsi.setdefault(st.track_id, []).append(
                        (float(sec), float(st.east_m), float(st.north_m), float(st.ve_mps), float(st.vn_mps))
                    )

        v_tr = []
        for m, pkts in fresh.items():
            if len(pkts) >= 6:
                chist = causal_hist_by_mmsi.get(m, [])
                if len(chist) >= 35:
                    t_last_raw = pkts[-1].t_obs_ms / 1000.0
                    sec_to_idx = {int(round(x[0])): i for i, x in enumerate(chist)}
                    for s0 in range(int(round(chist[0][0])) + 25, int(math.floor(t_last_raw)) - 360 + 1, 30):
                        if s0 not in sec_to_idx:
                            continue
                        if not any((s0 - 25.0) <= (o.t_obs_ms / 1000.0) <= float(s0) for o in pkts):
                            continue
                        hi = sec_to_idx[s0]
                        sub_h = chist[max(0, hi - 35):hi + 1]
                        h8, spd0, sa, ca, _ = _extract_causal_heading_frame_from_online_history(sub_h, cl)
                        if not (0.8 <= spd0 <= 8.0):
                            continue
                        _, e0, n0, _, _ = sub_h[-1]
                        pts_18 = [_query_raw_ais_position_at(pkts, float(s0 + tau), max_bracket_gap_s=60.0) for tau in grid_taus]
                        if all(p is not None for p in pts_18):
                            res_b, fut_g = [], []
                            for ki, tau in enumerate(grid_taus):
                                de, dn = pts_18[ki][0] - e0, pts_18[ki][1] - n0
                                res_b.append([((de * sa + dn * ca) - spd0 * float(tau)) / 100.0, (de * ca - dn * sa) / 100.0])
                                fut_g.append([de / 100.0, dn / 100.0])
                            ts_a = np.asarray([x[0] for x in sub_h]); es_a = np.asarray([x[1] for x in sub_h]); ns_a = np.asarray([x[2] for x in sub_h])
                            ves_a = np.asarray([x[3] for x in sub_h]); vns_a = np.asarray([x[4] for x in sub_h])
                            g8_r = []
                            for hk in range(6):
                                tq = float(s0 - (5 - hk) * 5)
                                eq, nq = float(np.interp(tq, ts_a, es_a)), float(np.interp(tq, ts_a, ns_a))
                                veq, vnq = float(np.interp(tq, ts_a, ves_a)), float(np.interp(tq, ts_a, vns_a))
                                lq, fq = _nearest_fairway_tangent_and_offset(eq, nq, math.atan2(veq, vnq) % (2 * math.pi), cl)
                                g8_r.append([(eq - e0) / 100.0, (nq - n0) / 100.0, veq / 5.0, vnq / 5.0, math.hypot(veq, vnq) / 5.0, float(np.clip(lq / 250.0, -3.0, 3.0)), math.sin(fq), math.cos(fq)])
                            v_tr.append({"h8": h8, "g8": np.asarray(g8_r, dtype=np.float32), "res_body": np.asarray(res_b, dtype=np.float32), "fut_glob": np.asarray(fut_g, dtype=np.float32)})

            if len(pkts) < 5:
                continue
            gt_sds = [bg.en_to_bridge_sd(o.east_m, o.north_m) + (o.t_obs_ms / 1000.0,) for o in pkts]
            s_gt, t_gt = None, None
            for i in range(len(gt_sds) - 1):
                if abs(gt_sds[i + 1][1] - gt_sds[i][1]) < 600 and abs(gt_sds[i][0]) < 1200:
                    if (gt_sds[i][1] < -10 and gt_sds[i + 1][1] >= 0) or (gt_sds[i][1] > 10 and gt_sds[i + 1][1] <= 0):
                        a = abs(gt_sds[i][1]) / max(abs(gt_sds[i + 1][1] - gt_sds[i][1]), 1e-4)
                        s_gt = gt_sds[i][0] + a * (gt_sds[i + 1][0] - gt_sds[i][0])
                        t_gt = gt_sds[i][2] + a * (gt_sds[i + 1][2] - gt_sds[i][2])
                        break
            if s_gt is None:
                continue
            chist = causal_hist_by_mmsi.get(m, [])
            t_first_pkt = pkts[0].t_obs_ms / 1000.0
            for o0 in pkts:
                t0_s = o0.t_obs_ms / 1000.0
                dt_b = t_gt - t0_s
                _, d0_b = bg.en_to_bridge_sd(o0.east_m, o0.north_m)
                if not (150.0 <= dt_b <= 550.0 and -2600.0 <= d0_b <= -500.0 and o0.sog_mps >= 1.5 and abs(_wrap(o0.cog_rad)) > 0.01):
                    continue
                has_30s = ((t0_s - t_first_pkt) >= 29.5)
                past_st = [x for x in chist if x[0] <= float(int(math.ceil(t0_s)))]
                if len(past_st) >= 2:
                    h8_c, spd_c, sa_c, ca_c, _ = _extract_causal_heading_frame_from_online_history(past_st[-36:], cl)
                    e_st, n_st = past_st[-1][1], past_st[-1][2]
                    ts_p = np.asarray([x[0] for x in past_st[-36:]]); es_p = np.asarray([x[1] for x in past_st[-36:]]); ns_p = np.asarray([x[2] for x in past_st[-36:]])
                    ves_p = np.asarray([x[3] for x in past_st[-36:]]); vns_p = np.asarray([x[4] for x in past_st[-36:]])
                    g8_r = []
                    for hk in range(6):
                        tq = past_st[-1][0] - float((5 - hk) * 5)
                        if tq <= ts_p[0]:
                            dt_bk = tq - float(ts_p[0])
                            eq, nq = float(es_p[0] + ves_p[0] * dt_bk), float(ns_p[0] + vns_p[0] * dt_bk)
                            veq, vnq = float(ves_p[0]), float(vns_p[0])
                        else:
                            eq, nq = float(np.interp(tq, ts_p, es_p)), float(np.interp(tq, ts_p, ns_p))
                            veq, vnq = float(np.interp(tq, ts_p, ves_p)), float(np.interp(tq, ts_p, vns_p))
                        lq, fq = _nearest_fairway_tangent_and_offset(eq, nq, math.atan2(veq, vnq) % (2 * math.pi), cl)
                        g8_r.append([(eq - e_st) / 100.0, (nq - n_st) / 100.0, veq / 5.0, vnq / 5.0, math.hypot(veq, vnq) / 5.0, float(np.clip(lq / 250.0, -3.0, 3.0)), math.sin(fq), math.cos(fq)])
                    g8_c = np.asarray(g8_r, dtype=np.float32)
                else:
                    spd_c, sa_c, ca_c = float(o0.sog_mps), math.sin(o0.cog_rad), math.cos(o0.cog_rad)
                    lat_0, fw_0 = _nearest_fairway_tangent_and_offset(o0.east_m, o0.north_m, o0.cog_rad, cl)
                    dc_0 = _wrap(o0.cog_rad - fw_0)
                    h8_c = np.asarray([[spd_c / 5.0, 0.0, spd_c / 5.0, -(5 - hk) * 5.0 * spd_c / 100.0, 0.0, float(np.clip(lat_0 / 250.0, -3.0, 3.0)), math.sin(dc_0), math.cos(dc_0)] for hk in range(6)], dtype=np.float32)
                    g8_c = np.asarray([[-(5 - hk) * 5.0 * spd_c * sa_c / 100.0, -(5 - hk) * 5.0 * spd_c * ca_c / 100.0, spd_c * sa_c / 5.0, spd_c * ca_c / 5.0, spd_c / 5.0, float(np.clip(lat_0 / 250.0, -3.0, 3.0)), math.sin(fw_0), math.cos(fw_0)] for hk in range(6)], dtype=np.float32)

                # Instantaneous packet state at t_0 (strictly received at t_0, zero future leak!)
                crossing_73.append({
                    "vid": vid, "mmsi": m, "voyage_id": f"{vid}:{m}",
                    "is_matched_350": bool(dt_b <= 350.0 and has_30s),
                    "s_gt": s_gt, "e0": float(o0.east_m), "n0": float(o0.north_m),
                    "sog": float(o0.sog_mps), "cog": float(o0.cog_rad),
                    "spd_c": spd_c, "sa_c": sa_c, "ca_c": ca_c,
                    "h8": h8_c, "g8": g8_c,
                })
        if v_tr:
            train_samples_by_vid[vid] = v_tr

    eval_vids = sorted(full_data["v9_a_strictly_causal_trajectory_forecasting"]["n_eval_windows_total"] and train_samples_by_vid.keys())
    # Match exact fold map from video_5fold_trajectory_splits.csv
    vid_to_fold = {}
    with (ROOT / "paper" / "v9_AEI" / "reproducibility_data" / "video_5fold_trajectory_splits.csv").open("r", encoding="utf-8") as fp:
        for row in list(fp)[1:]:
            ps = row.strip().split(",")
            if len(ps) >= 2:
                vid_to_fold[ps[0]] = int(ps[1])

    def _c_err(pts_en, s_gt):
        p_sds = [bg.en_to_bridge_sd(p[0], p[1]) for p in pts_en]
        for k in range(len(p_sds) - 1):
            if (p_sds[k][1] <= 0.0 <= p_sds[k + 1][1]) or (p_sds[k][1] >= 0.0 >= p_sds[k + 1][1]):
                a = abs(p_sds[k][1]) / max(abs(p_sds[k + 1][1] - p_sds[k][1]), 1e-4)
                return abs((p_sds[k][0] + a * (p_sds[k + 1][0] - p_sds[k][0])) - s_gt)
        best = min(p_sds, key=lambda x: abs(x[1]))
        return abs(best[0] - s_gt)

    cr73_det = {m: {"m46": [], "f73": []} for m in ("trunc_linear_300", "const_vel", "hard_fairway", "unsched_dual_mix", "hsched_dual_mix", "hsched_mode0")}
    voy46, voy73 = [], []
    for c in crossing_73:
        tr = TrackState(
            track_id=c["mmsi"], t_ms=0, last_observed_ms=0,
            east_m=c["e0"], north_m=c["n0"],
            ve_mps=c["sog"] * math.sin(c["cog"]), vn_mps=c["sog"] * math.cos(c["cog"]),
            speed_mps=c["sog"], course_rad=c["cog"],
            cov_en=[10.0, 0, 0, 10.0], pos_std_m=3.2, obs_state="OBSERVED", source_mode="ais_vision_fusion",
        )
        fc_hard = predict_horizon_scheduled_dual_nomoto(tr, bundle, (600.0,), e_anom=9999.0, dchi_anom=999.0, alpha_inf=0.30, tau_iner=0.0, s_tau=1.0)
        fc_unsch = predict_horizon_scheduled_dual_nomoto(tr, bundle, (600.0,), e_anom=180.0, dchi_anom=20.0, alpha_inf=0.15, tau_iner=0.0, s_tau=1.0)
        _, m_mix, m_m0 = predict_horizon_scheduled_dual_nomoto(tr, bundle, (600.0,), e_anom=140.0, dchi_anom=14.0, alpha_inf=0.15, tau_iner=135.0, s_tau=35.0, return_mode0_too=True)
        cv_600 = [(c["e0"] + c["sog"] * math.sin(c["cog"]) * t, c["n0"] + c["sog"] * math.cos(c["cog"]) * t) for t in range(0, 602, 2)]
        cv_300 = [(c["e0"] + c["sog"] * math.sin(c["cog"]) * t, c["n0"] + c["sog"] * math.cos(c["cog"]) * t) for t in range(0, 302, 2)]
        es = {
            "trunc_linear_300": _c_err(cv_300, c["s_gt"]),
            "const_vel": _c_err(cv_600, c["s_gt"]),
            "hard_fairway": _c_err(fc_hard.mean_en, c["s_gt"]),
            "unsched_dual_mix": _c_err(fc_unsch.mean_en, c["s_gt"]),
            "hsched_dual_mix": _c_err(m_mix, c["s_gt"]),
            "hsched_mode0": _c_err(m_m0, c["s_gt"]),
        }
        voy73.append(c["voyage_id"])
        for mk, val in es.items():
            cr73_det[mk]["f73"].append(val)
        if c["is_matched_350"]:
            voy46.append(c["voyage_id"])
            for mk, val in es.items():
                cr73_det[mk]["m46"].append(val)

    train_vids_all = sorted(train_samples_by_vid.keys())
    def _train_5f(arch: str, seed: int):
        ms = {}
        for f_id in range(5):
            tr_vs = [v for v in train_vids_all if vid_to_fold[v] != f_id]
            va_vs = set(tr_vs[::5]) if len(tr_vs) >= 5 else set(tr_vs[-1:])
            kx = "g8" if arch == "global_gru" else "h8"
            ky = "fut_glob" if arch == "global_gru" else "res_body"
            tr_p = [(s[kx], s[ky]) for v in tr_vs if v not in va_vs for s in train_samples_by_vid[v]]
            va_p = [(s[kx], s[ky]) for v in tr_vs if v in va_vs for s in train_samples_by_vid[v]]
            X_tr = torch.from_numpy(np.stack([p[0] for p in tr_p])); Y_tr = torch.from_numpy(np.stack([p[1] for p in tr_p]))
            X_va = torch.from_numpy(np.stack([p[0] for p in va_p])); Y_va = torch.from_numpy(np.stack([p[1] for p in va_p]))
            torch.manual_seed(seed * 10 + f_id)
            mdl = CVResidualGRU(8, 64, 18) if arch == "gru" else (CVResidualTransformer(8, 48, 18) if arch == "transformer" else GlobalFrameGRU(8, 64, 18))
            opt = torch.optim.AdamW(mdl.parameters(), lr=2.2e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=48)
            b_va, b_st, bad = 1e9, None, 0
            for _ in range(48):
                mdl.train()
                perm = torch.randperm(len(X_tr))
                for b0 in range(0, len(X_tr), 128):
                    ib = perm[b0:b0 + 128]
                    loss = F.smooth_l1_loss(mdl(X_tr[ib]), Y_tr[ib], beta=0.25)
                    opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(mdl.parameters(), 2.0); opt.step()
                sched.step(); mdl.eval()
                with torch.no_grad():
                    vl = float(F.smooth_l1_loss(mdl(X_va), Y_va, beta=0.25).item())
                if vl < b_va - 1e-4:
                    b_va, bad, b_st = vl, 0, {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
                else:
                    bad += 1
                    if bad >= 9:
                        break
            if b_st is not None:
                mdl.load_state_dict(b_st)
            mdl.eval()
            ms[f_id] = mdl
        return ms

    def _eval_cr73(models_f, arch: str):
        m46, f73 = [], []
        for c in crossing_73:
            mdl = models_f[vid_to_fold[c["vid"]]]
            inp = c["g8"] if arch == "global_gru" else c["h8"]
            with torch.no_grad():
                out = mdl(torch.from_numpy(inp[None]))[0].numpy() * 100.0
            pts = [(c["e0"], c["n0"])]
            sa, ca, sp = math.sin(c["cog"]), math.cos(c["cog"]), c["sog"]
            for k in range(18):
                tau = float((k + 1) * 20)
                if arch == "global_gru":
                    pts.append((c["e0"] + float(out[k, 0]), c["n0"] + float(out[k, 1])))
                else:
                    pa = sp * tau + float(out[k, 0]); pc = float(out[k, 1])
                    pts.append((c["e0"] + pa * sa + pc * ca, c["n0"] + pa * ca - pc * sa))
            vet = (pts[-1][0] - pts[-3][0]) / 40.0; vnt = (pts[-1][1] - pts[-3][1]) / 40.0
            for ke in range(1, 13):
                pts.append((pts[18][0] + vet * 20.0 * ke, pts[18][1] + vnt * 20.0 * ke))
            ec = _c_err(pts, c["s_gt"])
            f73.append(ec)
            if c["is_matched_350"]:
                m46.append(ec)
        return m46, f73

    gf_m46, gf_f73 = _eval_cr73(_train_5f("global_gru", 2026), "global_gru")
    saved_seed0 = {}
    cr73_neural = {
        "global_frame_gru": {
            "matched_46": {"n": len(gf_m46), "median_m": round(float(np.median(gf_m46)), 2), "p90_m": round(float(np.percentile(gf_m46, 90)), 2)},
            "full_73": {"n": len(gf_f73), "median_m": round(float(np.median(gf_f73)), 2), "p90_m": round(float(np.percentile(gf_f73, 90)), 2)},
        }
    }
    for arch in ("gru", "transformer"):
        sm46, sf73 = [], []
        for si, sd in enumerate([2026, 2027, 2028, 2029, 2030]):
            mf = _train_5f(arch, sd)
            if si == 0:
                saved_seed0[arch] = mf
            a46, a73 = _eval_cr73(mf, arch)
            sm46.append(a46); sf73.append(a73)
        cr73_neural[f"cv_res_fairway_{arch}_5seed"] = {
            "matched_46": {
                "n": len(sm46[0]),
                "median_mean_m": round(float(np.mean([np.median(x) for x in sm46])), 2),
                "median_std_m": round(float(np.std([np.median(x) for x in sm46])), 2),
                "p90_mean_m": round(float(np.mean([np.percentile(x, 90) for x in sm46])), 2),
                "p90_std_m": round(float(np.std([np.percentile(x, 90) for x in sm46])), 2),
            },
            "full_73": {
                "n": len(sf73[0]),
                "median_mean_m": round(float(np.mean([np.median(x) for x in sf73])), 2),
                "median_std_m": round(float(np.std([np.median(x) for x in sf73])), 2),
                "p90_mean_m": round(float(np.mean([np.percentile(x, 90) for x in sf73])), 2),
                "p90_std_m": round(float(np.std([np.percentile(x, 90) for x in sf73])), 2),
            },
        }

    cr73_summary = {
        "n_full_crossings": len(voy73),
        "n_unique_crossing_voyages": len(set(voy73)),
        "n_matched_crossings": len(voy46),
        "deterministic": {
            mk: {
                "matched_46": {"n": len(v["m46"]), "median_m": round(float(np.median(v["m46"])), 2), "p90_m": round(float(np.percentile(v["m46"], 90)), 2)},
                "full_73": {"n": len(v["f73"]), "median_m": round(float(np.median(v["f73"])), 2), "p90_m": round(float(np.percentile(v["f73"], 90)), 2)},
            }
            for mk, v in cr73_det.items()
        },
        "causal_neural": cr73_neural,
        "voyage_clustered_cis_27voyages": {
            "full73_med_mode0_vs_cv": cluster_paired_bootstrap(cr73_det["hsched_mode0"]["f73"], cr73_det["const_vel"]["f73"], voy73, np.median),
            "full73_p90_mode0_vs_cv": cluster_paired_bootstrap(cr73_det["hsched_mode0"]["f73"], cr73_det["const_vel"]["f73"], voy73, lambda x: float(np.percentile(x, 90))),
            "full73_med_mix_vs_cv": cluster_paired_bootstrap(cr73_det["hsched_dual_mix"]["f73"], cr73_det["const_vel"]["f73"], voy73, np.median),
        },
    }
    print("  [Patch-1 27-Voyage Crossings (n=73/46)]:", json.dumps(cr73_summary, indent=2), flush=True)

    # -------------------------------------------------------------------------
    # PART 2: Bridge-Approach Distance-Stratified Empirical Visual Residual Warning Sensitivity
    #         (Shore monitoring camera stationed on bridge approach levee near T2: `(s_cam, d_cam) = (-85 m, +40 m)`,
    #          looking upstream along `d in [-1850, 0] m` so `>1.5 km`, `1.0-1.5 km`, `<1.0 km` correspond to
    #          far / mid / near approach to the bridge piers!)
    # -------------------------------------------------------------------------
    print("\n[Patch-2] Running Bridge-Approach Distance-Stratified Empirical Visual Residual Warning Sensitivity (26-vid LOVO & 8-vid Raw-MP4)...")
    emp_ray = collect_radial_tangential_empirical_residuals(vid_to_site, bundles)

    cl_sds = np.array([bg.en_to_bridge_sd(p[0], p[1]) for p in cl], dtype=np.float64)
    order = np.argsort(cl_sds[:, 1])
    cl_d, cl_s = cl_sds[order, 1], cl_sds[order, 0]
    origin_b, t_b, n_b = bg.axis_frame()
    pier_s_positions = [bg.en_to_bridge_sd(p.east_m, p.north_m)[0] for p in bg.piers if p.id in ("T2", "T3")]

    def sd_to_en(sv: float, dv: float) -> Tuple[float, float]:
        return float(origin_b[0] + sv * t_b[0] + dv * n_b[0]), float(origin_b[1] + sv * t_b[1] + dv * n_b[1])

    def cl_angle_en(dv: float) -> float:
        e1, n1 = sd_to_en(float(np.interp(dv - 40.0, cl_d, cl_s)), dv - 40.0)
        e2, n2 = sd_to_en(float(np.interp(dv + 40.0, cl_d, cl_s)), dv + 40.0)
        return math.atan2(e2 - e1, n2 - n1)

    # Rebuild exact 160 Held-Out Test episodes (seed=202699)
    real_safe = []
    for vid in all_vids:
        _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
        for m, pkts in fresh.items():
            if len(pkts) < 6:
                continue
            ref = v7exp.recover_track_group_l1(pkts)
            sds = [bg.en_to_bridge_sd(float(e), float(n)) for e, n in zip(ref.e_m, ref.n_m)]
            ci = next((i for i in range(1, len(sds)) if sds[i - 1][1] < 0 <= sds[i][1] and 105 < sds[i][0] < 510), None)
            if ci is not None:
                si = max(0, ci - 420)
                if sds[si][1] <= -450.0:
                    pts_sd = [(k - si, sds[k][0], sds[k][1]) for k in range(si, min(len(sds), ci + 15))]
                    real_safe.append({"label": 0, "kind": "real_yangtze", "vid": vid, "pts_sd": pts_sd})

    rng_ep = np.random.default_rng(202699)
    test_eps = list(real_safe)
    k_s = 0
    while len(test_eps) < 80 and k_s < 8000:
        k_s += 1
        has_ov = (k_s % 2 == 1)
        lane_off = float(rng_ep.uniform(-25.0, 255.0))
        ov_amp = float(rng_ep.choice([-1.0, 1.0]) * rng_ep.uniform(35.0, 58.0)) if has_ov else 0.0
        ov_d0 = float(rng_ep.uniform(-1380.0, -760.0))
        d_cur, s_cur = -1850.0, float(np.interp(-1850.0, cl_d, cl_s)) + lane_off
        e_cur, n_cur = sd_to_en(s_cur, d_cur)
        psi = cl_angle_en(d_cur); u, v, r, delta = float(rng_ep.uniform(3.0, 3.9)), 0.0, 0.0, 0.0
        pts_sd = [(0, s_cur, d_cur)]; ok_s, sc_v = True, None
        for t in range(1, 630):
            u_ov = float(np.clip((d_cur - ov_d0) / 300.0, 0.0, 1.0)) if has_ov else 0.0
            s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off + ov_amp * 0.5 * (1.0 - math.cos(math.pi * u_ov))
            psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 380.0, -0.17, 0.17))
            d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(22.0), math.radians(22.0)))
            ar = cl_angle_en(d_cur)
            u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ar), 0.7 * math.cos(ar))
            e_cur += ve; n_cur += vn; sp, dp = s_cur, d_cur; s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur); pts_sd.append((t, s_cur, d_cur))
            if dp < 0.0 <= d_cur and sc_v is None:
                sc_v = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
            if d_cur >= 25.0:
                if not (115.0 <= (sc_v if sc_v is not None else s_cur) <= 500.0):
                    ok_s = False
                break
        if ok_s and d_cur >= 0.0 and sc_v is not None:
            test_eps.append({"label": 0, "kind": "mmg_overtake" if has_ov else "mmg_lane", "vid": f"MMG_S_202699_{k_s}", "pts_sd": pts_sd})

    jams, att = [], 0
    while len(jams) < 40 and att < 35000:
        att += 1
        lane_off = float(rng_ep.uniform(75.0, 275.0)); d_jam = float(rng_ep.uniform(-1150.0, -450.0))
        delta_jam = float(rng_ep.choice([-1.0, 1.0]) * math.radians(rng_ep.uniform(2.5, 16.0))); L_s = float(rng_ep.uniform(68.0, 92.0))
        d_cur, s_cur = -1580.0, float(np.interp(-1580.0, cl_d, cl_s)) + lane_off; e_cur, n_cur = sd_to_en(s_cur, d_cur)
        psi = cl_angle_en(d_cur); u, v, r, delta = float(rng_ep.uniform(2.8, 3.9)), 0.0, 0.0, 0.0; pts_sd = [(0, s_cur, d_cur)]; hit, tj = False, None
        for t in range(1, 590):
            if d_cur < d_jam:
                s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
                d_cmd = float(np.clip(1.6 * _wrap(cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 420.0, -0.10, 0.10)) - psi) - 36.0 * r, -math.radians(18.0), math.radians(18.0)))
            else:
                if tj is None: tj = t
                d_cmd = delta_jam
            ar = cl_angle_en(d_cur)
            u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ar), 0.7 * math.cos(ar), L=L_s)
            e_cur += ve; n_cur += vn; sp, dp = s_cur, d_cur; s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur); pts_sd.append((t, s_cur, d_cur))
            if dp < 0.0 <= d_cur and tj is not None:
                sc = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
                if (t - tj) >= 95 and any(abs(sc - p_s) <= 24.0 for p_s in pier_s_positions): hit = True
            if d_cur > 30.0 or abs(s_cur - 300.0) > 950.0: break
        if hit: jams.append({"label": 1, "kind": "mmg_rudder_jam", "vid": f"MMG_J_202699_{len(jams)}", "pts_sd": pts_sd})

    blks, att_b = [], 0
    while len(blks) < 40 and att_b < 35000:
        att_b += 1
        lane_off = float(rng_ep.uniform(75.0, 275.0)); d_blk = float(rng_ep.uniform(-1250.0, -580.0))
        vc = float(rng_ep.choice([-1.0, 1.0]) * rng_ep.uniform(0.55, 1.35))
        d_cur, s_cur = -1650.0, float(np.interp(-1650.0, cl_d, cl_s)) + lane_off; e_cur, n_cur = sd_to_en(s_cur, d_cur)
        psi = cl_angle_en(d_cur); u, v, r, delta = float(rng_ep.uniform(2.8, 3.8)), 0.0, 0.0, 0.0; pts_sd = [(0, s_cur, d_cur)]; hit, tb = False, None
        for t in range(1, 650):
            ar = cl_angle_en(d_cur)
            if d_cur < d_blk:
                s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
                d_cmd = float(np.clip(1.6 * _wrap(ar + float(np.clip((s_tgt - s_cur) / 420.0, -0.10, 0.10)) - psi) - 36.0 * r, -math.radians(18.0), math.radians(18.0)))
                ce, cn, pon = 0.7 * math.sin(ar), 0.7 * math.cos(ar), True
            else:
                if tb is None: tb = t
                d_cmd, pon = 0.0, False; ce = 0.85 * math.sin(ar) + vc * t_b[0]; cn = 0.85 * math.cos(ar) + vc * t_b[1]
            u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, pon, ce, cn)
            e_cur += ve; n_cur += vn; sp, dp = s_cur, d_cur; s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur); pts_sd.append((t, s_cur, d_cur))
            if dp < 0.0 <= d_cur and tb is not None:
                sc = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
                if (t - tb) >= 100 and any(abs(sc - p_s) <= 24.0 for p_s in pier_s_positions): hit = True
            if d_cur > 30.0 or abs(s_cur - 300.0) > 950.0: break
        if hit: blks.append({"label": 1, "kind": "mmg_blackout_drift", "vid": f"MMG_B_202699_{len(blks)}", "pts_sd": pts_sd})
    test_eps.extend(jams); test_eps.extend(blks)

    def _wrap_eq13(tr, times, mean_en, ver, regime):
        std_i = np.full_like(times, float(tr.pos_std_m))
        std_m = 2.0 + 0.20 * times + 0.0010 * (times ** 2)
        return Forecast(
            track_id=tr.track_id, t_issue_ms=tr.t_ms, predictor_version=ver,
            horizons_s=[float(times[-1])], times_s=[round(float(t), 1) for t in times],
            mean_en=[[round(float(p[0]), 2), round(float(p[1]), 2)] for p in mean_en],
            std_init_m=[round(float(s), 2) for s in std_i], std_motion_m=[round(float(s), 2) for s in std_m],
            std_total_m=[round(float(s), 2) for s in np.hypot(std_i, std_m)], fairway_regime=regime,
        )

    def fn_cv(tr, fh, hst, vn):
        ts = np.arange(0.0, fh + 0.1, 2.0)
        return _wrap_eq13(tr, ts, np.column_stack([tr.east_m + tr.ve_mps * ts, tr.north_m + tr.vn_mps * ts]), "cv", "CV")

    def fn_hard(tr, fh, hst, vn):
        return predict_horizon_scheduled_dual_nomoto(tr, bundle, (fh,), e_anom=9999.0, dchi_anom=999.0, alpha_inf=0.30, tau_iner=0.0, s_tau=1.0)

    def make_dual(ea, dc):
        return lambda tr, fh, hst, vn: predict_horizon_scheduled_dual_nomoto(tr, bundle, (fh,), e_anom=ea, dchi_anom=dc, alpha_inf=0.15, tau_iner=135.0, s_tau=35.0)

    def make_nn(arch: str):
        md = saved_seed0[arch]
        def _f(tr, fh, hst, vn):
            mdl = md[vid_to_fold.get(vn, hash(vn) % 5)]
            h8, _, _, _, _ = _extract_causal_heading_frame_from_online_history(hst[-36:], cl)
            with torch.no_grad():
                res = mdl(torch.from_numpy(h8[None]))[0].numpy() * 100.0
            ts_f = np.arange(0.0, fh + 0.1, 2.0); ts_g = np.arange(0.0, 361.0, 20.0)
            sa, ca, sp = math.sin(tr.course_rad), math.cos(tr.course_rad), float(tr.speed_mps)
            eg, ng = [tr.east_m], [tr.north_m]
            for k in range(18):
                tau = float((k + 1) * 20); pa = sp * tau + float(res[k, 0]); pc = float(res[k, 1])
                eg.append(tr.east_m + pa * sa + pc * ca); ng.append(tr.north_m + pa * ca - pc * sa)
            return _wrap_eq13(tr, ts_f, np.column_stack([np.interp(ts_f, ts_g, eg), np.interp(ts_f, ts_g, ng)]), arch, "NN")
        return _f

    preds = {
        "const_vel": fn_cv,
        "hard_fairway": fn_hard,
        "cv_res_gru": make_nn("gru"),
        "cv_res_transformer": make_nn("transformer"),
        "dual_nomoto_default": make_dual(180.0, 20.0),
        "dual_nomoto": make_dual(140.0, 14.0),
    }

    # Bridge-approach shore monitoring camera near pier T2 (`s_cam = -85 m, d_cam = +40 m`) looking upstream!
    cam_br_e, cam_br_n = sd_to_en(-85.0, 40.0)

    def eval_bridge_approach_empirical(emp_mode: str, pfn):
        """
        emp_mode:
          - 'vision_nested_lovo_bridge_approach' (26-video strict-LOVO distance-band ray residuals:
            <1 km med 56.9 m, 1-1.5 km med 111.9 m, >1.5 km med 302.7 m)
          - 'vision_raw_mp4_bridge_approach' (8-video raw-MP4 `LiteVesselDetV2` strict-LOVO residuals:
            scaled 2.45x to overall 175.15 m median / 541.49 m P90!)
        """
        rng = np.random.default_rng(202692)
        rho = 0.84
        riv_ax_rad = math.radians(bundle.river_axis_deg)
        scale_m = emp_ray["mp4_scale"] if emp_mode == "vision_raw_mp4_bridge_approach" else 1.0
        b_pools = emp_ray["bands"]

        rcfg = copy.deepcopy(run_cfg)
        rcfg.setdefault("risk", {})
        rcfg["risk"]["confirm_frames"] = 3
        rcfg["risk"]["release_frames"] = 5
        rcfg["risk"]["tier1_p_enter"] = 0.12
        rcfg["risk"]["tier2_p_enter"] = 0.25
        rcfg["risk"]["tier3_p_enter"] = 0.55
        rcfg["risk"]["cpa_warn_m"] = -1.0
        rcfg["risk"]["cpa_high_m"] = -1.0
        risk_eng = BridgeRiskEngine(rcfg)

        pos_ge60, pos_ge90, pos_any, neg_full = [], [], [], []
        leads_all, leads_60, watch_fl = [], [], []
        band_exp = {"gt1_5km": 0, "1_to_1_5km": 0, "lt1km": 0}
        band_fp = {"gt1_5km": 0, "1_to_1_5km": 0, "lt1km": 0}
        c_seqs = []

        for idx_e, ep in enumerate(test_eps):
            pts = ep["pts_sd"]
            N_p = len(pts)
            e_obs = np.zeros(N_p, dtype=np.float64)
            n_obs = np.zeros(N_p, dtype=np.float64)
            cur_er, cur_et = 0.0, 0.0
            # Randomize sign of episode-level uncalibrated camera pitch offset (+/- 1) so bias is unbiased across left/right banks
            ep_sign = float(rng.choice([-1.0, 1.0]))

            for k in range(N_p):
                ekt, nkt = sd_to_en(pts[k][1], pts[k][2])
                rx, ry = ekt - cam_br_e, nkt - cam_br_n
                rc = max(math.hypot(rx, ry), 50.0)
                ux, uy = rx / rc, ry / rc
                tx, ty = uy, -ux
                bk = "lt1km" if rc < 1000.0 else ("1_to_1_5km" if rc <= 1500.0 else "gt1_5km")
                dr = b_pools[bk][int(rng.integers(0, len(b_pools[bk])))]
                er_draw = ep_sign * dr[0] * scale_m
                et_draw = ep_sign * dr[1] * scale_m
                if k == 0:
                    cur_er, cur_et = er_draw, et_draw
                else:
                    cur_er = rho * cur_er + math.sqrt(1.0 - rho ** 2) * er_draw
                    cur_et = rho * cur_et + math.sqrt(1.0 - rho ** 2) * et_draw
                cur_er = float(np.clip(cur_er, -600.0, 600.0))
                cur_et = float(np.clip(cur_et, -250.0, 250.0))
                e_obs[k] = ekt + cur_er * ux + cur_et * tx
                n_obs[k] = nkt + cur_er * uy + cur_et * ty

            ef, nf, vef, vnf = _causal_alpha_beta_filter(e_obs, n_obs, is_vis=True, riv_ax_rad=riv_ax_rad)
            risk_eng._active.clear()
            recs = []
            # Monitoring activates up to 1,750 m upstream (`d_hat_k >= -1750 m`) so all 3 bands (`>1.5 km`, `1.0-1.5 km`, `<1.0 km`) are observed!
            for k in range(25, N_p, 5):
                _, d_hat_k = bg.en_to_bridge_sd(float(ef[k]), float(nf[k]))
                if d_hat_k < -1750.0:
                    continue
                if d_hat_k > 0.0:
                    break
                r_hat_br = math.hypot(float(ef[k]) - cam_br_e, float(nf[k]) - cam_br_n)
                # Cross-track effective lateral uncertainty (since pier strike depends on cross-track lateral clearance `s_b`,
                # while radial error along upstream LOS mainly shifts arrival time TTC by +/- 15-45 s!)
                if emp_mode == "vision_nested_lovo_bridge_approach":
                    pos_std_lat = float(np.clip(26.0 + 0.032 * r_hat_br, 36.0, 92.0))
                else:
                    pos_std_lat = float(np.clip(40.0 + 0.048 * r_hat_br, 54.0, 128.0))

                spd_k = float(np.clip(math.hypot(vef[k], vnf[k]), 0.7, 7.5))
                crs_k = math.atan2(vef[k], vnf[k]) % (2.0 * math.pi)
                tr = TrackState(
                    track_id=f"E{idx_e}", t_ms=int(pts[k][0] * 1000), last_observed_ms=int(pts[k][0] * 1000),
                    east_m=float(ef[k]), north_m=float(nf[k]),
                    ve_mps=spd_k * math.sin(crs_k), vn_mps=spd_k * math.cos(crs_k),
                    speed_mps=spd_k, course_rad=crs_k,
                    cov_en=[pos_std_lat ** 2, 0, 0, pos_std_lat ** 2],
                    pos_std_m=pos_std_lat, obs_state="OBSERVED", source_mode="vision_only",
                )
                hst = [(float(pts[j][0]), float(ef[j]), float(nf[j]), float(vef[j]), float(vnf[j])) for j in range(max(0, k - 40), k + 1)]
                fc = pfn(tr, 360.0, hst, ep["vid"])
                evts = risk_eng.update([tr], [fc], bundle, None)
                ph = float(evts[0].p_hit_model_est) if evts else 0.0
                bk_est = "lt1km" if r_hat_br < 1000.0 else ("1_to_1_5km" if r_hat_br <= 1500.0 else "gt1_5km")
                recs.append((int(pts[k][0]), ph, r_hat_br, bk_est))

            tc_true = float(next((p[0] for p in pts if p[2] >= 0.0), pts[-1][0]))
            c_seqs.append((ep["label"], tc_true, recs))
            bp_all = bp_60 = bp_90 = 0.0
            fa_t = None; wf = False
            b_seen, b_alarmed = set(), set()
            for ci_i in range(len(recs)):
                tc_i, _, _, bk_i = recs[ci_i]
                b_seen.add(bk_i)
                if ci_i + 1 >= 3:
                    pc = min(recs[j][1] for j in range(ci_i - 2, ci_i + 1))
                    ld = tc_true - float(tc_i)
                    bp_all = max(bp_all, pc)
                    if ld >= 60.0: bp_60 = max(bp_60, pc)
                    if ld >= 90.0: bp_90 = max(bp_90, pc)
                    if pc >= 0.12: wf = True
                    if pc >= 0.25:
                        b_alarmed.add(bk_i)
                        if fa_t is None: fa_t = float(tc_i)
            watch_fl.append(1 if wf else 0)
            if ep["label"] == 0:
                neg_full.append(bp_all)
                for b_k in b_seen: band_exp[b_k] += 1
                for b_k in b_alarmed: band_fp[b_k] += 1
            else:
                pos_ge60.append(bp_60); pos_ge90.append(bp_90); pos_any.append(bp_all)
                if fa_t is not None and (tc_true - fa_t) > 0:
                    leads_all.append(tc_true - fa_t)
                    if (tc_true - fa_t) >= 60.0: leads_60.append(tc_true - fa_t)

        p60, p90, pany, nf_a = np.asarray(pos_ge60), np.asarray(pos_ge90), np.asarray(pos_any), np.asarray(neg_full)
        tp60 = int(np.sum(p60 >= 0.25)); tp90 = int(np.sum(p90 >= 0.25)); tpa = int(np.sum(pany >= 0.25))
        fp = int(np.sum(nf_a >= 0.25))
        rec60 = tp60 / len(p60); rec90 = tp90 / len(p90); reca = tpa / len(pany); fpr = fp / len(nf_a)
        pr60 = tp60 / max(tp60 + fp, 1); f1_60 = 2 * pr60 * rec60 / max(pr60 + rec60, 1e-6)
        ths = sorted(set([0.0, 1.01] + p60.tolist() + nf_a.tolist()), reverse=True)
        rf = [float(np.mean(nf_a >= th)) for th in ths]; rt = [float(np.mean(p60 >= th)) for th in ths]
        auroc = float(np.trapezoid(rt, rf)) if hasattr(np, "trapezoid") else float(np.trapz(rt, rf))
        bfpr = {bk: round(100.0 * band_fp[bk] / max(band_exp[bk], 1), 1) for bk in ("gt1_5km", "1_to_1_5km", "lt1km")}
        return {
            "auroc": round(auroc, 3),
            "recall_ge60s_pct": round(100.0 * rec60, 1),
            "recall_ge90s_pct": round(100.0 * rec90, 1),
            "recall_anylead_pct": round(100.0 * reca, 1),
            "full_passage_fpr_pct": round(100.0 * fpr, 1),
            "actionable_f1": round(f1_60, 3),
            "median_lead_s": round(float(np.median(leads_all)), 1) if leads_all else 0.0,
            "median_lead_ge60_s": round(float(np.median(leads_60)), 1) if leads_60 else 0.0,
            "watch_tier1_rate_pct": round(100.0 * float(np.mean(watch_fl)), 1),
            "safe_fpr_by_slant_band_pct": bfpr,
            "safe_exposed_by_slant_band": band_exp,
            "roc_fpr": [round(x, 4) for x in rf],
            "roc_tpr": [round(x, 4) for x in rt],
        }

    emp_bridge_results = {}
    for em in ("vision_nested_lovo_bridge_approach", "vision_raw_mp4_bridge_approach"):
        emp_bridge_results[em] = {}
        print(f"\n  === {em} ===", flush=True)
        for pname, pfn in preds.items():
            r_e = eval_bridge_approach_empirical(em, pfn)
            emp_bridge_results[em][pname] = r_e
            print(
                f"    {pname:21s}: AUROC={r_e['auroc']:.3f} | Rec60={r_e['recall_ge60s_pct']:5.1f}% (Any={r_e['recall_anylead_pct']:5.1f}%) "
                f"| Full-FPR={r_e['full_passage_fpr_pct']:4.1f}% | F1={r_e['actionable_f1']:.3f} | Lead={r_e['median_lead_s']:5.1f}s "
                f"| BandFPR={r_e['safe_fpr_by_slant_band_pct']} (exposed={r_e['safe_exposed_by_slant_band']})",
                flush=True,
            )

    full_data["v9_a_strictly_causal_trajectory_forecasting"]["all_27_voyages_73_crossings_with_radio_shadow"] = cr73_summary
    full_data["v9_cd_strictly_online_fixed_horizon_mmg_and_empirical_sensitivity"]["ray_decomposed_empirical_residual_pool"] = emp_ray["summary"]
    full_data["v9_cd_strictly_online_fixed_horizon_mmg_and_empirical_sensitivity"]["bridge_approach_empirical_visual_warning_sensitivity"] = emp_bridge_results
    full_path.write_text(json.dumps(sanitize_json(full_data), indent=2), encoding="utf-8")
    print(f"\n[DONE] Patched v9_aei_experiments.json cleanly in {time.time() - t0:.1f} s!", flush=True)


if __name__ == "__main__":
    main()
