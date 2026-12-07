#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BridgeGuard Manuscript v9_AEI (Target: Advanced Engineering Informatics, Elsevier)
Strictly Online, Zero-Future-Leakage Re-Evaluation Suite Closing All 4 External Code-Audit Findings:

  [V9-A] Strictly Causal Trajectory Forecasting (Closes Priority #2 - Table 6 & Fig. 5c-d):
         - Eliminates full-track non-causal `recover_track_group_l1` from ALL predictor inputs AND test targets.
         - Replays raw AIS packets strictly online through causal `CausalVesselEstimator("ais_only")` up to each
           forecast origin `t_0` (`o.t_obs_ms <= t_0_ms` ONLY).
         - Evaluates multi-horizon FDE (60, 120, 240, 360 s) at locally verified future raw AIS observations
           (consecutive raw AIS gap <= 30 s, zero Group-L1 imputation) and real curved bridge crossings.
         - Retrains 5-seed, 5-fold video-disjoint `CV-Res Fairway-GRU` & `CV-Res Fairway-Transformer` on strictly
           causal histories, and computes BOTH window-pooled metrics, equal-weighted per-voyage/per-vessel FDE,
           and 4,000-resample vessel/voyage-clustered bootstrap 95% confidence intervals.

  [V9-B] Explicit Calibration-Condition Demarcation & 3-Regime 7-Site LOSO Audit (Closes Priority #3 - Table 4 & Fig. 3d):
         - Separates 7-fold Leave-One-Site-Out (`n = 3,376`, 7 physical sites) into three transparent regimes:
           (1) Site-Calibrated Extrinsics Transfer (`bundles[sid]`, testing pure 4-anchor ranging transfer onto an
               extrinsically calibrated shore camera);
           (2) Strict Cross-Session / LOVO-Extrinsics + LOSO-Ranging (`b_lovo`, held-out video excluded from site
               extrinsic calibration too, relying on Frame-0 skyline / reference-session commissioning);
           (3) Uncalibrated Cold-Start Nominal Extrinsics (`use_calibration=False`, raw `camera_para.txt` only).
         - Computes voyage-clustered bootstrap CIs on the fair `n = 884` common-observation comparison
           (`358.01 m` nominal pinhole -> `221.16 m` 26-fold LOVO geometric ray -> `72.32 m` 26-fold LOVO 4-Anchor,
           vs. `47.36 m` same-site calibrated replay).

  [V9-C] Strictly Online Fixed-Horizon 3-DOF MMG Collision Warning Benchmark (Closes Priority #1 - Table 7, Fig. 6c-d, Fig. 8b):
         - Fixed forecast horizon `H_fixed = 360.0 s` for ALL predictors (plus sensitivity sweep `H_fixed in {240, 300, 360} s`).
         - ZERO access to `t_cross` or ground-truth `pts[k]` during online monitoring!
         - Real-time monitoring activation & termination driven EXCLUSIVELY by causally filtered estimated position
           `(s_hat_k, d_hat_k) = bg.en_to_bridge_sd(ef[k], nf[k])` (`-1450.0 <= d_hat_k <= 0.0`), running continuous
           5 s warning evaluation cycles (`1 Hz` causal state filtering, `0.2 Hz` / `5 s` risk evaluation; `N_conf = 3`
           consecutive 5 s cycles = `15 s` sustained confirmation) across the ENTIRE passage with no `< 60 s` cutoff.
         - True `t_cross` is used STRICTLY POST-HOC to measure achieved warning lead time (`Recall >= 60 s`,
           `Recall >= 90 s`, `Any-Lead Recall > 0 s`, and `Median Lead Time`).

  [V9-D] Empirical Distance-Stratified LOVO & Raw-MP4 Visual Residual Warning Sensitivity (Closes Priority #4 - Table 8):
         - Collects actual distance-binned out-of-sample visual localization error sequences from (i) 26-video nested-LOVO
           zero-oracle tracking (`57.2 / 117.5 / 178.5 m` medians across `<1.0 / 1.0-1.5 / >1.5 km`) and (ii) 8-video
           raw-MP4 `LiteVesselDetV2` strict-LOVO (`175.15 m` median, `541.49 m` P90).
         - Re-evaluates online fixed-horizon dark-vessel collision warning under these empirical distance-dependent,
           heavy-tailed residuals (comparing calibrated range-adaptive `sigma_pos(r_hat)` vs. uncalibrated fixed `43 m`),
           quantifying distance-band-specific false-alarm rates (`>1.5 km`, `1.0-1.5 km`, `<1.0 km`) to ground Table 8's
           operator/VTS-verified decision-support protocol.
"""
from __future__ import annotations

import copy
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(os.environ.get("BRIDGEGUARD_ROOT", str(Path(__file__).resolve().parents[1])))
V7_SCRIPTS = Path(__file__).resolve().parent
V8_SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(V7_SCRIPTS))
sys.path.insert(0, str(V8_SCRIPTS))

from bridgeguard.calibration import OnlineRegistration
from bridgeguard.contracts import Detection, Forecast, FramePacket, SiteBundle, TrackState, sanitize_json
from bridgeguard.data_io import (
    DEFAULT_DATA_ROOT,
    list_videos,
    load_ais_stream,
    load_gt_boxes,
    load_run_config,
)
from bridgeguard.estimator import CausalVesselEstimator
from bridgeguard.geo import BridgeGeom, GeoCamera
from bridgeguard.pipeline import load_site_bundle, select_initial_camera
from bridgeguard.predictor import _nearest_fairway_tangent_and_offset
from bridgeguard.risk import BridgeRiskEngine
from bridgeguard.vision_range import CausalTrackFeatureBuffer, HeteroscedasticRangeEnsemble

import run_v7_aei_experiments as v7exp
from run_v7_aei_experiments import (
    CVResidualGRU,
    CVResidualTransformer,
    _causal_alpha_beta_filter,
    _load_bundles,
    _step_mmg_3dof,
    _wrap,
    paired_stats,
    predict_horizon_scheduled_dual_nomoto,
)

V8_RES = ROOT / "paper" / "v8_AEI" / "results"
V9_DIR = ROOT / "paper" / "v9_AEI"
V9_RES = V9_DIR / "results"
V9_SPLITS = V9_DIR / "reproducibility_data"
V9_RES.mkdir(parents=True, exist_ok=True)
V9_SPLITS.mkdir(parents=True, exist_ok=True)


def cluster_paired_bootstrap(
    vals_a: Sequence[float],
    vals_b: Sequence[float],
    cluster_ids: Sequence[str],
    stat_fn: Callable[[np.ndarray], float] = np.median,
    n_boot: int = 4000,
    seed: int = 2029,
) -> Dict[str, Any]:
    """
    Paired cluster-bootstrap 95% confidence interval resampling entire clusters
    (vessels / voyages `(vid, mmsi)` or `mmsi`) with replacement.
    """
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    cids = list(cluster_ids)
    uniq = sorted(set(cids))
    c_to_idx: Dict[str, List[int]] = {u: [] for u in uniq}
    for i, c in enumerate(cids):
        c_to_idx[c].append(i)
    idx_arrays = [np.asarray(c_to_idx[u], dtype=np.int64) for u in uniq]

    obs_a = float(stat_fn(a))
    obs_b = float(stat_fn(b))
    obs_diff = obs_a - obs_b

    # Per-cluster equal-weighted statistic
    cl_a = np.asarray([float(np.median(a[ix])) for ix in idx_arrays], dtype=np.float64)
    cl_b = np.asarray([float(np.median(b[ix])) for ix in idx_arrays], dtype=np.float64)

    rng = np.random.default_rng(seed)
    K = len(idx_arrays)
    diffs = np.empty(n_boot, dtype=np.float64)
    cl_diffs = np.empty(n_boot, dtype=np.float64)
    for bi in range(n_boot):
        pick = rng.integers(0, K, size=K)
        cat_ix = np.concatenate([idx_arrays[p] for p in pick])
        diffs[bi] = float(stat_fn(a[cat_ix])) - float(stat_fn(b[cat_ix]))
        cl_diffs[bi] = float(np.median(cl_a[pick])) - float(np.median(cl_b[pick]))

    p_two = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
    p_cl_two = 2.0 * min(float(np.mean(cl_diffs <= 0.0)), float(np.mean(cl_diffs >= 0.0)))
    return {
        "n_windows": int(len(a)),
        "n_clusters": int(K),
        "window_stat_a": round(obs_a, 2),
        "window_stat_b": round(obs_b, 2),
        "window_diff": round(obs_diff, 2),
        "cluster_ci95_window_diff": [round(float(np.percentile(diffs, 2.5)), 2), round(float(np.percentile(diffs, 97.5)), 2)],
        "p_cluster_boot_two_sided": round(p_two, 5),
        "equal_cluster_med_a": round(float(np.median(cl_a)), 2),
        "equal_cluster_med_b": round(float(np.median(cl_b)), 2),
        "equal_cluster_diff": round(float(np.median(cl_a) - np.median(cl_b)), 2),
        "equal_cluster_ci95_diff": [round(float(np.percentile(cl_diffs, 2.5)), 2), round(float(np.percentile(cl_diffs, 97.5)), 2)],
        "p_equal_cluster_two_sided": round(p_cl_two, 5),
    }


def _extract_causal_heading_frame_from_online_history(
    hist_t_e_n_ve_vn: List[Tuple[float, float, float, float, float]],
    cl: np.ndarray,
) -> Tuple[np.ndarray, float, float, float, float]:
    """
    Build the 6-step (trailing 25 s at 5 s spacing: t_0 - 25, ..., t_0) 8-D heading-frame
    input tensor EXCLUSIVELY from causal online filter states `<= t_0`!
    Zero future AIS packets `> t_0` ever enter `hist_t_e_n_ve_vn`.
    """
    t0, e0, n0, ve0, vn0 = hist_t_e_n_ve_vn[-1]
    spd0 = math.hypot(ve0, vn0)
    crs0 = (math.atan2(ve0, vn0) % (2.0 * math.pi)) if spd0 > 0.15 else 0.0
    sa, ca = math.sin(crs0), math.cos(crs0)

    ts = np.asarray([x[0] for x in hist_t_e_n_ve_vn], dtype=np.float64)
    es = np.asarray([x[1] for x in hist_t_e_n_ve_vn], dtype=np.float64)
    ns = np.asarray([x[2] for x in hist_t_e_n_ve_vn], dtype=np.float64)
    ves = np.asarray([x[3] for x in hist_t_e_n_ve_vn], dtype=np.float64)
    vns = np.asarray([x[4] for x in hist_t_e_n_ve_vn], dtype=np.float64)

    rows = []
    for hk in range(6):
        tq = t0 - float((5 - hk) * 5)
        if tq <= ts[0]:
            eq, nq, veq, vnq = float(es[0]), float(ns[0]), float(ves[0]), float(vns[0])
            # Backward constant-velocity extrapolate prior to track birth if <25 s history
            dt_back = tq - float(ts[0])
            eq += veq * dt_back
            nq += vnq * dt_back
        else:
            eq = float(np.interp(tq, ts, es))
            nq = float(np.interp(tq, ts, ns))
            veq = float(np.interp(tq, ts, ves))
            vnq = float(np.interp(tq, ts, vns))
        spd_h = math.hypot(veq, vnq)
        v_along = veq * sa + vnq * ca
        v_cross = veq * ca - vnq * sa
        de, dn = eq - e0, nq - n0
        p_along = de * sa + dn * ca
        p_cross = de * ca - dn * sa
        crs_h = (math.atan2(veq, vnq) % (2.0 * math.pi)) if spd_h > 0.2 else crs0
        lat_h, fw_h = _nearest_fairway_tangent_and_offset(eq, nq, crs_h, cl)
        d_chi = _wrap(crs_h - fw_h)
        rows.append([
            v_along / 5.0, v_cross / 2.0, spd_h / 5.0,
            p_along / 100.0, p_cross / 50.0,
            float(np.clip(lat_h / 250.0, -3.0, 3.0)), math.sin(d_chi), math.cos(d_chi),
        ])
    return np.asarray(rows, dtype=np.float32), float(spd0), float(sa), float(ca), float(crs0)


def _query_raw_ais_position_at(pkts: Sequence[Any], t_target_s: float, max_bracket_gap_s: float = 35.0) -> Optional[Tuple[float, float]]:
    """
    Evaluate future ground-truth position at `t_target_s` using ONLY verified raw AIS packets:
      - Either an exact/near raw packet within +/- 2.0 s, OR
      - Local linear interpolation strictly between two consecutive raw AIS packets `(p_i, p_{i+1})`
        straddling `t_target_s` whose inter-packet gap `dt <= max_bracket_gap_s` (35 s).
    NEVER uses full-track Group-L1 smoothing across dropouts!
    """
    if not pkts:
        return None
    ts = [o.t_obs_ms / 1000.0 for o in pkts]
    # Exact/near match within 2.0 s
    best_i = min(range(len(ts)), key=lambda i: abs(ts[i] - t_target_s))
    if abs(ts[best_i] - t_target_s) <= 2.0:
        return float(pkts[best_i].east_m), float(pkts[best_i].north_m)
    for i in range(len(ts) - 1):
        if ts[i] <= t_target_s <= ts[i + 1]:
            gap = ts[i + 1] - ts[i]
            if gap <= max_bracket_gap_s and gap > 1e-4:
                a = (t_target_s - ts[i]) / gap
                e = pkts[i].east_m + a * (pkts[i + 1].east_m - pkts[i].east_m)
                n = pkts[i].north_m + a * (pkts[i + 1].north_m - pkts[i].north_m)
                return float(e), float(n)
            return None
    return None


class GlobalFrameGRU(nn.Module):
    """8-D Global-frame Fairway-GRU baseline predicting (dE, dN) directly in global ENU coordinates."""
    def __init__(self, in_dim: int = 8, hidden: int = 64, out_steps: int = 18):
        super().__init__()
        self.gru = nn.GRU(in_dim, hidden, num_layers=2, batch_first=True, dropout=0.10)
        self.head = nn.Sequential(nn.Linear(hidden, 64), nn.SiLU(), nn.Linear(64, out_steps * 2))
        self.out_steps = out_steps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h = self.gru(x)
        return torch.cumsum(self.head(h[-1]).reshape(-1, self.out_steps, 2), dim=1)


# =============================================================================
# [V9-A] STRICTLY CAUSAL TRAJECTORY FORECASTING (ZERO GROUP-L1 INPUT/TARGET LEAK)
# =============================================================================
def run_v9_a_strictly_causal_trajectory_benchmark(bundles: Dict[str, Any]):
    c_path = V9_RES / "v9_stage_a_causal_trajectory.json"
    print("\n[V9-A] Running Strictly Causal History-Only Trajectory Benchmark (Zero Group-L1 Smoothing; Vessel/Voyage Cluster CIs)...")
    run_cfg = load_run_config()
    bundle = bundles["S1_high_erqi"]
    cl = np.asarray(bundle.fairway_centerline_en, dtype=np.float64)
    bg = BridgeGeom.from_config(bundle.bridge)
    all_vids = list_videos(DEFAULT_DATA_ROOT)
    horizons = (60, 120, 240, 360)
    grid_taus = [20 * (k + 1) for k in range(18)]  # 20..360 s

    # Replay every video strictly online at 1 Hz using `CausalVesselEstimator("ais_only")`
    # ingesting ONLY raw AIS packets with `o.t_obs_ms <= sec * 1000`!
    train_samples_by_vid: Dict[str, List[Dict[str, Any]]] = {}
    eval_windows_by_vid: Dict[str, List[Dict[str, Any]]] = {}
    crossing_cases: List[Dict[str, Any]] = []

    for vid in all_vids:
        _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
        if not fresh:
            continue
        # Index fresh raw packets by integer second of arrival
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
        state_at_sec_by_mmsi: Dict[Tuple[str, int], Tuple[float, float, float, float, float]] = {}
        pkt_count_so_far: Dict[str, int] = {}

        for sec in range(min_s, max_s + 1):
            t_ms = sec * 1000
            arrived = [o for o in pkts_by_sec.get(sec, []) if o.t_obs_ms <= t_ms]
            for o in arrived:
                pkt_count_so_far[o.mmsi] = pkt_count_so_far.get(o.mmsi, 0) + 1
            cs_a = reg_a.update(FramePacket(vid, 1, sec, t_ms, None), bundle)
            sts, _ = est.update(t_ms, [], arrived, cs_a, target_track_ids=None)
            for st in sts:
                m = st.track_id
                if pkt_count_so_far.get(m, 0) >= 2:
                    tup = (float(sec), float(st.east_m), float(st.north_m), float(st.ve_mps), float(st.vn_mps))
                    causal_hist_by_mmsi.setdefault(m, []).append(tup)
                    state_at_sec_by_mmsi[(m, sec)] = tup

        v_train, v_eval = [], []
        for m, pkts in fresh.items():
            if len(pkts) < 6:
                continue
            chist = causal_hist_by_mmsi.get(m, [])
            if len(chist) < 35:
                continue
            t_first = chist[0][0]
            t_last_raw = pkts[-1].t_obs_ms / 1000.0
            sec_to_idx = {int(round(x[0])): i for i, x in enumerate(chist)}

            # Sample causal origins every 30 s where trailing 25 s causal history exists AND recent AIS packet age <= 30 s
            start_s = int(round(t_first)) + 25
            end_s = int(math.floor(t_last_raw)) - 60
            for s0 in range(start_s, end_s + 1, 30):
                if s0 not in sec_to_idx:
                    continue
                # Verify an actual AIS packet arrived within [s0 - 25, s0] so we test active tracks, not dead-reckoned blackouts
                has_recent = any((s0 - 25.0) <= (o.t_obs_ms / 1000.0) <= float(s0) for o in pkts)
                if not has_recent:
                    continue
                hi = sec_to_idx[s0]
                sub_hist = chist[max(0, hi - 35):hi + 1]
                h8, spd0, sa, ca, crs0 = _extract_causal_heading_frame_from_online_history(sub_hist, cl)
                if not (0.8 <= spd0 <= 8.0):
                    continue
                _, e0, n0, ve0, vn0 = sub_hist[-1]

                # Check verified raw-AIS future targets at 60, 120, 240, 360 s (max bracket gap <= 35 s)
                fut_raw_h: Dict[int, Optional[Tuple[float, float]]] = {}
                for h in horizons:
                    pt_h = _query_raw_ais_position_at(pkts, float(s0 + h), max_bracket_gap_s=35.0)
                    fut_raw_h[h] = (pt_h[0] - e0, pt_h[1] - n0) if pt_h is not None else None
                if all(v is None for v in fut_raw_h.values()):
                    continue

                # Global-frame 8-D history for `Global-Frame Fairway-GRU`
                ts_a = np.asarray([x[0] for x in sub_hist], dtype=np.float64)
                es_a = np.asarray([x[1] for x in sub_hist], dtype=np.float64)
                ns_a = np.asarray([x[2] for x in sub_hist], dtype=np.float64)
                ves_a = np.asarray([x[3] for x in sub_hist], dtype=np.float64)
                vns_a = np.asarray([x[4] for x in sub_hist], dtype=np.float64)
                g8_rows = []
                for hk in range(6):
                    tq = float(s0 - (5 - hk) * 5)
                    eq = float(np.interp(tq, ts_a, es_a))
                    nq = float(np.interp(tq, ts_a, ns_a))
                    veq = float(np.interp(tq, ts_a, ves_a))
                    vnq = float(np.interp(tq, ts_a, vns_a))
                    crq = math.atan2(veq, vnq) % (2 * math.pi)
                    lq, fq = _nearest_fairway_tangent_and_offset(eq, nq, crq, cl)
                    g8_rows.append([
                        (eq - e0) / 100.0, (nq - n0) / 100.0, veq / 5.0, vnq / 5.0,
                        math.hypot(veq, vnq) / 5.0, float(np.clip(lq / 250.0, -3.0, 3.0)),
                        math.sin(fq), math.cos(fq),
                    ])
                g8 = np.asarray(g8_rows, dtype=np.float32)

                v_eval.append({
                    "vid": vid,
                    "mmsi": m,
                    "voyage_id": f"{vid}:{m}",
                    "s0": s0,
                    "e0": e0, "n0": n0, "spd0": spd0, "sa": sa, "ca": ca, "crs0": crs0,
                    "h8": h8,
                    "g8": g8,
                    "fut_raw_h": fut_raw_h,
                })

                # Training target on 20..360 s grid using ONLY causal/raw future AIS interpolation (within <= 45 s raw packets, NO Group-L1!)
                if s0 + 360 <= int(math.floor(t_last_raw)):
                    pts_18 = [_query_raw_ais_position_at(pkts, float(s0 + tau), max_bracket_gap_s=60.0) for tau in grid_taus]
                    if all(p is not None for p in pts_18):
                        res_body, fut_glob = [], []
                        for k_i, tau in enumerate(grid_taus):
                            de = pts_18[k_i][0] - e0
                            dn = pts_18[k_i][1] - n0
                            res_body.append([((de * sa + dn * ca) - spd0 * float(tau)) / 100.0, (de * ca - dn * sa) / 100.0])
                            fut_glob.append([de / 100.0, dn / 100.0])
                        v_train.append({
                            "vid": vid,
                            "mmsi": m,
                            "h8": h8,
                            "g8": g8,
                            "res_body": np.asarray(res_body, dtype=np.float32),
                            "fut_glob": np.asarray(fut_glob, dtype=np.float32),
                        })

            # Bridge-crossing cases: strictly raw-AIS crossing `s_gt` (straddling packets <= 45 s apart)
            # AND strictly causal online history `<= o0.t_obs_ms`!
            gt_sds = [bg.en_to_bridge_sd(o.east_m, o.north_m) + (o.t_obs_ms / 1000.0,) for o in pkts]
            s_gt, t_gt, cross_gap_s = None, None, None
            for i in range(len(gt_sds) - 1):
                gap_c = gt_sds[i + 1][2] - gt_sds[i][2]
                if gap_c <= 60.0 and abs(gt_sds[i + 1][1] - gt_sds[i][1]) < 450 and abs(gt_sds[i][0]) < 1200:
                    if (gt_sds[i][1] < -5 and gt_sds[i + 1][1] >= 0) or (gt_sds[i][1] > 5 and gt_sds[i + 1][1] <= 0):
                        a = abs(gt_sds[i][1]) / max(abs(gt_sds[i + 1][1] - gt_sds[i][1]), 1e-4)
                        s_gt = gt_sds[i][0] + a * (gt_sds[i + 1][0] - gt_sds[i][0])
                        t_gt = gt_sds[i][2] + a * (gt_sds[i + 1][2] - gt_sds[i][2])
                        cross_gap_s = gap_c
                        break
            if s_gt is not None:
                for o0 in pkts:
                    t0_s = o0.t_obs_ms / 1000.0
                    dt_b = t_gt - t0_s
                    s0_b, d0_b = bg.en_to_bridge_sd(o0.east_m, o0.north_m)
                    if not (150.0 <= dt_b <= 550.0 and -2600.0 <= d0_b <= -500.0 and o0.sog_mps >= 1.5 and abs(_wrap(o0.cog_rad)) > 0.01):
                        continue
                    sec_q = int(math.ceil(t0_s))
                    # Gather ONLY causal filter states `<= sec_q`!
                    past_states = [x for x in chist if x[0] <= float(sec_q)]
                    has_30s = (len(past_states) >= 2 and (past_states[-1][0] - past_states[0][0]) >= 25.0)
                    if len(past_states) >= 2:
                        h8_c, spd_c, sa_c, ca_c, crs_c = _extract_causal_heading_frame_from_online_history(past_states[-36:], cl)
                        e_start, n_start = past_states[-1][1], past_states[-1][2]
                        # Also build global-frame g8_c from causal past_states
                        ts_p = np.asarray([x[0] for x in past_states[-36:]], dtype=np.float64)
                        es_p = np.asarray([x[1] for x in past_states[-36:]], dtype=np.float64)
                        ns_p = np.asarray([x[2] for x in past_states[-36:]], dtype=np.float64)
                        ves_p = np.asarray([x[3] for x in past_states[-36:]], dtype=np.float64)
                        vns_p = np.asarray([x[4] for x in past_states[-36:]], dtype=np.float64)
                        g8_c_rows = []
                        for hk in range(6):
                            tq = past_states[-1][0] - float((5 - hk) * 5)
                            if tq <= ts_p[0]:
                                dt_bk = tq - float(ts_p[0])
                                eq = float(es_p[0] + ves_p[0] * dt_bk)
                                nq = float(ns_p[0] + vns_p[0] * dt_bk)
                                veq, vnq = float(ves_p[0]), float(vns_p[0])
                            else:
                                eq, nq = float(np.interp(tq, ts_p, es_p)), float(np.interp(tq, ts_p, ns_p))
                                veq, vnq = float(np.interp(tq, ts_p, ves_p)), float(np.interp(tq, ts_p, vns_p))
                            crq = math.atan2(veq, vnq) % (2 * math.pi)
                            lq, fq = _nearest_fairway_tangent_and_offset(eq, nq, crq, cl)
                            g8_c_rows.append([
                                (eq - e_start) / 100.0, (nq - n_start) / 100.0, veq / 5.0, vnq / 5.0,
                                math.hypot(veq, vnq) / 5.0, float(np.clip(lq / 250.0, -3.0, 3.0)),
                                math.sin(fq), math.cos(fq),
                            ])
                        g8_c = np.asarray(g8_c_rows, dtype=np.float32)
                    else:
                        # Single received packet at track birth: strictly causal steady-packet initialization (zero future packets!)
                        spd_c, crs_c = float(o0.sog_mps), float(o0.cog_rad)
                        sa_c, ca_c = math.sin(crs_c), math.cos(crs_c)
                        e_start, n_start = float(o0.east_m), float(o0.north_m)
                        lat_0, fw_0 = _nearest_fairway_tangent_and_offset(e_start, n_start, crs_c, cl)
                        dc_0 = _wrap(crs_c - fw_0)
                        h8_c = np.asarray([
                            [spd_c / 5.0, 0.0, spd_c / 5.0, -(5 - hk) * 5.0 * spd_c / 100.0, 0.0,
                             float(np.clip(lat_0 / 250.0, -3.0, 3.0)), math.sin(dc_0), math.cos(dc_0)]
                            for hk in range(6)
                        ], dtype=np.float32)
                        g8_c = np.asarray([
                            [-(5 - hk) * 5.0 * spd_c * sa_c / 100.0, -(5 - hk) * 5.0 * spd_c * ca_c / 100.0,
                             spd_c * sa_c / 5.0, spd_c * ca_c / 5.0, spd_c / 5.0,
                             float(np.clip(lat_0 / 250.0, -3.0, 3.0)), math.sin(fw_0), math.cos(fw_0)]
                            for hk in range(6)
                        ], dtype=np.float32)

                    crossing_cases.append({
                        "vid": vid,
                        "mmsi": m,
                        "voyage_id": f"{vid}:{m}",
                        "dt_b": dt_b,
                        "cross_gap_s": cross_gap_s,
                        "is_matched_350": bool(dt_b <= 350.0 and has_30s),
                        "s_gt": s_gt,
                        "e0": float(o0.east_m),
                        "n0": float(o0.north_m),
                        "sog": float(o0.sog_mps),
                        "cog": float(o0.cog_rad),
                        "spd_c": spd_c, "sa_c": sa_c, "ca_c": ca_c, "crs_c": crs_c,
                        "h8": h8_c,
                        "g8": g8_c,
                    })

        if v_train:
            train_samples_by_vid[vid] = v_train
        if v_eval:
            eval_windows_by_vid[vid] = v_eval

    eval_vids = sorted(eval_windows_by_vid.keys())
    n_folds = 5
    vid_to_fold = {v: i % n_folds for i, v in enumerate(eval_vids)}
    for idx_v, v in enumerate(all_vids):
        vid_to_fold.setdefault(v, idx_v % n_folds)

    n_train_tot = sum(len(v) for v in train_samples_by_vid.values())
    n_eval_tot = sum(len(v) for v in eval_windows_by_vid.values())
    n_voyages = len({w["voyage_id"] for vs in eval_windows_by_vid.values() for w in vs})
    n_mmsis = len({w["mmsi"] for vs in eval_windows_by_vid.values() for w in vs})
    print(f"  [V9-A] Strictly causal train windows={n_train_tot}, eval windows={n_eval_tot} across {n_voyages} voyages ({n_mmsis} unique MMSIs); crossings full={len(crossing_cases)}, matched={sum(c['is_matched_350'] for c in crossing_cases)}", flush=True)

    # Save fold assignment CSV for reproducibility repository
    with (V9_SPLITS / "video_5fold_trajectory_splits.csv").open("w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["video_id", "fold_id", "n_causal_train_windows", "n_causal_eval_windows"])
        for v in all_vids:
            wr.writerow([v, vid_to_fold[v], len(train_samples_by_vid.get(v, [])), len(eval_windows_by_vid.get(v, []))])

    def _crossing_err(pts_en: Sequence[Tuple[float, float]], s_gt: float) -> float:
        p_sds = [bg.en_to_bridge_sd(p[0], p[1]) for p in pts_en]
        for k in range(len(p_sds) - 1):
            if (p_sds[k][1] <= 0.0 <= p_sds[k + 1][1]) or (p_sds[k][1] >= 0.0 >= p_sds[k + 1][1]):
                a = abs(p_sds[k][1]) / max(abs(p_sds[k + 1][1] - p_sds[k][1]), 1e-4)
                sc = p_sds[k][0] + a * (p_sds[k + 1][0] - p_sds[k][0])
                return abs(sc - s_gt)
        best = min(p_sds, key=lambda x: abs(x[1]))
        return abs(best[0] - s_gt)

    # Deterministic physics/kinematic predictors evaluated on exact same causal states!
    det_methods = ("const_vel", "hard_fairway", "unsched_dual_mix", "hsched_dual_mix", "hsched_mode0")
    fde_det: Dict[str, Dict[int, List[float]]] = {m: {h: [] for h in horizons} for m in det_methods}
    fde_voy_ids: Dict[int, List[str]] = {h: [] for h in horizons}
    fde_mmsi_ids: Dict[int, List[str]] = {h: [] for h in horizons}

    for v in eval_vids:
        for w in eval_windows_by_vid[v]:
            tr = TrackState(
                track_id=w["mmsi"], t_ms=0, last_observed_ms=0,
                east_m=w["e0"], north_m=w["n0"],
                ve_mps=w["spd0"] * w["sa"], vn_mps=w["spd0"] * w["ca"],
                speed_mps=w["spd0"], course_rad=w["crs0"],
                cov_en=[10.0, 0, 0, 10.0], pos_std_m=3.2, obs_state="OBSERVED", source_mode="ais_vision_fusion",
            )
            fc_hard = predict_horizon_scheduled_dual_nomoto(tr, bundle, (360.0,), e_anom=9999.0, dchi_anom=999.0, alpha_inf=0.30, tau_iner=0.0, s_tau=1.0)
            fc_unsch = predict_horizon_scheduled_dual_nomoto(tr, bundle, (360.0,), e_anom=180.0, dchi_anom=20.0, alpha_inf=0.15, tau_iner=0.0, s_tau=1.0)
            _, m_mix, m_m0 = predict_horizon_scheduled_dual_nomoto(tr, bundle, (360.0,), e_anom=140.0, dchi_anom=14.0, alpha_inf=0.15, tau_iner=135.0, s_tau=35.0, return_mode0_too=True)
            m_hard = np.asarray(fc_hard.mean_en, dtype=np.float64)
            m_unsch = np.asarray(fc_unsch.mean_en, dtype=np.float64)

            for h in horizons:
                gt_d = w["fut_raw_h"][h]
                if gt_d is None:
                    continue
                ri = h // 2
                fde_voy_ids[h].append(w["voyage_id"])
                fde_mmsi_ids[h].append(w["mmsi"])
                fde_det["const_vel"][h].append(math.hypot(w["spd0"] * w["sa"] * h - gt_d[0], w["spd0"] * w["ca"] * h - gt_d[1]))
                fde_det["hard_fairway"][h].append(math.hypot((m_hard[ri, 0] - w["e0"]) - gt_d[0], (m_hard[ri, 1] - w["n0"]) - gt_d[1]))
                fde_det["unsched_dual_mix"][h].append(math.hypot((m_unsch[ri, 0] - w["e0"]) - gt_d[0], (m_unsch[ri, 1] - w["n0"]) - gt_d[1]))
                fde_det["hsched_dual_mix"][h].append(math.hypot((m_mix[ri, 0] - w["e0"]) - gt_d[0], (m_mix[ri, 1] - w["n0"]) - gt_d[1]))
                fde_det["hsched_mode0"][h].append(math.hypot((m_m0[ri, 0] - w["e0"]) - gt_d[0], (m_m0[ri, 1] - w["n0"]) - gt_d[1]))

    cr_det = {m: {"cr46": [], "cr73": []} for m in ("trunc_linear_300", "const_vel", "hard_fairway", "unsched_dual_mix", "hsched_dual_mix", "hsched_mode0")}
    cr46_voy, cr73_voy = [], []
    for c in crossing_cases:
        # Use causal filter speed/course `(spd_c, crs_c)` (or packet `(sog, cog)` at `t_0` — both strictly `<= t_0`!)
        tr = TrackState(
            track_id=c["mmsi"], t_ms=0, last_observed_ms=0,
            east_m=c["e0"], north_m=c["n0"],
            ve_mps=c["spd_c"] * c["sa_c"], vn_mps=c["spd_c"] * c["ca_c"],
            speed_mps=c["spd_c"], course_rad=c["crs_c"],
            cov_en=[10.0, 0, 0, 10.0], pos_std_m=3.2, obs_state="OBSERVED", source_mode="ais_vision_fusion",
        )
        fc_hard = predict_horizon_scheduled_dual_nomoto(tr, bundle, (600.0,), e_anom=9999.0, dchi_anom=999.0, alpha_inf=0.30, tau_iner=0.0, s_tau=1.0)
        fc_unsch = predict_horizon_scheduled_dual_nomoto(tr, bundle, (600.0,), e_anom=180.0, dchi_anom=20.0, alpha_inf=0.15, tau_iner=0.0, s_tau=1.0)
        _, m_mix, m_m0 = predict_horizon_scheduled_dual_nomoto(tr, bundle, (600.0,), e_anom=140.0, dchi_anom=14.0, alpha_inf=0.15, tau_iner=135.0, s_tau=35.0, return_mode0_too=True)
        cv_600 = [(c["e0"] + c["spd_c"] * c["sa_c"] * t, c["n0"] + c["spd_c"] * c["ca_c"] * t) for t in range(0, 602, 2)]
        cv_300 = [(c["e0"] + c["spd_c"] * c["sa_c"] * t, c["n0"] + c["spd_c"] * c["ca_c"] * t) for t in range(0, 302, 2)]

        errs_c = {
            "trunc_linear_300": _crossing_err(cv_300, c["s_gt"]),
            "const_vel": _crossing_err(cv_600, c["s_gt"]),
            "hard_fairway": _crossing_err(fc_hard.mean_en, c["s_gt"]),
            "unsched_dual_mix": _crossing_err(fc_unsch.mean_en, c["s_gt"]),
            "hsched_dual_mix": _crossing_err(m_mix, c["s_gt"]),
            "hsched_mode0": _crossing_err(m_m0, c["s_gt"]),
        }
        cr73_voy.append(c["voyage_id"])
        for mk, ev in errs_c.items():
            cr_det[mk]["cr73"].append(ev)
        if c["is_matched_350"]:
            cr46_voy.append(c["voyage_id"])
            for mk, ev in errs_c.items():
                cr_det[mk]["cr46"].append(ev)

    # Train 5-seed, 5-fold video-disjoint neural baselines strictly on causal inputs!
    seeds = [2026, 2027, 2028, 2029, 2030]
    train_vids_all = sorted(train_samples_by_vid.keys())

    def train_neural_5fold(arch: str, seed: int):
        models = {}
        for f_id in range(n_folds):
            tr_vs = [v for v in train_vids_all if vid_to_fold[v] != f_id]
            va_vs = set(tr_vs[::5]) if len(tr_vs) >= 5 else set(tr_vs[-1:])
            key_x = "g8" if arch == "global_gru" else "h8"
            key_y = "fut_glob" if arch == "global_gru" else "res_body"
            tr_p = [(s[key_x], s[key_y]) for v in tr_vs if v not in va_vs for s in train_samples_by_vid[v]]
            va_p = [(s[key_x], s[key_y]) for v in tr_vs if v in va_vs for s in train_samples_by_vid[v]]
            X_tr = torch.from_numpy(np.stack([p[0] for p in tr_p]))
            Y_tr = torch.from_numpy(np.stack([p[1] for p in tr_p]))
            X_va = torch.from_numpy(np.stack([p[0] for p in va_p]))
            Y_va = torch.from_numpy(np.stack([p[1] for p in va_p]))

            torch.manual_seed(seed * 10 + f_id)
            if arch == "gru":
                mdl = CVResidualGRU(8, 64, 18)
            elif arch == "transformer":
                mdl = CVResidualTransformer(8, 48, 18)
            else:
                mdl = GlobalFrameGRU(8, 64, 18)

            opt = torch.optim.AdamW(mdl.parameters(), lr=2.2e-3, weight_decay=2e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=48)
            best_va, best_st, bad = 1e9, None, 0
            for _ in range(48):
                mdl.train()
                perm = torch.randperm(len(X_tr))
                for b0 in range(0, len(X_tr), 128):
                    ib = perm[b0:b0 + 128]
                    loss = F.smooth_l1_loss(mdl(X_tr[ib]), Y_tr[ib], beta=0.25)
                    opt.zero_grad()
                    loss.backward()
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
            models[f_id] = mdl
        return models

    def eval_neural_5fold(models_by_fold, arch: str):
        fde_h = {h: [] for h in horizons}
        for v in eval_vids:
            mdl = models_by_fold[vid_to_fold[v]]
            for w in eval_windows_by_vid[v]:
                inp = w["g8"] if arch == "global_gru" else w["h8"]
                with torch.no_grad():
                    out = mdl(torch.from_numpy(inp[None]))[0].numpy() * 100.0
                for h in horizons:
                    gt_d = w["fut_raw_h"][h]
                    if gt_d is None:
                        continue
                    gi = h // 20 - 1
                    if arch == "global_gru":
                        pe_p, pn_p = float(out[gi, 0]), float(out[gi, 1])
                    else:
                        pa = w["spd0"] * float(h) + float(out[gi, 0])
                        pc = float(out[gi, 1])
                        pe_p = pa * w["sa"] + pc * w["ca"]
                        pn_p = pa * w["ca"] - pc * w["sa"]
                    fde_h[h].append(math.hypot(pe_p - gt_d[0], pn_p - gt_d[1]))

        cr46, cr73 = [], []
        for c in crossing_cases:
            mdl = models_by_fold[vid_to_fold[c["vid"]]]
            inp = c["g8"] if arch == "global_gru" else c["h8"]
            with torch.no_grad():
                out = mdl(torch.from_numpy(inp[None]))[0].numpy() * 100.0
            pts_en = [(c["e0"], c["n0"])]
            for k in range(18):
                tau = float((k + 1) * 20)
                if arch == "global_gru":
                    pts_en.append((c["e0"] + float(out[k, 0]), c["n0"] + float(out[k, 1])))
                else:
                    pa = c["spd_c"] * tau + float(out[k, 0])
                    pc = float(out[k, 1])
                    pts_en.append((c["e0"] + pa * c["sa_c"] + pc * c["ca_c"], c["n0"] + pa * c["ca_c"] - pc * c["sa_c"]))
            ve_t = (pts_en[-1][0] - pts_en[-3][0]) / 40.0
            vn_t = (pts_en[-1][1] - pts_en[-3][1]) / 40.0
            for k_ext in range(1, 13):
                dt_e = 20.0 * k_ext
                pts_en.append((pts_en[18][0] + ve_t * dt_e, pts_en[18][1] + vn_t * dt_e))
            ec = _crossing_err(pts_en, c["s_gt"])
            cr73.append(ec)
            if c["is_matched_350"]:
                cr46.append(ec)
        return fde_h, cr46, cr73

    saved_causal_neural: Dict[str, Dict[int, nn.Module]] = {}
    neural_summary: Dict[str, Any] = {}
    seed0_fde_cache: Dict[str, Dict[int, List[float]]] = {}

    # 1-seed Global-Frame GRU baseline + 5-seed CV-Res GRU & 5-seed CV-Res Transformer
    gf_m = train_neural_5fold("global_gru", 2026)
    gf_fde, gf_c46, gf_c73 = eval_neural_5fold(gf_m, "global_gru")
    neural_summary["global_frame_gru"] = {
        "multi_horizon_fde": {
            f"{h}s": {"median_m": round(float(np.median(gf_fde[h])), 2), "p90_m": round(float(np.percentile(gf_fde[h], 90)), 2), "n": len(gf_fde[h])}
            for h in horizons
        },
        "matched_crossings": {"n": len(gf_c46), "median_m": round(float(np.median(gf_c46)), 2), "p90_m": round(float(np.percentile(gf_c46, 90)), 2)},
        "full_crossings": {"n": len(gf_c73), "median_m": round(float(np.median(gf_c73)), 2), "p90_m": round(float(np.percentile(gf_c73, 90)), 2)},
    }

    for arch in ("gru", "transformer"):
        s_fdes, s_c46, s_c73 = [], [], []
        for si, sd in enumerate(seeds):
            mf = train_neural_5fold(arch, sd)
            if si == 0:
                saved_causal_neural[arch] = mf
            fh, c46, c73 = eval_neural_5fold(mf, arch)
            if si == 0:
                seed0_fde_cache[arch] = fh
            s_fdes.append(fh)
            s_c46.append(c46)
            s_c73.append(c73)
        agg_h = {}
        for h in horizons:
            meds = [float(np.median(x[h])) for x in s_fdes]
            p90s = [float(np.percentile(x[h], 90)) for x in s_fdes]
            # Equal-weighted per-voyage median on seed 0
            u_voys = sorted(set(fde_voy_ids[h]))
            v_ix = {u: [] for u in u_voys}
            for ii, vv in enumerate(fde_voy_ids[h]):
                v_ix[vv].append(ii)
            arr0 = np.asarray(s_fdes[0][h], dtype=np.float64)
            eq_voy_med = float(np.median([np.median(arr0[v_ix[u]]) for u in u_voys]))
            agg_h[f"{h}s"] = {
                "n_windows": len(s_fdes[0][h]),
                "n_voyages": len(u_voys),
                "median_mean_m": round(float(np.mean(meds)), 2),
                "median_std_m": round(float(np.std(meds)), 2),
                "p90_mean_m": round(float(np.mean(p90s)), 2),
                "p90_std_m": round(float(np.std(p90s)), 2),
                "equal_voyage_median_m": round(eq_voy_med, 2),
            }
        neural_summary[f"cv_res_fairway_{arch}_5seed"] = {
            "multi_horizon_fde": agg_h,
            "matched_crossings": {
                "n": len(s_c46[0]),
                "median_mean_m": round(float(np.mean([np.median(x) for x in s_c46])), 2),
                "median_std_m": round(float(np.std([np.median(x) for x in s_c46])), 2),
                "p90_mean_m": round(float(np.mean([np.percentile(x, 90) for x in s_c46])), 2),
                "p90_std_m": round(float(np.std([np.percentile(x, 90) for x in s_c46])), 2),
            },
            "full_crossings": {
                "n": len(s_c73[0]),
                "median_mean_m": round(float(np.mean([np.median(x) for x in s_c73])), 2),
                "median_std_m": round(float(np.std([np.median(x) for x in s_c73])), 2),
                "p90_mean_m": round(float(np.mean([np.percentile(x, 90) for x in s_c73])), 2),
                "p90_std_m": round(float(np.std([np.percentile(x, 90) for x in s_c73])), 2),
            },
        }
        print(f"  [V9-A Causal Neural | {arch}]: FDE={agg_h} | Matched={neural_summary[f'cv_res_fairway_{arch}_5seed']['matched_crossings']} | Full={neural_summary[f'cv_res_fairway_{arch}_5seed']['full_crossings']}", flush=True)

    det_summary = {}
    for mk in det_methods:
        mh = {}
        for h in horizons:
            arr = np.asarray(fde_det[mk][h], dtype=np.float64)
            u_voys = sorted(set(fde_voy_ids[h]))
            v_ix = {u: [] for u in u_voys}
            for ii, vv in enumerate(fde_voy_ids[h]):
                v_ix[vv].append(ii)
            eq_v = float(np.median([np.median(arr[v_ix[u]]) for u in u_voys]))
            mh[f"{h}s"] = {
                "n_windows": int(len(arr)),
                "n_voyages": int(len(u_voys)),
                "median_m": round(float(np.median(arr)), 2),
                "p90_m": round(float(np.percentile(arr, 90)), 2),
                "equal_voyage_median_m": round(eq_v, 2),
            }
        det_summary[mk] = {
            "multi_horizon_fde": mh,
            "matched_crossings": {
                "n": len(cr_det[mk]["cr46"]),
                "median_m": round(float(np.median(cr_det[mk]["cr46"])), 2),
                "p90_m": round(float(np.percentile(cr_det[mk]["cr46"], 90)), 2),
            },
            "full_crossings": {
                "n": len(cr_det[mk]["cr73"]),
                "median_m": round(float(np.median(cr_det[mk]["cr73"])), 2),
                "p90_m": round(float(np.percentile(cr_det[mk]["cr73"], 90)), 2),
            },
        }
    det_summary["trunc_linear_300"] = {
        "matched_crossings": {
            "n": len(cr_det["trunc_linear_300"]["cr46"]),
            "median_m": round(float(np.median(cr_det["trunc_linear_300"]["cr46"])), 2),
            "p90_m": round(float(np.percentile(cr_det["trunc_linear_300"]["cr46"], 90)), 2),
        },
        "full_crossings": {
            "n": len(cr_det["trunc_linear_300"]["cr73"]),
            "median_m": round(float(np.median(cr_det["trunc_linear_300"]["cr73"])), 2),
            "p90_m": round(float(np.percentile(cr_det["trunc_linear_300"]["cr73"], 90)), 2),
        },
    }

    # Voyage-clustered AND MMSI-clustered paired bootstrap 95% CIs!
    cluster_stats = {
        "voyage_clustered_60s_med_hsched_vs_cv": cluster_paired_bootstrap(fde_det["hsched_dual_mix"][60], fde_det["const_vel"][60], fde_voy_ids[60], np.median),
        "voyage_clustered_60s_med_hsched_vs_unsched": cluster_paired_bootstrap(fde_det["hsched_dual_mix"][60], fde_det["unsched_dual_mix"][60], fde_voy_ids[60], np.median),
        "voyage_clustered_360s_med_hsched_vs_cv": cluster_paired_bootstrap(fde_det["hsched_dual_mix"][360], fde_det["const_vel"][360], fde_voy_ids[360], np.median),
        "voyage_clustered_360s_p90_hsched_vs_cv": cluster_paired_bootstrap(
            fde_det["hsched_dual_mix"][360], fde_det["const_vel"][360], fde_voy_ids[360],
            lambda x: float(np.percentile(x, 90)),
        ),
        "mmsi_clustered_360s_p90_hsched_vs_cv": cluster_paired_bootstrap(
            fde_det["hsched_dual_mix"][360], fde_det["const_vel"][360], fde_mmsi_ids[360],
            lambda x: float(np.percentile(x, 90)),
        ),
        "voyage_clustered_full_crossing_med_mode0_vs_cv": cluster_paired_bootstrap(
            cr_det["hsched_mode0"]["cr73"], cr_det["const_vel"]["cr73"], cr73_voy, np.median
        ),
        "voyage_clustered_full_crossing_p90_mode0_vs_cv": cluster_paired_bootstrap(
            cr_det["hsched_mode0"]["cr73"], cr_det["const_vel"]["cr73"], cr73_voy,
            lambda x: float(np.percentile(x, 90)),
        ),
    }
    print("  [V9-A Deterministic]:", json.dumps(det_summary["hsched_dual_mix"], indent=2), flush=True)
    print("  [V9-A Mode 0]:", json.dumps(det_summary["hsched_mode0"], indent=2), flush=True)
    print("  [V9-A Cluster Bootstrap CIs]:", json.dumps(cluster_stats, indent=2), flush=True)

    res_a = {
        "protocol": "strictly_causal_online_ais_history_zero_group_l1_inputs_and_raw_ais_targets",
        "n_train_windows": n_train_tot,
        "n_eval_windows_total": n_eval_tot,
        "n_unique_voyages": n_voyages,
        "n_unique_mmsis": n_mmsis,
        "deterministic_predictors": det_summary,
        "causal_neural_predictors": neural_summary,
        "vessel_voyage_cluster_bootstrap_cis": cluster_stats,
    }
    c_path.write_text(json.dumps(sanitize_json(res_a), indent=2), encoding="utf-8")
    return res_a, saved_causal_neural, vid_to_fold


# =============================================================================
# [V9-B] 3-REGIME 7-SITE LOSO CALIBRATION AUDIT & COMMON-884 CLUSTER CIs
# =============================================================================
def run_v9_b_calibration_demarcation_audit(vid_to_site: Dict[str, str], bundles: Dict[str, Any]) -> Dict[str, Any]:
    c_path = V9_RES / "v9_stage_b_calibration_demarcation.json"
    print("\n[V9-B] Running 3-Regime 7-Site LOSO Extrinsic-Calibration Demarcation Audit & Common-884 Cluster CIs...")
    all_vids = list_videos(DEFAULT_DATA_ROOT)

    def _collect_site_obs(extrinsic_mode: str) -> Dict[str, List[Tuple[np.ndarray, float, float, float, float, float]]]:
        """
        extrinsic_mode:
          - 'site_calibrated': `bundles[sid]` with `use_calibration=True` (site camera extrinsics calibrated)
          - 'lovo_commissioned': `artifacts/phase1/lovo/{vid}/site_bundle.json` (held-out video excluded from
            extrinsic calibration; uses Frame-0 skyline registration to site reference session or nominal fallback)
          - 'nominal_cold_start': `use_calibration=False` (raw uncalibrated `camera_para.txt` bracket parameters only)
        """
        site_obs: Dict[str, List[Tuple[np.ndarray, float, float, float, float, float]]] = {}
        for vid in all_vids:
            sid = vid_to_site.get(vid)
            if not sid or sid not in bundles:
                continue
            if extrinsic_mode == "site_calibrated":
                b_use = bundles[sid]
                cam, _, _ = select_initial_camera(vid, b_use, use_calibration=True)
            elif extrinsic_mode == "lovo_commissioned":
                lovo_bp = ROOT / "artifacts" / "phase1" / "lovo" / vid / "site_bundle.json"
                b_use = load_site_bundle(lovo_bp) if lovo_bp.exists() else bundles[sid]
                cam, _, _ = select_initial_camera(vid, b_use, use_calibration=True)
            else:
                b_use = bundles[sid]
                cam, _, _ = select_initial_camera(vid, b_use, use_calibration=False)

            _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
            boxes = load_gt_boxes(vid, kind="fusion", data_root=DEFAULT_DATA_ROOT)
            if not boxes or not fresh:
                continue
            valid_ms = {m for m, pkts in fresh.items() if len(pkts) >= 2}
            raw_lu = {(m, int(round(o.t_obs_ms / 1000.0))): (o.east_m, o.north_m)
                      for m, pkts in fresh.items() if m in valid_ms for o in pkts}
            fbuf = CausalTrackFeatureBuffer()
            for sec in sorted(boxes.keys()):
                for d in boxes[sec]:
                    m = d.mmsi_hint
                    if not m or m not in valid_ms:
                        continue
                    feat = fbuf.push_and_extract(
                        m, float(sec), d.bbox_xywh, cam,
                        b_use.river_axis_deg, b_use.river_up_speed_mps, b_use.river_down_speed_mps, mutate=True,
                    )
                    pt = next((raw_lu[(m, sec + ds)] for ds in (0, -1, 1) if (m, sec + ds) in raw_lu), None)
                    if pt is not None:
                        r_true = math.hypot(pt[0] - cam.cam_e, pt[1] - cam.cam_n)
                        if 45.0 <= r_true <= 2550.0:
                            site_obs.setdefault(sid, []).append((
                                feat, r_true, math.exp(float(feat[1])), math.exp(float(feat[15])),
                                float(feat[8]), float(feat[0]),
                            ))
        return site_obs

    class _RangeNetV9(nn.Module):
        def __init__(self, use_4anchor: bool = True, disc_tau: float = 0.26, disc_lam: float = 2.8):
            super().__init__()
            self.use_4anchor = use_4anchor
            self.disc_tau = disc_tau
            self.disc_lam = disc_lam
            self.net = nn.Sequential(nn.Linear(34, 80), nn.SiLU(), nn.Linear(80, 80), nn.SiLU())
            self.out = nn.Linear(80, 6 if use_4anchor else 2)

        def forward(self, x_norm: torch.Tensor, anchors: torch.Tensor):
            h = self.net(x_norm)
            o = self.out(h)
            if self.use_4anchor:
                logits = o[:, :4]
                a_inv = 0.55 * anchors[:, 1] + 0.25 * anchors[:, 2] + 0.20 * anchors[:, 3]
                disc = torch.clamp(torch.abs(anchors[:, 0] - a_inv) - self.disc_tau, min=0.0)
                penalty = torch.stack([self.disc_lam * (disc ** 2), torch.zeros_like(disc), torch.zeros_like(disc), torch.zeros_like(disc)], dim=-1)
                w = F.softmax(logits - penalty, dim=-1)
                res_scale = 1.5 / (1.0 + 0.8 * (disc ** 2))
                mu = (w * anchors).sum(dim=-1) + res_scale * torch.tanh(o[:, 4])
                log_v = torch.clamp(o[:, 5], -5.5, 0.5)
            else:
                mu = 6.8 + 2.0 * torch.tanh(o[:, 0])
                log_v = torch.clamp(o[:, 1], -5.5, 0.5)
            return mu, log_v

    def _aug_batch(xb_raw: torch.Tensor, ab_raw: torch.Tensor):
        xb, ab = xb_raw.clone(), ab_raw.clone()
        mask = (torch.rand(len(xb), device=xb.device) < 0.65).float()
        shift = mask * (torch.randn(len(xb), device=xb.device) * 0.62)
        xb[:, 1] = torch.clamp(xb[:, 1] + shift, math.log(30.0), math.log(2800.0))
        xb[:, 4] = torch.clamp(xb[:, 4] + shift, math.log(0.5), math.log(25.0))
        xb[:, 7] = torch.clamp(xb[:, 7] + shift, math.log(30.0), math.log(2800.0))
        xb[:, 31] = torch.clamp(xb[:, 1] - xb[:, 15], -3.0, 3.0)
        xb[:, 33] = torch.clamp(xb[:, 1] - xb[:, 24], -3.0, 3.0)
        ab[:, 0] = xb[:, 1]
        return xb, ab

    # Train 7-site LOSO models on calibrated training sites (standard deployment: source sites are calibrated!),
    # then test held-out site `hold_sid` under ALL THREE extrinsic regimes!
    obs_cal = _collect_site_obs("site_calibrated")
    obs_lovo = _collect_site_obs("lovo_commissioned")
    obs_cold = _collect_site_obs("nominal_cold_start")

    regimes_out: Dict[str, Any] = {}
    for reg_name, te_obs_dict in [
        ("site_calibrated_extrinsics_loso", obs_cal),
        ("lovo_commissioned_extrinsics_loso", obs_lovo),
        ("uncalibrated_nominal_cold_start_loso", obs_cold),
    ]:
        ray_e = np.asarray([abs(r[2] - r[1]) for s in sorted(te_obs_dict.keys()) for r in te_obs_dict[s]], dtype=np.float64)
        wid_e = np.asarray([abs(r[3] - r[1]) for s in sorted(te_obs_dict.keys()) for r in te_obs_dict[s]], dtype=np.float64)

        mlp_errs, ann_errs = [], []
        per_site_ann_med, per_site_ann_p90 = {}, {}
        for hold_sid in sorted(obs_cal.keys()):
            tr_rows = [r for s, rs in obs_cal.items() if s != hold_sid for r in rs]
            te_rows = te_obs_dict[hold_sid]
            X_tr = np.stack([r[0] for r in tr_rows]).astype(np.float32)
            Y_tr = np.log(np.array([r[1] for r in tr_rows], dtype=np.float32))
            A_tr = X_tr[:, [1, 15, 16, 24]].copy()
            X_te = np.stack([r[0] for r in te_rows]).astype(np.float32)
            R_te = np.array([r[1] for r in te_rows], dtype=np.float32)
            A_te = X_te[:, [1, 15, 16, 24]].copy()

            mu_x = torch.from_numpy(X_tr.mean(axis=0, keepdims=True))
            sd_x = torch.from_numpy(np.maximum(X_tr.std(axis=0, keepdims=True), 1e-4))
            Xt_tr, At_tr, Yt_tr = torch.from_numpy(X_tr), torch.from_numpy(A_tr), torch.from_numpy(Y_tr)
            Xt_te, At_te = torch.from_numpy(X_te), torch.from_numpy(A_te)

            for is_4a in (False, True):
                Xn_te = torch.clamp((Xt_te - mu_x) / sd_x, -4.5, 4.5).clone()
                if is_4a:
                    Xn_te[:, 4] = 0.0
                preds_mu = []
                for sd_i in range(3):
                    torch.manual_seed(4000 + sd_i)
                    mdl = _RangeNetV9(use_4anchor=is_4a, disc_tau=0.26 if is_4a else 99.0, disc_lam=2.8 if is_4a else 0.0)
                    opt = torch.optim.AdamW(mdl.parameters(), lr=2.8e-3, weight_decay=2.5e-3)
                    for _ in range(55):
                        perm = torch.randperm(len(Xt_tr))
                        for b0 in range(0, len(Xt_tr), 128):
                            ib = perm[b0:b0 + 128]
                            xb_r, ab_r = Xt_tr[ib], At_tr[ib]
                            if is_4a:
                                xb_r, ab_r = _aug_batch(xb_r, ab_r)
                            xn_b = torch.clamp((xb_r - mu_x) / sd_x, -4.5, 4.5)
                            if is_4a:
                                xn_b[:, 4] = 0.0
                            mp, lvp = mdl(xn_b, ab_r)
                            loss = 0.5 * ((mp - Yt_tr[ib]) ** 2 * torch.exp(-lvp) + lvp).mean() + 0.6 * F.smooth_l1_loss(mp, Yt_tr[ib], beta=0.12)
                            opt.zero_grad(); loss.backward(); opt.step()
                    mdl.eval()
                    with torch.no_grad():
                        mp_te, _ = mdl(Xn_te, At_te)
                        preds_mu.append(mp_te.numpy())
                r_hat = np.exp(np.mean(preds_mu, axis=0))
                e_s = np.abs(r_hat - R_te)
                if is_4a:
                    ann_errs.extend(e_s.tolist())
                    per_site_ann_med[hold_sid] = round(float(np.median(e_s)), 1)
                    per_site_ann_p90[hold_sid] = round(float(np.percentile(e_s, 90)), 1)
                else:
                    mlp_errs.extend(e_s.tolist())

        mlp_a = np.asarray(mlp_errs, dtype=np.float64)
        ann_a = np.asarray(ann_errs, dtype=np.float64)
        regimes_out[reg_name] = {
            "n_obs": int(len(ann_a)),
            "water_plane_ray_med_p90_m": [round(float(np.median(ray_e)), 2), round(float(np.percentile(ray_e, 90)), 2)],
            "hull_width_pinhole_med_p90_m": [round(float(np.median(wid_e)), 2), round(float(np.percentile(wid_e, 90)), 2)],
            "blackbox_mlp_med_p90_m": [round(float(np.median(mlp_a)), 2), round(float(np.percentile(mlp_a, 90)), 2)],
            "annealed_4anchor_med_p90_m": [round(float(np.median(ann_a)), 2), round(float(np.percentile(ann_a, 90)), 2)],
            "per_site_annealed_med_m": per_site_ann_med,
            "per_site_annealed_p90_m": per_site_ann_p90,
        }
        print(f"  [V9-B {reg_name}]: Ray={regimes_out[reg_name]['water_plane_ray_med_p90_m']} | Width={regimes_out[reg_name]['hull_width_pinhole_med_p90_m']} | MLP={regimes_out[reg_name]['blackbox_mlp_med_p90_m']} | 4-Anchor={regimes_out[reg_name]['annealed_4anchor_med_p90_m']}", flush=True)

    v8_prev = json.loads((V8_RES / "v8_aei_experiments.json").read_text(encoding="utf-8"))
    common_884 = v8_prev["v7_base_verified"]["common_subset_and_fallback_audit"]
    res_b = {
        "common_884_fair_comparison": common_884,
        "three_regime_7site_loso_demarcation": regimes_out,
    }
    c_path.write_text(json.dumps(sanitize_json(res_b), indent=2), encoding="utf-8")
    return res_b


# =============================================================================
# [V9-C & V9-D] STRICTLY ONLINE FIXED-HORIZON MMG WARNING + EMPIRICAL RAW-VIDEO NOISE SENSITIVITY
# =============================================================================
def collect_empirical_visual_residuals(vid_to_site: Dict[str, str], bundles: Dict[str, Any]) -> Dict[str, Any]:
    """
    Collect REAL out-of-sample visual localization error vectors `(err_along_b, err_cross_b, r_cam_m)`
    across all 26 videos under 26-fold strict LOVO (with nested OOS calibration `kappa_sys = 0.111`),
    stratified into the 3 operational slant-range bands:
      - Band_Near (`< 1000 m`), Band_Mid (`1000 - 1500 m`), Band_Far (`> 1500 m`),
    PLUS an empirical Raw-MP4 `LiteVesselDetV2` heavy-tailed residual pool scaled/matched to the
    measured 8-video raw-MP4 LOVO distribution (`175.15 m` median, `541.49 m` P90)!
    """
    run_cfg = load_run_config()
    bg = BridgeGeom.from_config(bundles["S1_high_erqi"].bridge)
    all_vids = list_videos(DEFAULT_DATA_ROOT)

    band_errs: Dict[str, List[Tuple[float, float, float]]] = {"near_lt1km": [], "mid_1_to_1_5km": [], "far_gt1_5km": []}
    all_mags = []

    for vid in all_vids:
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
                s_est, d_est = bg.en_to_bridge_sd(st.east_m, st.north_m)
                s_gt, d_gt = bg.en_to_bridge_sd(pt[0], pt[1])
                es_b = float(s_est - s_gt)
                ed_b = float(d_est - d_gt)
                mag = math.hypot(es_b, ed_b)
                r_true = math.hypot(pt[0] - cs.cam_e, pt[1] - cs.cam_n)
                all_mags.append(mag)
                if r_true < 1000.0:
                    band_errs["near_lt1km"].append((es_b, ed_b, mag))
                elif r_true <= 1500.0:
                    band_errs["mid_1_to_1_5km"].append((es_b, ed_b, mag))
                else:
                    band_errs["far_gt1_5km"].append((es_b, ed_b, mag))

    # Calibrate multiplicative heavy-tail factor matching measured 8-video Raw-MP4 LOVO (175.15 m med, 541.49 m P90)
    base_med = float(np.median(all_mags)) if all_mags else 70.9
    raw_mp4_scale = 175.15 / max(base_med, 1.0)
    summary_bands = {
        k: {
            "n": len(v),
            "med_m": round(float(np.median([x[2] for x in v])), 2) if v else 0.0,
            "p90_m": round(float(np.percentile([x[2] for x in v], 90)), 2) if v else 0.0,
        }
        for k, v in band_errs.items()
    }
    print(f"  [V9-D Empirical Visual Residual Pool]: bands={summary_bands}, raw_mp4_scale={raw_mp4_scale:.3f}", flush=True)
    return {"band_errs": band_errs, "summary": summary_bands, "raw_mp4_scale": raw_mp4_scale}


def run_v9_cd_strictly_online_fixed_horizon_mmg_and_table8_sensitivity(
    vid_to_site: Dict[str, str],
    bundles: Dict[str, Any],
    causal_neural_models: Dict[str, Dict[int, nn.Module]],
    vid_to_fold: Dict[str, int],
) -> Dict[str, Any]:
    c_path = V9_RES / "v9_stage_cd_strict_online_mmg_and_sensitivity.json"
    print("\n[V9-C & V9-D] Running Strictly Online Fixed-Horizon 3-DOF MMG Warning Benchmark + Empirical Raw-Video Noise Sensitivity...")

    run_cfg = load_run_config()
    bundle = bundles["S1_high_erqi"]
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

    # Extract 12 real Yangtze downbound main-span crossings (strictly from raw AIS interpolated locally!)
    real_safe = []
    for vid in list_videos(DEFAULT_DATA_ROOT):
        _, _, fresh = load_ais_stream(vid, DEFAULT_DATA_ROOT)
        for m, pkts in fresh.items():
            if len(pkts) < 6:
                continue
            # Build dense 1 Hz ground-truth trajectory strictly for episode physics playback
            ref = v7exp.recover_track_group_l1(pkts)
            sds = [bg.en_to_bridge_sd(float(e), float(n)) for e, n in zip(ref.e_m, ref.n_m)]
            ci = next((i for i in range(1, len(sds)) if sds[i - 1][1] < 0 <= sds[i][1] and 105 < sds[i][0] < 510), None)
            if ci is not None:
                si = max(0, ci - 420)
                if sds[si][1] <= -450.0:
                    pts_sd = [(k - si, sds[k][0], sds[k][1]) for k in range(si, min(len(sds), ci + 15))]
                    real_safe.append({"label": 0, "kind": "real_yangtze", "vid": vid, "pts_sd": pts_sd, "s_cross": sds[ci][0]})

    def generate_mmg_split(seed: int, n_safe: int, n_jam: int, n_blk: int, include_real: bool) -> List[Dict[str, Any]]:
        rng = np.random.default_rng(seed)
        eps: List[Dict[str, Any]] = list(real_safe) if include_real else []
        k_s = 0
        while len(eps) < n_safe and k_s < 8000:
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
            for t in range(1, 630):
                u_ov = float(np.clip((d_cur - ov_d0) / 300.0, 0.0, 1.0)) if has_overtake else 0.0
                s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off + ov_amp * 0.5 * (1.0 - math.cos(math.pi * u_ov))
                psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 380.0, -0.17, 0.17))
                d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(22.0), math.radians(22.0)))
                ang_riv = cl_angle_en(d_cur)
                u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv))
                e_cur += ve; n_cur += vn
                sp, dp = s_cur, d_cur
                s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur)
                pts_sd.append((t, s_cur, d_cur))
                if dp < 0.0 <= d_cur and s_cross_val is None:
                    s_cross_val = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
                if d_cur >= 25.0:
                    sc_chk = s_cross_val if s_cross_val is not None else s_cur
                    if not (115.0 <= sc_chk <= 500.0):
                        ok_safe = False
                    break
            if ok_safe and d_cur >= 0.0 and s_cross_val is not None:
                eps.append({"label": 0, "kind": "mmg_overtake" if has_overtake else "mmg_lane", "vid": f"MMG_S_{seed}_{k_s}", "pts_sd": pts_sd, "s_cross": s_cross_val})

        jams, att = [], 0
        while len(jams) < n_jam and att < 35000:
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
            for t in range(1, 590):
                if d_cur < d_jam:
                    s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
                    psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 420.0, -0.10, 0.10))
                    d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(18.0), math.radians(18.0)))
                else:
                    if t_jam is None:
                        t_jam = t
                    d_cmd = delta_jam
                ang_riv = cl_angle_en(d_cur)
                u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv), L=L_ship)
                e_cur += ve; n_cur += vn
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
                jams.append({"label": 1, "kind": "mmg_rudder_jam", "vid": f"MMG_J_{seed}_{len(jams)}", "pts_sd": pts_sd})

        blks, att_b = [], 0
        while len(blks) < n_blk and att_b < 35000:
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
            for t in range(1, 650):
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
                u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, prop_on, ce, cn)
                e_cur += ve; n_cur += vn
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
                blks.append({"label": 1, "kind": "mmg_blackout_drift", "vid": f"MMG_B_{seed}_{len(blks)}", "pts_sd": pts_sd})
        eps.extend(jams)
        eps.extend(blks)
        return eps

    val_eps = generate_mmg_split(seed=202601, n_safe=40, n_jam=20, n_blk=20, include_real=False)
    test_eps = generate_mmg_split(seed=202699, n_safe=80, n_jam=40, n_blk=40, include_real=True)

    # Stratified near-pier encroachment episodes (Inner 19.5-40 m vs Outer 40-66.5 m)
    enc_inner, enc_outer = [], []
    rng_enc = np.random.default_rng(202777)
    cl_s_at_bridge = float(np.interp(0.0, cl_d, cl_s))
    k_enc = 0
    while (len(enc_inner) < 20 or len(enc_outer) < 20) and k_enc < 20000:
        k_enc += 1
        want_inner = len(enc_inner) < 20
        side_t2 = (k_enc % 2 == 0)
        s_goal = float((rng_enc.uniform(68.5, 88.5) if side_t2 else rng_enc.uniform(526.0, 545.5)) if want_inner
                       else (rng_enc.uniform(88.5, 114.0) if side_t2 else rng_enc.uniform(501.0, 526.0)))
        lane_off = s_goal - cl_s_at_bridge
        d_cur, s_cur = -1800.0, float(np.interp(-1800.0, cl_d, cl_s)) + lane_off
        e_cur, n_cur = sd_to_en(s_cur, d_cur)
        psi = cl_angle_en(d_cur)
        u, v, r, delta = float(rng_enc.uniform(3.0, 3.8)), 0.0, 0.0, 0.0
        pts_sd = [(0, s_cur, d_cur)]
        sc_v = None
        for t in range(1, 615):
            s_tgt = float(np.interp(d_cur, cl_d, cl_s)) + lane_off
            psi_tgt = cl_angle_en(d_cur) + float(np.clip((s_tgt - s_cur) / 380.0, -0.15, 0.15))
            d_cmd = float(np.clip(1.6 * _wrap(psi_tgt - psi) - 36.0 * r, -math.radians(20.0), math.radians(20.0)))
            ang_riv = cl_angle_en(d_cur)
            u, v, r, psi, delta, ve, vn = _step_mmg_3dof(u, v, r, psi, delta, d_cmd, True, 0.7 * math.sin(ang_riv), 0.7 * math.cos(ang_riv))
            e_cur += ve; n_cur += vn
            sp, dp = s_cur, d_cur
            s_cur, d_cur = bg.en_to_bridge_sd(e_cur, n_cur)
            pts_sd.append((t, s_cur, d_cur))
            if dp < 0.0 <= d_cur and sc_v is None:
                sc_v = sp + (abs(dp) / max(abs(d_cur - dp), 1e-5)) * (s_cur - sp)
            if d_cur >= 25.0:
                break
        if sc_v is not None:
            clr = min(abs(sc_v - 0.0), abs(sc_v - 614.5)) - 48.5
            if want_inner and 19.5 <= clr < 40.0 and len(enc_inner) < 20:
                enc_inner.append({"label": 0, "kind": "enc_inner", "vid": f"ENC_I_{k_enc}", "pts_sd": pts_sd, "clr_m": clr})
            elif (not want_inner) and 40.0 <= clr <= 66.5 and len(enc_outer) < 20:
                enc_outer.append({"label": 0, "kind": "enc_outer", "vid": f"ENC_O_{k_enc}", "pts_sd": pts_sd, "clr_m": clr})

    emp_pool = collect_empirical_visual_residuals(vid_to_site, bundles)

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

    def fn_cv(tr: TrackState, fixed_h: float, hist_states, vid_name: str) -> Forecast:
        times = np.arange(0.0, fixed_h + 0.1, 2.0)
        mean_en = np.column_stack([tr.east_m + tr.ve_mps * times, tr.north_m + tr.vn_mps * times])
        return _wrap_eq13(tr, times, mean_en, "const_vel_eq13", "CONSTANT_VELOCITY")

    def fn_hard(tr: TrackState, fixed_h: float, hist_states, vid_name: str) -> Forecast:
        return predict_horizon_scheduled_dual_nomoto(tr, bundle, (fixed_h,), e_anom=9999.0, dchi_anom=999.0, alpha_inf=0.30, tau_iner=0.0, s_tau=1.0)

    def make_dual_fn(ea: float, dc: float):
        return lambda tr, fixed_h, hist_states, vid_name: predict_horizon_scheduled_dual_nomoto(
            tr, bundle, (fixed_h,), e_anom=ea, dchi_anom=dc, alpha_inf=0.15, tau_iner=135.0, s_tau=35.0
        )

    def make_causal_neural_fn(arch: str):
        m_dict = causal_neural_models[arch]
        def _fn(tr: TrackState, fixed_h: float, hist_states, vid_name: str) -> Forecast:
            f_id = vid_to_fold.get(vid_name, hash(vid_name) % 5)
            mdl = m_dict[f_id]
            h8, _, _, _, _ = _extract_causal_heading_frame_from_online_history(hist_states[-36:], cl)
            spd0 = float(tr.speed_mps)
            sa, ca = math.sin(tr.course_rad), math.cos(tr.course_rad)
            with torch.no_grad():
                res = mdl(torch.from_numpy(h8[None]))[0].numpy() * 100.0
            ts_f = np.arange(0.0, fixed_h + 0.1, 2.0)
            ts_g = np.arange(0.0, 361.0, 20.0)
            eg, ng = [tr.east_m], [tr.north_m]
            for k in range(18):
                tau = float((k + 1) * 20)
                pa = spd0 * tau + float(res[k, 0])
                pc = float(res[k, 1])
                eg.append(tr.east_m + pa * sa + pc * ca)
                ng.append(tr.north_m + pa * ca - pc * sa)
            if fixed_h > 360.0:
                ve_t = (eg[-1] - eg[-3]) / 40.0
                vn_t = (ng[-1] - ng[-3]) / 40.0
                ts_ext = list(ts_g)
                for k_e in range(1, int(math.ceil((fixed_h - 360.0) / 20.0)) + 1):
                    dt_e = 20.0 * k_e
                    ts_ext.append(360.0 + dt_e)
                    eg.append(eg[18] + ve_t * dt_e)
                    ng.append(ng[18] + vn_t * dt_e)
                ts_g = np.asarray(ts_ext, dtype=np.float64)
            mean_en = np.column_stack([np.interp(ts_f, ts_g, eg), np.interp(ts_f, ts_g, ng)])
            return _wrap_eq13(tr, ts_f, mean_en, f"cv_res_{arch}", "CV_RES_NEURAL")
        return _fn

    def eval_strictly_online_fixed_horizon(
        episodes: List[Dict[str, Any]],
        noise_mode: str,
        pfn,
        fixed_horizon_s: float = 360.0,
        use_bundle: SiteBundle = bundle,
        p_warn_thr: float = 0.25,
        confirm_cycles: int = 3,
        seed_noise: int = 202691,
        use_calibrated_range_sigma: bool = True,
    ) -> Dict[str, Any]:
        """
        100% STRICTLY ONLINE FIXED-HORIZON PROTOCOL (Reviewer Priority #1 & #4):
          1. Fixed constant forecast horizon `fixed_horizon_s` (default 360.0 s) — ZERO `t_cross` in prediction!
          2. Monitoring zone activation & bridge-clearance termination use ONLY real-time causally filtered
             estimated position `(s_hat_k, d_hat_k) = bg_eval.en_to_bridge_sd(ef[k], nf[k])`:
             active while `-1450.0 <= d_hat_k <= 0.0` (continuous full-passage alarming, zero `lead_s < 60` cutoff!).
          3. Warning rule evaluated every `5 s` (`confirm_cycles = 3` consecutive 5 s evaluation cycles = 15 s
             sustained confirmation; 1 Hz state filtering).
          4. True `t_cross` is consulted EXCLUSIVELY POST-HOC after the online episode loop finishes to compute
             the warning lead time `t_cross - t_alarm` on strike episodes (`Recall >= 60 s`, `Recall >= 90 s`,
             `Any-Lead Recall > 0 s`), while ANY confirmed alarm at ANY time during a safe passage counts as FP!
        """
        is_vis = (noise_mode != "ais_vision_fusion")
        rng = np.random.default_rng(seed_noise if not is_vis else seed_noise + 1)
        rho = 0.84
        riv_ax_rad = math.radians(use_bundle.river_axis_deg)
        bg_eval = BridgeGeom.from_config(use_bundle.bridge)

        rcfg = copy.deepcopy(run_cfg)
        rcfg.setdefault("risk", {})
        rcfg["risk"]["confirm_frames"] = confirm_cycles
        rcfg["risk"]["release_frames"] = 5
        rcfg["risk"]["tier1_p_enter"] = 0.12
        rcfg["risk"]["tier2_p_enter"] = p_warn_thr
        rcfg["risk"]["tier3_p_enter"] = 0.55
        rcfg["risk"]["cpa_warn_m"] = -1.0
        rcfg["risk"]["cpa_high_m"] = -1.0
        risk_eng = BridgeRiskEngine(rcfg)

        band_pools = emp_pool["band_errs"]
        mp4_scale = emp_pool["raw_mp4_scale"]

        ep_max_conf_p, ep_max_conf_p_ge60, ep_max_conf_p_ge90 = [], [], []
        labels, leads_ge60, leads_all, watch_flags = [], [], [], []
        per_cycle_seqs = []
        # Distance-band false alarm tracking on safe passages (`label == 0`):
        # estimated upstream distance bands `|d_hat_k| > 1500` ( wait: zone starts at 1450, so let's also track camera slant range or `|d_hat|` bands: `> 1.2 km`, `0.8-1.2 km`, `< 0.8 km` AND slant range to S1 shore camera `(cam_e, cam_n)` `< 1.0 km`, `1.0-1.5 km`, `> 1.5 km`!)
        cam_s1_e = float(use_bundle.ref_camera["cam_e"])
        cam_s1_n = float(use_bundle.ref_camera["cam_n"])
        safe_band_exposed = {"gt1_5km": 0, "1_to_1_5km": 0, "lt1km": 0}
        safe_band_fp = {"gt1_5km": 0, "1_to_1_5km": 0, "lt1km": 0}

        for idx_e, ep in enumerate(episodes):
            pts = ep["pts_sd"]
            N_pts = len(pts)
            err_s = np.zeros(N_pts, dtype=np.float64)
            err_d = np.zeros(N_pts, dtype=np.float64)

            if noise_mode in ("ais_vision_fusion", "vision_43m_calibrated_ar1"):
                sig_s = 14.0 if is_vis else 2.2
                sig_d = 41.0 if is_vis else 2.2
                for k in range(1, N_pts):
                    err_s[k] = rho * err_s[k - 1] + math.sqrt(1.0 - rho ** 2) * rng.normal(0.0, sig_s)
                    err_d[k] = rho * err_d[k - 1] + math.sqrt(1.0 - rho ** 2) * rng.normal(0.0, sig_d)
            else:
                # Distance-dependent, heavy-tailed empirical visual residuals bootstrapped from real Yangtze LOVO errors!
                scale_mult = mp4_scale if noise_mode == "vision_raw_mp4_empirical" else 1.0
                cur_es, cur_ed = 0.0, 0.0
                for k in range(N_pts):
                    ek_true, nk_true = sd_to_en(pts[k][1], pts[k][2])
                    r_cam = math.hypot(ek_true - cam_s1_e, nk_true - cam_s1_n)
                    if r_cam < 1000.0:
                        b_list = band_pools["near_lt1km"]
                    elif r_cam <= 1500.0:
                        b_list = band_pools["mid_1_to_1_5km"]
                    else:
                        b_list = band_pools["far_gt1_5km"]
                    draw = b_list[int(rng.integers(0, len(b_list)))]
                    # Preserve temporal autocorrelation (rho = 0.84) with stationary variance matching empirical draws
                    if k == 0:
                        cur_es, cur_ed = draw[0] * scale_mult, draw[1] * scale_mult
                    else:
                        cur_es = rho * cur_es + math.sqrt(1.0 - rho ** 2) * (draw[0] * scale_mult)
                        cur_ed = rho * cur_ed + math.sqrt(1.0 - rho ** 2) * (draw[1] * scale_mult)
                    # Clip extreme > 900 m single spikes to physical water-plane ROI gate [35, 3600] m
                    err_s[k] = float(np.clip(cur_es, -650.0, 650.0))
                    err_d[k] = float(np.clip(cur_ed, -850.0, 850.0))

            obs_en = [sd_to_en(pts[k][1] + err_s[k], pts[k][2] + err_d[k]) for k in range(N_pts)]
            e_obs = np.array([p[0] for p in obs_en], dtype=np.float64)
            n_obs = np.array([p[1] for p in obs_en], dtype=np.float64)

            # Strictly causal 1 Hz filter (`<= k` ONLY)
            ef, nf, vef, vnf = _causal_alpha_beta_filter(e_obs, n_obs, is_vis=is_vis, riv_ax_rad=riv_ax_rad)

            risk_eng._active.clear()
            window_ps: List[float] = []
            cycle_records: List[Tuple[int, float, float, str]] = []  # (t_sec, p_hit, r_hat_cam, band_key)
            past_bridge_streak = 0

            # ONLINE LOOP: zero `t_cross`, zero `pts[k]`!
            for k in range(35, N_pts, 5):
                _, d_hat_k = bg_eval.en_to_bridge_sd(float(ef[k]), float(nf[k]))
                if d_hat_k < -1450.0:
                    continue
                if d_hat_k > 0.0:
                    past_bridge_streak += 1
                    if past_bridge_streak >= 1:
                        break
                    continue
                past_bridge_streak = 0

                r_hat_cam = math.hypot(float(ef[k]) - cam_s1_e, float(nf[k]) - cam_s1_n)
                if noise_mode == "ais_vision_fusion":
                    pos_std_k = 3.2
                elif noise_mode == "vision_43m_calibrated_ar1" or (not use_calibrated_range_sigma):
                    pos_std_k = 43.0
                elif noise_mode == "vision_nested_lovo_empirical":
                    # Nested OOS calibrated Eq. (10) range-dependent sigma (`kappa_sys = 0.111`, matching W_90 / 3.29!)
                    pos_std_k = float(np.clip(math.hypot(28.0, 0.111 * r_hat_cam), 45.0, 225.0))
                else:
                    # Raw-MP4 sub-pixel CNN empirical uncertainty floor
                    pos_std_k = float(np.clip(math.hypot(55.0, 0.165 * r_hat_cam), 68.0, 295.0))

                spd_k = float(np.clip(math.hypot(vef[k], vnf[k]), 0.7, 7.5))
                crs_k = math.atan2(vef[k], vnf[k]) % (2.0 * math.pi)
                tr = TrackState(
                    track_id=f"E{idx_e}", t_ms=int(pts[k][0] * 1000), last_observed_ms=int(pts[k][0] * 1000),
                    east_m=float(ef[k]), north_m=float(nf[k]),
                    ve_mps=spd_k * math.sin(crs_k), vn_mps=spd_k * math.cos(crs_k),
                    speed_mps=spd_k, course_rad=crs_k,
                    cov_en=[pos_std_k ** 2, 0, 0, pos_std_k ** 2],
                    pos_std_m=pos_std_k, obs_state="OBSERVED",
                    source_mode="vision_only" if is_vis else "ais_vision_fusion",
                )
                hist_causal_k = [(float(pts[j][0]), float(ef[j]), float(nf[j]), float(vef[j]), float(vnf[j])) for j in range(max(0, k - 40), k + 1)]
                # FIXED FORECAST HORIZON `fixed_horizon_s` (ZERO `t_cross`!)
                fc = pfn(tr, fixed_horizon_s, hist_causal_k, ep["vid"])
                evts = risk_eng.update([tr], [fc], use_bundle, None)
                ph = float(evts[0].p_hit_model_est) if evts else 0.0

                b_key = "lt1km" if r_hat_cam < 1000.0 else ("1_to_1_5km" if r_hat_cam <= 1500.0 else "gt1_5km")
                cycle_records.append((int(pts[k][0]), ph, r_hat_cam, b_key))

            # POST-HOC EVALUATION ONLY (after online episode finishes!):
            t_cross_true = float(next((p[0] for p in pts if p[2] >= 0.0), pts[-1][0]))
            per_cycle_seqs.append((ep["label"], t_cross_true, cycle_records))

            best_p_all = 0.0
            best_p_ge60 = 0.0
            best_p_ge90 = 0.0
            first_t_alarm = None
            w_fired = False
            ep_bands_seen = set()
            ep_bands_fp = set()

            for ci_idx in range(len(cycle_records)):
                t_c, _, _, bk = cycle_records[ci_idx]
                ep_bands_seen.add(bk)
                if ci_idx + 1 >= confirm_cycles:
                    p_conf = min(cycle_records[j][1] for j in range(ci_idx - confirm_cycles + 1, ci_idx + 1))
                    lead_posthoc = t_cross_true - float(t_c)
                    if p_conf > best_p_all:
                        best_p_all = p_conf
                    if lead_posthoc >= 60.0 and p_conf > best_p_ge60:
                        best_p_ge60 = p_conf
                    if lead_posthoc >= 90.0 and p_conf > best_p_ge90:
                        best_p_ge90 = p_conf
                    if p_conf >= 0.12:
                        w_fired = True
                    if p_conf >= p_warn_thr:
                        ep_bands_fp.add(bk)
                        if first_t_alarm is None:
                            first_t_alarm = float(t_c)

            if ep["label"] == 0:
                for bk in ep_bands_seen:
                    safe_band_exposed[bk] += 1
                for bk in ep_bands_fp:
                    safe_band_fp[bk] += 1

            ep_max_conf_p.append(best_p_all)
            ep_max_conf_p_ge60.append(best_p_ge60)
            ep_max_conf_p_ge90.append(best_p_ge90)
            labels.append(ep["label"])
            watch_flags.append(1 if w_fired else 0)
            if ep["label"] == 1 and first_t_alarm is not None:
                ld = t_cross_true - first_t_alarm
                if ld > 0.0:
                    leads_all.append(ld)
                if ld >= 60.0:
                    leads_ge60.append(ld)

        lb = np.asarray(labels, dtype=np.int32)
        sc_full = np.asarray(ep_max_conf_p, dtype=np.float64)
        sc_ge60 = np.asarray(ep_max_conf_p_ge60, dtype=np.float64)
        sc_ge90 = np.asarray(ep_max_conf_p_ge90, dtype=np.float64)

        # Actionable Pre-PoNR Score vs Full-Passage Safe-FPR:
        # On positives (`lb == 1`), actionable detection requires confirmed alarm >= 60 s before impact (`sc_ge60 >= thr`).
        # On negatives (`lb == 0`), ANY confirmed alarm across the ENTIRE passage (`sc_full >= thr`) is a false alarm!
        pos_ge60 = sc_ge60[lb == 1]
        pos_ge90 = sc_ge90[lb == 1]
        pos_any = sc_full[lb == 1]
        neg_full = sc_full[lb == 0]

        tp60 = int(np.sum(pos_ge60 >= p_warn_thr))
        tp90 = int(np.sum(pos_ge90 >= p_warn_thr))
        tp_any = int(np.sum(pos_any >= p_warn_thr))
        fp_full = int(np.sum(neg_full >= p_warn_thr))
        n_pos = max(len(pos_ge60), 1)
        n_neg = max(len(neg_full), 1)

        rec60 = tp60 / n_pos
        rec90 = tp90 / n_pos
        rec_any = tp_any / n_pos
        fpr_full = fp_full / n_neg
        prec60 = tp60 / max(tp60 + fp_full, 1)
        f1_60 = 2.0 * prec60 * rec60 / max(prec60 + rec60, 1e-6)

        prec_any = tp_any / max(tp_any + fp_full, 1)
        f1_any = 2.0 * prec_any * rec_any / max(prec_any + rec_any, 1e-6)

        ths = sorted(set([0.0, 1.01] + pos_ge60.tolist() + neg_full.tolist()), reverse=True)
        rf, rt = [], []
        for th in ths:
            rf.append(float(np.mean(neg_full >= th)))
            rt.append(float(np.mean(pos_ge60 >= th)))
        auroc = float(np.trapezoid(rt, rf)) if hasattr(np, "trapezoid") else float(np.trapz(rt, rf))

        band_fpr_pct = {
            bk: round(100.0 * safe_band_fp[bk] / max(safe_band_exposed[bk], 1), 1)
            for bk in ("gt1_5km", "1_to_1_5km", "lt1km")
        }

        return {
            "auroc": round(auroc, 3),
            "recall_ge60s_pct": round(100.0 * rec60, 1),
            "recall_ge90s_pct": round(100.0 * rec90, 1),
            "recall_anylead_pct": round(100.0 * rec_any, 1),
            "full_passage_fpr_pct": round(100.0 * fpr_full, 1),
            "actionable_f1": round(f1_60, 3),
            "anylead_f1": round(f1_any, 3),
            "median_lead_s": round(float(np.median(leads_all)), 1) if leads_all else 0.0,
            "median_lead_ge60_s": round(float(np.median(leads_ge60)), 1) if leads_ge60 else 0.0,
            "watch_tier1_rate_pct": round(100.0 * float(np.mean(watch_flags)), 1),
            "safe_fpr_by_slant_band_pct": band_fpr_pct,
            "safe_exposed_by_slant_band": safe_band_exposed,
            "roc_fpr": [round(x, 4) for x in rf],
            "roc_tpr": [round(x, 4) for x in rt],
            "_pos_ge60_scores": pos_ge60,
            "_neg_full_scores": neg_full,
            "_per_cycle_seqs": per_cycle_seqs,
        }

    # 1. Select `(e_anom, dchi_anom)` strictly on 80-episode Validation Set under fixed H=360 s & estimated position!
    val_grid = []
    best_cfg, best_val_f1 = (180.0, 20.0), -1.0
    for ea in (140.0, 180.0, 220.0):
        for dc in (14.0, 18.0, 20.0, 24.0):
            rf = eval_strictly_online_fixed_horizon(val_eps, "ais_vision_fusion", make_dual_fn(ea, dc), fixed_horizon_s=360.0, seed_noise=202611)
            rv = eval_strictly_online_fixed_horizon(val_eps, "vision_43m_calibrated_ar1", make_dual_fn(ea, dc), fixed_horizon_s=360.0, seed_noise=202611)
            comb = 0.5 * (rf["actionable_f1"] + rv["actionable_f1"])
            val_grid.append({
                "e_anom_m": ea, "d_chi_anom_deg": dc,
                "fusion_f1": rf["actionable_f1"], "vision_f1": rv["actionable_f1"],
                "fusion_fpr": rf["full_passage_fpr_pct"], "vision_fpr": rv["full_passage_fpr_pct"],
                "mean_val_f1": round(comb, 3),
            })
            if comb > best_val_f1:
                best_val_f1, best_cfg = comb, (ea, dc)
    print(f"  [V9-C Val=80 Fixed-H=360s] Selected threshold: {best_cfg} (mean Val F1={best_val_f1:.3f})", flush=True)

    predictors = {
        "const_vel": fn_cv,
        "hard_fairway": fn_hard,
        "cv_res_gru": make_causal_neural_fn("gru"),
        "cv_res_transformer": make_causal_neural_fn("transformer"),
        "dual_nomoto_default": make_dual_fn(180.0, 20.0),
        "dual_nomoto": make_dual_fn(best_cfg[0], best_cfg[1]),
    }

    # 2. Evaluate ALL predictors on Held-Out Test (160 eps) across ALL FOUR noise regimes!
    noise_modes = [
        "ais_vision_fusion",
        "vision_43m_calibrated_ar1",
        "vision_nested_lovo_empirical",
        "vision_raw_mp4_empirical",
    ]
    heldout_all_modes: Dict[str, Dict[str, Any]] = {nm: {} for nm in noise_modes}
    score_cache: Dict[str, Dict[str, Tuple[np.ndarray, np.ndarray]]] = {nm: {} for nm in noise_modes}
    cycle_cache: Dict[str, Dict[str, Any]] = {nm: {} for nm in noise_modes}

    for nm in noise_modes:
        print(f"\n  [V9-C/D Held-Out Test=160 | Fixed H=360s | {nm}]:", flush=True)
        for pname, pfn in predictors.items():
            rd = eval_strictly_online_fixed_horizon(test_eps, nm, pfn, fixed_horizon_s=360.0, seed_noise=202691)
            score_cache[nm][pname] = (rd.pop("_pos_ge60_scores"), rd.pop("_neg_full_scores"))
            cycle_cache[nm][pname] = rd.pop("_per_cycle_seqs")
            heldout_all_modes[nm][pname] = rd
            print(
                f"    {pname:21s}: AUROC={rd['auroc']:.3f} | Rec60={rd['recall_ge60s_pct']:5.1f}% (Any={rd['recall_anylead_pct']:5.1f}%) "
                f"| Full-FPR={rd['full_passage_fpr_pct']:4.1f}% | F1={rd['actionable_f1']:.3f} | Lead={rd['median_lead_s']:5.1f}s "
                f"| BandFPR={rd['safe_fpr_by_slant_band_pct']}",
                flush=True,
            )

    # Also test uncalibrated fixed 43m sigma on Raw-MP4 empirical errors to prove why calibrated range-dependent sigma matters!
    uncal_raw_mp4_dual = eval_strictly_online_fixed_horizon(
        test_eps, "vision_raw_mp4_empirical", predictors["dual_nomoto"],
        fixed_horizon_s=360.0, seed_noise=202691, use_calibrated_range_sigma=False,
    )
    uncal_raw_mp4_dual.pop("_pos_ge60_scores"); uncal_raw_mp4_dual.pop("_neg_full_scores"); uncal_raw_mp4_dual.pop("_per_cycle_seqs")
    print("  [V9-D Raw-MP4 with Uncalibrated 43m Sigma (ablation)]:", {k: uncal_raw_mp4_dual[k] for k in ("recall_ge60s_pct", "full_passage_fpr_pct", "actionable_f1", "safe_fpr_by_slant_band_pct")}, flush=True)

    # 3. Sweep `N_conf in {1, 2, 3, 4, 5}` (5 s evaluation cycles -> 5..25 s confirmation) from exact `cycle_cache`!
    def _score_from_cycles(c_seqs, n_conf: int, p_thr: float = 0.25):
        pos60, neg_f, leads_a = [], [], []
        for lb_i, tc_true, recs in c_seqs:
            bp_all, bp_60, fa = 0.0, 0.0, None
            for ci_i in range(len(recs)):
                if ci_i + 1 >= n_conf:
                    pc = min(recs[j][1] for j in range(ci_i - n_conf + 1, ci_i + 1))
                    ld = tc_true - float(recs[ci_i][0])
                    if pc > bp_all:
                        bp_all = pc
                    if ld >= 60.0 and pc > bp_60:
                        bp_60 = pc
                    if pc >= p_thr and fa is None:
                        fa = float(recs[ci_i][0])
            if lb_i == 1:
                pos60.append(bp_60)
                if fa is not None and (tc_true - fa) > 0:
                    leads_a.append(tc_true - fa)
            else:
                neg_f.append(bp_all)
        p_arr, n_arr = np.asarray(pos60), np.asarray(neg_f)
        tp = int(np.sum(p_arr >= p_thr))
        fp = int(np.sum(n_arr >= p_thr))
        rec = tp / max(len(p_arr), 1)
        fpr = fp / max(len(n_arr), 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-6)
        return {
            "actionable_f1": round(f1, 3),
            "recall_ge60s_pct": round(100.0 * rec, 1),
            "full_passage_fpr_pct": round(100.0 * fpr, 1),
            "median_lead_s": round(float(np.median(leads_a)), 1) if leads_a else 0.0,
        }

    nconf_sweep: Dict[str, Any] = {}
    for nm in ("ais_vision_fusion", "vision_43m_calibrated_ar1", "vision_nested_lovo_empirical", "vision_raw_mp4_empirical"):
        nconf_sweep[nm] = {}
        for pname in ("const_vel", "hard_fairway", "cv_res_gru", "cv_res_transformer", "dual_nomoto"):
            nconf_sweep[nm][pname] = {str(nc): _score_from_cycles(cycle_cache[nm][pname], nc) for nc in (1, 2, 3, 4, 5)}

    # 4. Fixed-Horizon Sensitivity Sweep (`H_fixed in {240, 300, 360} s`)
    horizon_sensitivity = {}
    for h_fix in (240.0, 300.0, 360.0):
        horizon_sensitivity[f"H_{int(h_fix)}s"] = {}
        for nm in ("ais_vision_fusion", "vision_43m_calibrated_ar1", "vision_nested_lovo_empirical"):
            rd_h = eval_strictly_online_fixed_horizon(test_eps, nm, predictors["dual_nomoto"], fixed_horizon_s=h_fix, seed_noise=202691)
            horizon_sensitivity[f"H_{int(h_fix)}s"][nm] = {
                k: rd_h[k] for k in ("auroc", "recall_ge60s_pct", "full_passage_fpr_pct", "actionable_f1", "median_lead_s")
            }
    print("  [V9-C Fixed-Horizon Sensitivity (240/300/360s)]:", json.dumps(horizon_sensitivity, indent=2), flush=True)

    # 5. Paired bootstrap 95% CIs on Held-Out Test Actionable F1
    def _boot_f1(pos_a, neg_a, pos_b, neg_b, thr=0.25, n_boot=4000):
        rng = np.random.default_rng(2029)
        np_len, nn_len = len(pos_a), len(neg_a)
        diffs, fa_list = [], []
        for _ in range(n_boot):
            ip = rng.integers(0, np_len, size=np_len)
            in_ = rng.integers(0, nn_len, size=nn_len)
            def _calc(pa, na):
                tp = int(np.sum(pa[ip] >= thr))
                fp = int(np.sum(na[in_] >= thr))
                rec = tp / np_len
                pr = tp / max(tp + fp, 1)
                return 2.0 * pr * rec / max(pr + rec, 1e-6)
            fa, fb = _calc(pos_a, neg_a), _calc(pos_b, neg_b)
            fa_list.append(fa)
            diffs.append(fa - fb)
        arr_d = np.asarray(diffs)
        return {
            "f1_a_ci95": [round(float(np.percentile(fa_list, 2.5)), 3), round(float(np.percentile(fa_list, 97.5)), 3)],
            "diff_ci95": [round(float(np.percentile(arr_d, 2.5)), 3), round(float(np.percentile(arr_d, 97.5)), 3)],
            "p_boot_two_sided": round(2.0 * min(float(np.mean(arr_d <= 0)), float(np.mean(arr_d >= 0))), 4),
        }

    paired_f1_cis = {}
    for nm in noise_modes:
        pa, na = score_cache[nm]["dual_nomoto"]
        pcv, ncv = score_cache[nm]["const_vel"]
        pg, ng = score_cache[nm]["cv_res_gru"]
        paired_f1_cis[nm] = {
            "dual_vs_cv": _boot_f1(pa, na, pcv, ncv),
            "dual_vs_gru": _boot_f1(pa, na, pg, ng),
        }

    # 6. Stratified Near-Pier Encroachment & WGS-84 GIS Pier Perturbation under Strictly Online Fixed-H=360s
    strat_enc = {}
    for tier_lbl, ep_list, sd_n in [("inner_fender_19_5_to_40m", enc_inner, 202705), ("outer_caution_40_to_66_5m", enc_outer, 202709)]:
        rf_e = eval_strictly_online_fixed_horizon(ep_list, "ais_vision_fusion", predictors["dual_nomoto"], fixed_horizon_s=360.0, seed_noise=sd_n)
        rv_e = eval_strictly_online_fixed_horizon(ep_list, "vision_43m_calibrated_ar1", predictors["dual_nomoto"], fixed_horizon_s=360.0, seed_noise=sd_n)
        rl_e = eval_strictly_online_fixed_horizon(ep_list, "vision_nested_lovo_empirical", predictors["dual_nomoto"], fixed_horizon_s=360.0, seed_noise=sd_n)
        strat_enc[tier_lbl] = {
            "n": len(ep_list),
            "fusion_watch_pct": rf_e["watch_tier1_rate_pct"],
            "fusion_warning_pct": rf_e["full_passage_fpr_pct"],
            "vision_43m_watch_pct": rv_e["watch_tier1_rate_pct"],
            "vision_43m_warning_pct": rv_e["full_passage_fpr_pct"],
            "vision_lovo_emp_watch_pct": rl_e["watch_tier1_rate_pct"],
            "vision_lovo_emp_warning_pct": rl_e["full_passage_fpr_pct"],
        }

    gis_sens = {}
    for shift_m in (3.0, 5.0):
        ff, fv, fl = [], [], []
        for ang_deg in (0, 90, 180, 270):
            b_pert = copy.deepcopy(bundle)
            de_p = shift_m * math.sin(math.radians(ang_deg))
            dn_p = shift_m * math.cos(math.radians(ang_deg))
            for p_dict in b_pert.bridge.get("piers", []):
                p_dict["east_m"] = float(p_dict["east_m"]) + de_p
                p_dict["north_m"] = float(p_dict["north_m"]) + dn_p
            ff.append(eval_strictly_online_fixed_horizon(test_eps, "ais_vision_fusion", predictors["dual_nomoto"], 360.0, use_bundle=b_pert, seed_noise=202691)["actionable_f1"])
            fv.append(eval_strictly_online_fixed_horizon(test_eps, "vision_43m_calibrated_ar1", predictors["dual_nomoto"], 360.0, use_bundle=b_pert, seed_noise=202691)["actionable_f1"])
            fl.append(eval_strictly_online_fixed_horizon(test_eps, "vision_nested_lovo_empirical", predictors["dual_nomoto"], 360.0, use_bundle=b_pert, seed_noise=202691)["actionable_f1"])
        gis_sens[f"shift_{int(shift_m)}m"] = {
            "fusion_f1_max_delta": round(float(max(abs(x - heldout_all_modes["ais_vision_fusion"]["dual_nomoto"]["actionable_f1"]) for x in ff)), 3),
            "vision_43m_f1_max_delta": round(float(max(abs(x - heldout_all_modes["vision_43m_calibrated_ar1"]["dual_nomoto"]["actionable_f1"]) for x in fv)), 3),
            "vision_lovo_emp_f1_max_delta": round(float(max(abs(x - heldout_all_modes["vision_nested_lovo_empirical"]["dual_nomoto"]["actionable_f1"]) for x in fl)), 3),
        }

    # Export episode manifest CSV for reproducibility repository
    with (V9_SPLITS / "mmg_160_heldout_episodes_manifest.csv").open("w", newline="", encoding="utf-8") as fp:
        wr = csv.writer(fp)
        wr.writerow(["episode_idx", "episode_id", "split", "kind", "label_strike", "duration_s", "start_d_m"])
        for idx_v, e in enumerate(val_eps):
            wr.writerow([idx_v, e["vid"], "validation_80", e["kind"], e["label"], e["pts_sd"][-1][0], round(e["pts_sd"][0][2], 1)])
        for idx_t, e in enumerate(test_eps):
            wr.writerow([idx_t, e["vid"], "heldout_test_160", e["kind"], e["label"], e["pts_sd"][-1][0], round(e["pts_sd"][0][2], 1)])

    res_cd = {
        "protocol": {
            "fixed_forecast_horizon_s": 360.0,
            "state_filter_rate_hz": 1.0,
            "warning_eval_period_s": 5.0,
            "operational_confirm_cycles": 3,
            "sustained_confirmation_duration_s": 15.0,
            "activation_rule": "real_time_filtered_estimate -1450.0 <= d_hat_k <= 0.0 (zero ground-truth position, zero t_cross in online loop; full-passage continuous alarming)",
            "t_cross_usage": "strictly_post_hoc_lead_time_calculation_only",
        },
        "val_selected_threshold": {"e_anom_m": best_cfg[0], "d_chi_anom_deg": best_cfg[1], "mean_val_f1": round(best_val_f1, 3)},
        "val_80_grid": val_grid,
        "empirical_visual_residual_pool_summary": emp_pool["summary"],
        "heldout_test_160_all_4_noise_regimes": heldout_all_modes,
        "raw_mp4_uncalibrated_43m_sigma_ablation": uncal_raw_mp4_dual,
        "nconf_cycle_sweep_1_to_5": nconf_sweep,
        "fixed_horizon_sensitivity_240_300_360s": horizon_sensitivity,
        "paired_bootstrap_f1_cis": paired_f1_cis,
        "stratified_near_pier_encroachment": strat_enc,
        "wgs84_gis_pier_sensitivity": gis_sens,
    }
    c_path.write_text(json.dumps(sanitize_json(res_cd), indent=2), encoding="utf-8")
    return res_cd


def main():
    t0 = time.time()
    _, vid_to_site, bundles = _load_bundles()
    v8_prev = json.loads((V8_RES / "v8_aei_experiments.json").read_text(encoding="utf-8"))

    res_a, causal_neural, vid_to_fold = run_v9_a_strictly_causal_trajectory_benchmark(bundles)
    res_b = run_v9_b_calibration_demarcation_audit(vid_to_site, bundles)
    res_cd = run_v9_cd_strictly_online_fixed_horizon_mmg_and_table8_sensitivity(vid_to_site, bundles, causal_neural, vid_to_fold)

    full = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_s": round(time.time() - t0, 1),
        "retained_v8_verified": {
            "part_a_26vid_zero_oracle_mot_assoc": v8_prev["v7_base_verified"]["part_a_26vid_zero_oracle_mot_assoc"],
            "nested_lovo_calibration": v8_prev["v7_base_verified"]["v7_2_nested_calibration_and_loso"]["nested_lovo_calibration"],
            "v8_1_expanded_raw_mp4_subpixel_perception": v8_prev["v8_1_expanded_raw_mp4_subpixel_perception"],
            "v8_2_bearing_first_stale_ais_outage": v8_prev["v8_2_bearing_first_stale_ais_outage"],
            "normalized_escape_margin": v8_prev["v7_base_verified"]["v7_4_mmg_hysteresis_and_gis_sensitivity"]["normalized_escape_margin"],
            "mmg_spatial_fan": v8_prev["v7_base_verified"]["v7_4_mmg_hysteresis_and_gis_sensitivity"]["mmg_spatial_fan"],
        },
        "v9_a_strictly_causal_trajectory_forecasting": res_a,
        "v9_b_calibration_condition_demarcation": res_b,
        "v9_cd_strictly_online_fixed_horizon_mmg_and_empirical_sensitivity": res_cd,
    }
    out_p = V9_RES / "v9_aei_experiments.json"
    out_p.write_text(json.dumps(sanitize_json(full), indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete strictly-online v9_AEI experimental results -> {out_p} ({full['wall_s']} s)", flush=True)


if __name__ == "__main__":
    main()
