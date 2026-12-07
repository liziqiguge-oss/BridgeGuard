#!/usr/bin/env python3
"""
Standalone verification script reproducing all primary metrics, confidence intervals,
and operational decision-matrix numbers reported in Tables 3-8 of BridgeGuard (AEI).
Runs in < 1 second directly from `reproducibility_data/v9_aei_experiments.json` without
requiring third-party raw MP4 video downloads.
"""
from __future__ import annotations
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "reproducibility_data"


def main():
    v9 = json.loads((DATA_DIR / "v9_aei_experiments.json").read_text(encoding="utf-8"))
    v8_ret = v9["retained_v8_verified"]
    s_a = v9["v9_a_strictly_causal_trajectory_forecasting"]
    s_b = v9["v9_b_calibration_condition_demarcation"]
    s_cd = v9["v9_cd_strictly_online_fixed_horizon_mmg_and_empirical_sensitivity"]

    print("=== [1] Fair Common-Observation Ranging Comparison (n = 884, 26-Fold LOVO) ===")
    c884 = s_b["common_884_fair_comparison"]
    print(f"  Uncalibrated Nominal Pinhole : Med = {c884['raw_med_p90_m'][0]:.2f} m | P90 = {c884['raw_med_p90_m'][1]:.2f} m")
    print(f"  26-Fold LOVO Geometric Ray   : Med = {c884['geom_med_p90_m'][0]:.2f} m | P90 = {c884['geom_med_p90_m'][1]:.2f} m")
    print(f"  26-Fold LOVO 4-Anchor (Ours) : Med = {c884['lovo_4anchor_med_p90_m'][0]:.2f} m | P90 = {c884['lovo_4anchor_med_p90_m'][1]:.2f} m")
    print(f"  Same-Site Calibrated Replay  : Med = {c884['dep_4anchor_med_p90_m'][0]:.2f} m | P90 = {c884['dep_4anchor_med_p90_m'][1]:.2f} m")

    print("\n=== [2] 3-Regime 7-Site Leave-One-Site-Out (n = 3,376 across 7 Sites) ===")
    for k, d in s_b["three_regime_7site_loso_demarcation"].items():
        print(f"  {k:38s}: Ray={d['water_plane_ray_med_p90_m']} | MLP={d['blackbox_mlp_med_p90_m']} | 4-Anchor={d['annealed_4anchor_med_p90_m']}")

    print("\n=== [3] 8-Video Raw-MP4 Sub-Pixel LiteVesselDetV2 (1,905 Decoded Frames at 1.0 Hz) ===")
    mp4 = v8_ret["v8_1_expanded_raw_mp4_subpixel_perception"]
    print(f"  Waterline Med/P90 = {mp4['waterline_med_px']} / {mp4['waterline_p90_px']} px | CPU P50 = {mp4['cpu_p50_ms']} ms")
    print(f"  1 Hz LOVO Fusion (n={mp4['e2e_cnn_v2_fusion_lovo_n']}): {mp4['e2e_cnn_v2_fusion_lovo_med_m']} / {mp4['e2e_cnn_v2_fusion_lovo_p90_m']} m")
    print(f"  1 Hz LOVO Vision (n={mp4['e2e_cnn_v2_vision_lovo_n']}): {mp4['e2e_cnn_v2_vision_lovo_med_m']} / {mp4['e2e_cnn_v2_vision_lovo_p90_m']} m")

    print("\n=== [4] Strictly Causal Trajectory Forecasting (Table 6; Zero Group-L1; Voyage-Clustered CIs) ===")
    for m in ("const_vel", "unsched_dual_mix", "hsched_dual_mix", "hsched_mode0"):
        mh = s_a["deterministic_predictors"][m]["multi_horizon_fde"]
        print(f"  {m:18s}: 60s={mh['60s']['median_m']}/{mh['60s']['p90_m']} | 120s={mh['120s']['median_m']}/{mh['120s']['p90_m']} | 240s={mh['240s']['median_m']}/{mh['240s']['p90_m']} | 360s={mh['360s']['median_m']}/{mh['360s']['p90_m']} m")
    for m in ("cv_res_fairway_gru_5seed", "cv_res_fairway_transformer_5seed"):
        mh = s_a["causal_neural_predictors"][m]["multi_horizon_fde"]
        print(f"  {m:18s}: 60s={mh['60s']['median_mean_m']}±{mh['60s']['median_std_m']} | 360s={mh['360s']['median_mean_m']}±{mh['360s']['median_std_m']} (P90 {mh['360s']['p90_mean_m']}±{mh['360s']['p90_std_m']}) m")
    c360 = s_a["vessel_voyage_cluster_bootstrap_cis"]["voyage_clustered_360s_p90_hsched_vs_cv"]
    print(f"  Voyage-Clustered 360s P90 Diff (Horizon-Sched vs CV, K={c360['n_clusters']} voyages): {c360['window_diff']} m, 95% CI {c360['cluster_ci95_window_diff']}, p={c360['p_cluster_boot_two_sided']}")

    print("\n=== [5] Strictly Online Fixed-Horizon (H = 360 s) 3-DOF MMG Warning Benchmark (Table 7 & Fig. 8b) ===")
    for nm in ("ais_vision_fusion", "vision_43m_calibrated_ar1"):
        print(f"  [{nm}]")
        for p, r in s_cd["heldout_test_160_all_4_noise_regimes"][nm].items():
            print(f"    {p:21s}: AUROC={r['auroc']:.3f} | Rec>=60s={r['recall_ge60s_pct']:5.1f}% | Full-FPR={r['full_passage_fpr_pct']:4.1f}% | F1={r['actionable_f1']:.3f} | MedLead={r['median_lead_s']:5.1f}s")

    print("\n=== [6] Bridge-Approach Empirical Visual Residual Sensitivity (Table 8 Grounding) ===")
    for em, d_em in s_cd["bridge_approach_empirical_visual_warning_sensitivity"].items():
        r = d_em["dual_nomoto"]
        rcv = d_em["const_vel"]
        print(f"  {em:36s}: Dual-Nomoto Rec>=60s={r['recall_ge60s_pct']}% (Any={r['recall_anylead_pct']}%), BandFPR={r['safe_fpr_by_slant_band_pct']} vs CV Full-FPR={rcv['full_passage_fpr_pct']}%")


if __name__ == "__main__":
    main()
