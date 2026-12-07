# BridgeGuard: Uncertainty-Aware Engineering Decision Support for Vessel–Bridge Collision Early Warning

Official open-source code, evaluation splits, and benchmark artifacts accompanying the manuscript:

> **BridgeGuard: Uncertainty-Aware Multimodal State Estimation, Dual-Branch Nomoto Forecasting, and Auditable Decision Support for Vessel–Bridge Collision Warning**
> Ziqi Li, Hai Fang, Ziyi Wang, and Dongsheng Li

---

## 1. Overview

**BridgeGuard** couples bridge-pier GIS geometry, curved-fairway navigation constraints, calibrated monocular–AIS perceptual uncertainty, and multi-cycle confirmation / degraded-visibility latching rules into an auditable engineering decision-support workflow for inland vessel–bridge collision early warning:

1. **Immutable `SiteBundle` Causal Contract**: Separates offline commissioning (convex Group-L1 AIS dropout recovery on training archives, decoupled structural/water-stage camera calibration, Frame-0 skyline `SO(3)` registration, and AIS-self-supervised 4-anchor heteroscedastic monocular ranging) from strictly causal `1 Hz` online inference (`<= t`).
2. **Joseph-Consistent SLUE Polar-IMM & Bearing-First Outage Gate**: Combines a 3-rule causal dirty-AIS velocity sanitizer, velocity-decoupled Suboptimal Linear Unbiased Estimator (SLUE) visual updates, lever-arm-aware bearing-first stale-AIS fusion (`-28.9%` 180 s turning-blackout P90), in-filter colored-noise inflation, and a 26-fold nested out-of-sample calibrated pose-bias variance floor (`89.8%` empirical 90% coverage, `-6.9%` CRPS).
3. **Horizon-Scheduled Dual-Branch Course-Lag Nomoto Predictor**: Evaluates strictly causal online histories (`<= t_0`), matching Constant Velocity at `60 s` (`6.33 vs. 6.34 m`, voyage-clustered `p = 0.558`) while reducing `360 s` P90 FDE from `174.66 m` to `147.19 m` (`-27.46 m`, voyage-clustered 95% CI `[-42.45, -8.62] m`, `p = 0.010` across `180` voyages).
4. **Auditable 5-State Alert Finite-State Machine (`1 Hz` Filter / `5 s` Warning Evaluation Cycles)**: Under strictly online fixed-horizon rollouts (`H_fixed = 360 s`, real-time estimated position activation `-1450 <= d_hat <= 0 m`, zero future crossing-time access, and continuous full-passage alarming across `N_conf = 3` consecutive `5 s` cycles = `15 s` sustained confirmation), BridgeGuard achieves **`0.933` actionable pre-PoNR F1 at `0.0%` full-passage Safe-FPR** (`116.5 s` median lead) under AIS+Vision fusion, and **`0.817` F1 at `5.0%` Safe-FPR** (`93.5 s` median lead, `7x` lower false-alarm rate than Constant Velocity `37.5%` and CV-Res GRU `33.8%`) under same-site calibrated vision, while bounding distance-stratified empirical raw-video residual sensitivity for VTS/watch-officer decision protocols.

---

## 2. Repository Structure

```text
BridgeGuard/
├── bridgeguard/                     # Core Python package (calibration, ranging, SLUE Polar-IMM, Nomoto, FSM risk)
├── configs/                         # Default runtime parameters & 7-site Wuhan Erqi Bridge GIS specifications
├── reproducibility_data/            # Exact cross-validation splits, episode manifests, and benchmark JSON results
│   ├── site_7fold_loso_splits.csv
│   ├── video_5fold_trajectory_splits.csv
│   ├── mmg_160_heldout_episodes_manifest.csv
│   ├── v9_aei_experiments.json      # Primary strictly-online fixed-horizon & causal-history benchmark results
│   └── v8_aei_experiments.json      # 8-video raw-MP4 LiteVesselDetV2 (1,905 frames) & bearing-first outage results
├── scripts/
│   ├── reproduce_summary_tables.py  # Instant (<1 s) verification of all manuscript tables & CIs from JSON artifacts
│   ├── run_v9_aei_experiments.py    # Full strictly-online re-evaluation suite (Tables 4, 6, 7, 8 & Fig. 8b)
│   ├── run_v9_patch_empirical_and_crossings.py
│   └── run_v8_aei_experiments.py    # Raw-MP4 sub-pixel detector & stale-AIS outage benchmark suite
├── pyproject.toml
└── LICENSE
```

---

## 3. Data Sources & Quick Reproduction

### 3.1 Instant Table & Statistical Verification (No Raw Video Download Required)

All machine-readable fold assignments, 3-DOF MMG episode manifests, and benchmark outputs are included in `reproducibility_data/`. Run:

```bash
python3 scripts/reproduce_summary_tables.py
```

### 3.2 Full End-to-End Re-Execution on Raw FVessel Recordings

Raw synchronized Yangtze River shore video and AIS recordings (`Video-01` through `Video-26`) originate from the public **FVessel** dataset released by Qu et al. (2023) and Guo et al. (2023) for academic research:
- **Upstream FVessel Repository**: https://github.com/yixiiii/Multi-Source-Fusion-for-Vessels

Third-party raw `.mp4` video streams remain under the upstream authors' academic distribution terms and are therefore cited directly rather than redistributed in binary form here. After downloading FVessel (`Video-01..Video-26`), set `BRIDGEGUARD_DATA_ROOT` and execute:

```bash
pip install numpy scipy opencv-python torch
export BRIDGEGUARD_DATA_ROOT=/path/to/FVessel/01_Video+AIS
python3 scripts/run_v8_aei_experiments.py
python3 scripts/run_v9_aei_experiments.py
python3 scripts/run_v9_patch_empirical_and_crossings.py
```

---

## 4. License

Released under the [MIT License](LICENSE).
