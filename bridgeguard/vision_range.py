"""
Offline AIS + Group-L1 Supervised Physics-Residual Heteroscedastic Visual Range Estimator (`vision_range.py`).

v3 Physics-Tilt-Augmented 4-Anchor Architecture (`FEATURE_DIM = 34`, strictly causal `<= t` ONLY!):
  1. 4 Explicit Physics-Linearized Log-Range Anchors (all in log-meter space):
       - Anchor 1 (`log_r_geo`)     : Calibrated water-plane ray intersection `h / tan(dep)`
       - Anchor 2 (`log_r_scale_w`) : Focal-invariant hull-length angular width proxy
       - Anchor 3 (`log_r_scale_h`) : Focal-invariant superstructure vertical height proxy (works head-on!)
       - Anchor 4 (`log_r_flow`)    : Direction-aware Yangtze optical-flow proxy `v_dir * |sin(rel)| / |db/dt|`
                                      using training-fold upbound vs downbound river speeds (`v_up` vs `v_down`)!
  2. Best-of-Both Locked-Skyline + Universal Cross-Cue Features:
       - Keeps `v_norm`, `v_bot_frac`, `med15_v_norm` for sub-pixel precision on Frame-0 skyline-locked sites
         (`S4_S6`, `S7`, `S8`, `S9`), AND adds `med15_dep`, `med15_log_r_geo`, `geo_minus_scale`,
         `geo_minus_flow`, `flow_minus_scale` so the convex gate instantly spots grazing tilt drift!
  3. Physical Residual-Tilt Training Augmentation (`d_pitch ~ N(0, 0.32 deg)` on 55% of samples):
       - Recomputes perturbed `dep_rad`, `med15_dep`, `log_r_geo`, `med15_log_r_geo`, `geo_minus_scale`,
         `geo_minus_flow`, and Anchor 1 consistently in physical space!
       - Eliminates the train/test domain shift where training cameras look artificially tilt-free,
         automatically teaching the gate to rely on `log_r_flow + log_r_scale` whenever `r_geo` drifts!
  4. Pure-NumPy deterministic inference (<0.12 ms / vessel -> bit-exact M1 prefix consistency!).
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, Optional, Tuple

import numpy as np
import torch

from .geo import GeoCamera


FEATURE_DIM = 34
# Indices of the 4 physics-linearized log-range anchors inside the 34-D feature vector:
#   idx 1: log_r_geo | idx 15: log_r_scale_w | idx 16: log_r_scale_h | idx 24: log_r_flow
ANCHOR_IDXS = (1, 15, 16, 24)


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class CausalTrackFeatureBuffer:
    """
    Strictly causal per-track observation history (`<= t` ONLY!) for extracting multi-scale
    angular medians, horizon-referenced depression medians, and causal bearing/scale rates.
    """

    def __init__(self, max_len: int = 32):
        self.max_len = max_len
        # Each entry: (t_s, b_rad, dep_rad, log_r_geo, v_norm, log_ang_w, log_ang_h)
        self._bufs: Dict[str, Deque[Tuple[float, float, float, float, float, float, float]]] = {}
        self._t_first: Dict[str, float] = {}

    def reset(self) -> None:
        self._bufs.clear()
        self._t_first.clear()

    def latest_bearing_rate(self, track_id: str) -> Optional[float]:
        """Return causal bearing rate `db/dt` (rad/s) over a stable 3-14 s causal window."""
        dq = self._bufs.get(track_id)
        if not dq or len(dq) < 2:
            return None
        cur = dq[-1]
        ref = None
        for r in dq:
            dt_c = cur[0] - r[0]
            if 3.0 <= dt_c <= 14.0:
                ref = r
                break
        if ref is None:
            ref = dq[0]
        dt = cur[0] - ref[0]
        if dt < 1.0:
            return None
        return float(np.clip(_wrap_angle(cur[1] - ref[1]) / dt, -0.15, 0.15))

    def push_and_extract(
        self,
        track_id: str,
        t_s: float,
        bbox_xywh: Tuple[float, float, float, float],
        cam: GeoCamera,
        river_axis_deg: float = 42.0,
        river_up_speed_mps: float = 2.5,
        river_down_speed_mps: float = 4.2,
        mutate: bool = True,
    ) -> np.ndarray:
        """Compute strictly causal 34-D feature vector at `t_s`."""
        x, y, w, h = bbox_xywh
        w = max(float(w), 2.0)
        h = max(float(h), 2.0)
        u_wl = float(x) + 0.5 * w
        v_wl = float(y) + h

        b_rad, dep_rad = cam.pixel_to_bearing_dep(u_wl, v_wl)
        e_a, n_a, ok_a = cam.pixel_to_en(u_wl, v_wl, 0.0)
        ok_geo = bool(ok_a[0])
        if ok_geo:
            r_raw = float(math.hypot(float(e_a[0]) - cam.cam_e, float(n_a[0]) - cam.cam_n))
            ok_geo = (30.0 <= r_raw <= 3200.0)
        else:
            r_raw = 0.0

        if ok_geo:
            r_geo = r_raw
            sig_geo = float(np.clip(cam.range_std_m(r_geo, sigma_v_px=3.0), 10.0, 900.0))
        else:
            r_geo = float(np.clip(cam.height_m / max(math.tan(max(dep_rad, 0.002)), 0.002), 80.0, 2600.0))
            sig_geo = 900.0

        log_r_geo = math.log(max(r_geo, 30.0))
        u_norm = (u_wl - cam.cx) / max(cam.fx, 1.0)
        v_norm = (v_wl - cam.cy) / max(cam.fy, 1.0)
        v_bot_frac = v_wl / max(float(cam.height), 1.0)
        cos_u = 1.0 / math.sqrt(1.0 + u_norm * u_norm)
        log_dep_pos = math.log(max(dep_rad, 1e-3))

        ang_w = w / max(cam.fx, 1.0)
        ang_h = h / max(cam.fy, 1.0)
        log_ang_w = math.log(max(ang_w, 1e-5))
        log_ang_h = math.log(max(ang_h, 1e-5))
        log_area = log_ang_w + log_ang_h
        log_aspect = math.log(max(w / h, 0.15))

        hist = list(self._bufs.get(track_id, ()))
        if hist and t_s <= hist[-1][0] + 1e-4:
            hist_for_calc = [row for row in hist if row[0] < t_s - 1e-4]
        else:
            hist_for_calc = hist
        cur_item = (float(t_s), float(b_rad), float(dep_rad), float(log_r_geo), float(v_norm), float(log_ang_w), float(log_ang_h))
        seq = (hist_for_calc + [cur_item])[-self.max_len:]

        t0_track = self._t_first.get(track_id, float(t_s))
        if mutate:
            if track_id not in self._t_first:
                self._t_first[track_id] = float(t_s)
            dq = self._bufs.setdefault(track_id, deque(maxlen=self.max_len))
            if not dq or t_s > dq[-1][0] + 1e-4:
                dq.append(cur_item)

        track_age_log = math.log1p(max(0.0, float(t_s) - t0_track))

        # Multi-window causal medians (`<= 5` fast, `<= 15` slow)
        w_fast = seq[-5:]
        w_slow = seq[-15:]
        med5_log_w = float(np.median([r[5] for r in w_fast]))
        med15_log_w = float(np.median([r[5] for r in w_slow]))
        med5_log_h = float(np.median([r[6] for r in w_fast]))
        med15_log_h = float(np.median([r[6] for r in w_slow]))
        med15_dep = float(np.median([r[2] for r in w_slow]))
        med15_log_r_geo = float(np.median([r[3] for r in w_slow]))
        med15_v_norm = float(np.median([r[4] for r in w_slow]))

        # River orientation context
        riv_ax = math.radians(river_axis_deg)
        rel_river = _wrap_angle(b_rad - riv_ax)
        abs_sin_rel = abs(math.sin(rel_river))
        abs_cos_rel = abs(math.cos(rel_river))

        # Physics Anchor 2: focal-invariant angular-width range proxy (nominal 75m hull length)
        span_fac = abs_sin_rel + 0.22 * abs_cos_rel
        r_scale_w = float(np.clip((75.0 * span_fac) / max(math.exp(med5_log_w), 1e-4), 45.0, 2600.0))
        log_r_scale_w = math.log(r_scale_w)

        # Physics Anchor 3: focal-invariant superstructure height proxy (nominal 10.5m air-draft height)
        r_scale_h = float(np.clip(10.5 / max(math.exp(med5_log_h), 1e-4), 45.0, 2600.0))
        log_r_scale_h = math.log(r_scale_h)

        # Strictly causal angular velocities at fast (2-7s) and slow (6-18s) horizons
        def slope_window(dt_lo: float, dt_hi: float) -> Tuple[float, float, float, float]:
            if len(seq) < 2:
                return 0.0, 0.0, 0.0, 0.0
            ref_r = None
            for r in seq[:-1]:
                dtc = t_s - r[0]
                if dt_lo <= dtc <= dt_hi:
                    ref_r = r
                    break
            if ref_r is None and (t_s - seq[0][0]) >= 0.8:
                ref_r = seq[0]
            if ref_r is None:
                return 0.0, 0.0, 0.0, 0.0
            dt = max(t_s - ref_r[0], 0.8)
            db = float(np.clip(_wrap_angle(b_rad - ref_r[1]) / dt, -0.15, 0.15))
            ddep = float(np.clip((dep_rad - ref_r[2]) / dt, -0.05, 0.05))
            dlw = float(np.clip((log_ang_w - ref_r[5]) / dt, -0.35, 0.35))
            return db, ddep, dlw, 1.0

        db_fast, ddep_fast, dlw_fast, has_m = slope_window(2.0, 7.0)
        db_slow, _, _, _ = slope_window(6.0, 18.0)
        db_use = db_slow if abs(db_slow) > 1e-5 else db_fast
        log_abs_db = math.log(abs(db_use) + 3e-4)

        # Direction-aware Yangtze speed prior from visual tangential motion sign!
        dot_tr = math.sin(riv_ax) * math.cos(b_rad) - math.cos(riv_ax) * math.sin(b_rad)
        if has_m > 0.5 and abs(db_use) > 3.5e-4 and abs(dot_tr) > 0.18:
            is_down_vis = 1.0 if (db_use * dot_tr) > 0.0 else -1.0
            v_dir = float(river_down_speed_mps) if is_down_vis > 0.0 else float(river_up_speed_mps)
            r_flow = float(np.clip((v_dir * max(abs(dot_tr), 0.25)) / abs(db_use), 45.0, 2600.0))
            has_flow = 1.0
        else:
            is_down_vis = 0.0
            r_flow = 0.5 * (r_scale_w + r_scale_h)
            has_flow = 0.0
        log_r_flow = math.log(r_flow)

        # Physical cross-cue discrepancy signals (let the gate detect tilt-corrupted r_geo immediately!)
        geo_minus_scale = float(np.clip(log_r_geo - log_r_scale_w, -3.0, 3.0))
        flow_minus_scale = float(np.clip(log_r_flow - log_r_scale_w, -3.0, 3.0))
        geo_minus_flow = float(np.clip(log_r_geo - log_r_flow, -3.0, 3.0)) * has_flow

        return np.array([
            float(dep_rad),               # 0  horizon-referenced depression angle
            float(log_r_geo),             # 1  <- Anchor 1: log_r_geo
            math.log(max(sig_geo, 10.0)), # 2  analytical geometric uncertainty
            1.0 if ok_geo else 0.0,       # 3  valid water-plane ray flag
            math.log(max(cam.height_m, 0.5)),  # 4  camera height above water
            float(log_dep_pos),           # 5  log depression angle
            float(med15_dep),             # 6  causal 15s median depression
            float(med15_log_r_geo),       # 7  causal 15s median geometric log-range
            float(u_norm),                # 8  horizontal angle tan
            float(cos_u),                 # 9  off-axis cosine
            float(log_ang_w),             # 10 instantaneous log angular width
            float(log_ang_h),             # 11 instantaneous log angular height
            float(log_area),              # 12 log angular area
            float(log_aspect),            # 13 log bbox aspect ratio
            float(med5_log_w),            # 14 fast causal median log_w
            float(log_r_scale_w),         # 15 <- Anchor 2: log_r_scale_w
            float(log_r_scale_h),         # 16 <- Anchor 3: log_r_scale_h
            float(med15_log_w),           # 17 slow causal median log_w
            float(med15_log_h),           # 18 slow causal median log_h
            float(db_fast * 100.0),       # 19 fast causal bearing rate
            float(db_slow * 100.0),       # 20 slow causal bearing rate
            float(log_abs_db),            # 21 log |db/dt|
            float(ddep_fast * 100.0),     # 22 causal depression rate
            float(dlw_fast * 10.0),       # 23 causal angular expansion rate
            float(log_r_flow),            # 24 <- Anchor 4: direction-aware log_r_flow
            float(track_age_log),         # 25 track maturity
            float(abs_sin_rel),           # 26 |sin(bearing - river_axis)|
            float(is_down_vis),           # 27 visual downbound (+1) vs upbound (-1) indicator
            float(geo_minus_scale),       # 28 cross-cue ratio: geo vs width-scale
            float(flow_minus_scale * has_flow),  # 29 cross-cue ratio: flow vs width-scale
            float(geo_minus_flow),        # 30 cross-cue ratio: geo vs flow (instant tilt-drift alarm!)
            float(v_norm),                # 31 locked-skyline vertical pixel coordinate
            float(v_bot_frac),            # 32 locked-skyline vertical image fraction
            float(med15_v_norm),          # 33 causal 15s median vertical pixel coordinate
        ], dtype=np.float64)


class HeteroscedasticRangeEnsemble:
    """
    5-seed 4-Anchor Physics-Residual Heteroscedastic MLP Ensemble predicting `(r_net_m, sig_net_m)`.
    Pure-NumPy deterministic inference (<0.12 ms/ship).
    """

    def __init__(
        self,
        x_mean: np.ndarray,
        x_std: np.ndarray,
        w1: np.ndarray, b1: np.ndarray,
        w2: np.ndarray, b2: np.ndarray,
        w3: np.ndarray, b3: np.ndarray,
        meta: Optional[Dict[str, Any]] = None,
    ):
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.maximum(np.asarray(x_std, dtype=np.float32), 1e-4)
        self.w1 = np.asarray(w1, dtype=np.float32)
        self.b1 = np.asarray(b1, dtype=np.float32)
        self.w2 = np.asarray(w2, dtype=np.float32)
        self.b2 = np.asarray(b2, dtype=np.float32)
        self.w3 = np.asarray(w3, dtype=np.float32)  # (E, H, 6): [res_mu, log_var, gate_1..4]
        self.b3 = np.asarray(b3, dtype=np.float32)
        self.meta = meta or {}

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        z = x - np.max(x, axis=-1, keepdims=True)
        e = np.exp(np.clip(z, -20.0, 20.0))
        return e / np.maximum(np.sum(e, axis=-1, keepdims=True), 1e-9)

    def predict(self, feat: np.ndarray, exact_lognormal: bool = False) -> Tuple[float, float]:
        f32 = np.asarray(feat, dtype=np.float32)
        anchors = np.array([f32[i] for i in ANCHOR_IDXS], dtype=np.float32)
        xn = np.clip((f32 - self.x_mean) / self.x_std, -6.0, 6.0)

        h1 = self._silu(np.einsum("d,edh->eh", xn, self.w1) + self.b1)
        h2 = self._silu(np.einsum("eh,ehk->ek", h1, self.w2) + self.b2) + h1
        out = np.einsum("ek,eko->eo", h2, self.w3) + self.b3  # (E, 6)

        res_mu = np.clip(out[:, 0], -1.5, 1.5)
        log_vars = np.clip(out[:, 1], -5.5, 0.5)
        gates = self._softmax(out[:, 2:6])  # (E, 4)
        base_mu = gates @ anchors           # (E,)
        mus = np.clip(base_mu + res_mu, math.log(40.0), math.log(2800.0))

        aleatoric_var = float(np.mean(np.exp(log_vars)))
        epistemic_var = float(np.var(mus))
        mu_ens = float(np.mean(mus))
        tot_var_log = max(aleatoric_var + epistemic_var, 0.0025)

        r_net = float(np.clip(math.exp(mu_ens), 40.0, 2600.0))
        ln_mean_factor = math.exp(0.5 * tot_var_log) if exact_lognormal else 1.0
        sig_raw = r_net * ln_mean_factor * math.sqrt(max(math.exp(tot_var_log) - 1.0, 0.008))
        sig_net = float(np.clip(sig_raw, 16.0, 480.0 if exact_lognormal else 420.0))
        return r_net, sig_net

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(path),
            x_mean=self.x_mean, x_std=self.x_std,
            w1=self.w1, b1=self.b1, w2=self.w2, b2=self.b2, w3=self.w3, b3=self.b3,
        )

    @classmethod
    def load(cls, path: Path) -> "HeteroscedasticRangeEnsemble":
        d = np.load(str(path))
        return cls(
            x_mean=d["x_mean"], x_std=d["x_std"],
            w1=d["w1"], b1=d["b1"], w2=d["w2"], b2=d["b2"], w3=d["w3"], b3=d["b3"],
        )


def train_heteroscedastic_range_ensemble(
    X: np.ndarray,
    y_range_m: np.ndarray,
    sample_weights: Optional[np.ndarray] = None,
    n_ensemble: int = 5,
    hidden_dim: int = 80,
    epochs: int = 85,
    batch_size: int = 512,
    lr: float = 3.5e-3,
    weight_decay: float = 4.5e-3,
    seed: int = 2026,
) -> Optional[HeteroscedasticRangeEnsemble]:
    """
    Offline batched PyTorch training of the 5-seed 4-Anchor Physics-Residual Heteroscedastic Ensemble.
    Applies physically consistent camera residual-tilt augmentation (`d_pitch ~ N(0, 0.32 deg)`) on 55%
    of samples so the 4-anchor gate learns true physical fallback onto `log_r_flow + log_r_scale`
    whenever an unseen video has cross-day tilt/water-level drift!
    """
    if len(X) < 30:
        return None
    X_arr = np.asarray(X, dtype=np.float32)
    y_log = np.log(np.clip(np.asarray(y_range_m, dtype=np.float32), 40.0, 2600.0))
    w_arr = np.ones(len(X_arr), dtype=np.float32) if sample_weights is None else np.asarray(sample_weights, dtype=np.float32)
    w_arr = w_arr / max(float(np.mean(w_arr)), 1e-6)

    x_mean = X_arr.mean(axis=0)
    x_std = np.maximum(X_arr.std(axis=0), 1e-3)

    E, D, H = int(n_ensemble), int(X_arr.shape[1]), int(hidden_dim)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    torch.manual_seed(int(seed))

    def init_lin(in_f: int, out_f: int) -> Tuple[torch.nn.Parameter, torch.nn.Parameter]:
        scale = math.sqrt(2.0 / in_f)
        W = torch.randn((E, in_f, out_f), generator=gen) * scale
        b = torch.zeros((E, 1, out_f))
        return torch.nn.Parameter(W), torch.nn.Parameter(b)

    W1, b1 = init_lin(D, H)
    W2, b2 = init_lin(H, H)
    W3, b3 = init_lin(H, 6)
    with torch.no_grad():
        W3.mul_(0.25)
        b3[:, 0, 0] = 0.0
        b3[:, 0, 1] = -2.2
        b3[:, 0, 2:6] = 0.0

    params = [W1, b1, W2, b2, W3, b3]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.04)

    X_raw_t = torch.from_numpy(X_arr)
    xm_t = torch.from_numpy(x_mean).view(1, 1, D)
    xs_t = torch.from_numpy(x_std).view(1, 1, D)
    yt = torch.from_numpy(y_log)
    wt = torch.from_numpy(w_arr)
    N = len(X_arr)
    log_30 = math.log(30.0)
    log_2600 = math.log(2600.0)

    for ep in range(epochs):
        perm = torch.randperm(N, generator=gen)
        use_nll = ep >= 16
        do_aug = ep < epochs - 3
        for i0 in range(0, N, batch_size):
            idx = perm[i0:i0 + batch_size]
            x_raw = X_raw_t[idx].unsqueeze(0).expand(E, -1, -1).clone()  # (E, B, D)
            yb = yt[idx].unsqueeze(0).expand(E, -1)
            wb = wt[idx].unsqueeze(0).expand(E, -1)

            if do_aug:
                # Physically consistent camera residual-tilt augmentation (65% of rows: d_pitch ~ N(0, 0.48 deg))
                # + mild hull-size variation jitter on scale anchors (±8%)!
                # Teaches the 4-anchor gate to smoothly switch onto direction-aware `log_r_flow` whenever
                # grazing `log_r_geo` drifts across days (e.g., Video-03 vs Video-04) or ship size differs!
                B = x_raw.shape[1]
                mask = (torch.rand((E, B), generator=gen) < 0.65).float()
                dp = mask * (0.0084 * torch.randn((E, B), generator=gen))
                h_cam = torch.exp(x_raw[:, :, 4])
                dep_new = x_raw[:, :, 0] + dp
                med_dep_new = x_raw[:, :, 6] + dp
                r_geo_new = torch.clamp(h_cam / torch.clamp(torch.tan(torch.clamp(dep_new, min=0.0018)), min=0.0018), 30.0, 2600.0)
                med_r_new = torch.clamp(h_cam / torch.clamp(torch.tan(torch.clamp(med_dep_new, min=0.0018)), min=0.0018), 30.0, 2600.0)
                lrg_new = torch.clamp(torch.log(r_geo_new), log_30, log_2600)
                mlrg_new = torch.clamp(torch.log(med_r_new), log_30, log_2600)

                x_raw[:, :, 0] = dep_new
                x_raw[:, :, 1] = lrg_new
                x_raw[:, :, 5] = torch.log(torch.clamp(dep_new, min=1e-3))
                x_raw[:, :, 6] = med_dep_new
                x_raw[:, :, 7] = mlrg_new

                # Mild vessel-length/height scale jitter (±8%) so hull-size outliers lean on optical flow
                dsw = 0.08 * torch.randn((E, B), generator=gen)
                dsh = 0.08 * torch.randn((E, B), generator=gen)
                x_raw[:, :, 10] = x_raw[:, :, 10] + dsw
                x_raw[:, :, 14] = x_raw[:, :, 14] + dsw
                x_raw[:, :, 15] = x_raw[:, :, 15] - dsw
                x_raw[:, :, 17] = x_raw[:, :, 17] + dsw
                x_raw[:, :, 11] = x_raw[:, :, 11] + dsh
                x_raw[:, :, 16] = x_raw[:, :, 16] - dsh
                x_raw[:, :, 18] = x_raw[:, :, 18] + dsh

                x_raw[:, :, 28] = torch.clamp(lrg_new - x_raw[:, :, 15], -3.0, 3.0)
                has_flow_m = (x_raw[:, :, 27] != 0.0).float()
                x_raw[:, :, 29] = torch.clamp(x_raw[:, :, 24] - x_raw[:, :, 15], -3.0, 3.0) * has_flow_m
                x_raw[:, :, 30] = torch.clamp(lrg_new - x_raw[:, :, 24], -3.0, 3.0) * has_flow_m
                # Also shift locked vertical pixel coordinates consistently with `dp`
                x_raw[:, :, 31] = x_raw[:, :, 31] + dp
                x_raw[:, :, 32] = x_raw[:, :, 32] + dp * 1.4
                x_raw[:, :, 33] = x_raw[:, :, 33] + dp

            ab = x_raw[:, :, list(ANCHOR_IDXS)]  # (E, B, 4)
            xb = torch.clamp((x_raw - xm_t) / xs_t, -6.0, 6.0)
            if do_aug:
                xb = xb + 0.015 * torch.randn(xb.shape, generator=gen)

            h1 = torch.nn.functional.silu(torch.bmm(xb, W1) + b1)
            h2 = torch.nn.functional.silu(torch.bmm(h1, W2) + b2) + h1
            out = torch.bmm(h2, W3) + b3  # (E, B, 6)

            res_mu = torch.clamp(out[:, :, 0], -1.5, 1.5)
            log_v = torch.clamp(out[:, :, 1], -5.2, 0.5)
            gates = torch.softmax(out[:, :, 2:6], dim=-1)
            mu = torch.sum(gates * ab, dim=-1) + res_mu

            err = yb - mu
            if use_nll:
                loss_nll = 0.5 * (err * err * torch.exp(-log_v) + log_v)
                loss_hub = torch.nn.functional.smooth_l1_loss(mu, yb, beta=0.12, reduction="none")
                loss_res = 0.03 * (res_mu * res_mu)
                loss = torch.mean(wb * (0.60 * loss_nll + 0.70 * loss_hub + loss_res))
            else:
                loss = torch.mean(wb * (torch.nn.functional.smooth_l1_loss(mu, yb, beta=0.12, reduction="none") + 0.03 * res_mu * res_mu))

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 4.0)
            opt.step()
        sched.step()

    return HeteroscedasticRangeEnsemble(
        x_mean=x_mean,
        x_std=x_std,
        w1=W1.detach().cpu().numpy(),
        b1=b1.detach().squeeze(1).cpu().numpy(),
        w2=W2.detach().cpu().numpy(),
        b2=b2.detach().squeeze(1).cpu().numpy(),
        w3=W3.detach().cpu().numpy(),
        b3=b3.detach().squeeze(1).cpu().numpy(),
        meta={"n_train": int(N), "n_ensemble": E, "hidden_dim": H, "seed": seed, "feature_dim": D},
    )
