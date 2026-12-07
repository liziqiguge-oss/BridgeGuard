"""
Exact Ship-Hull <-> Bridge-Pier Clearance & Single-Passage Risk Event Engine.

Key engineering guarantees:
  1. Uses exact non-negative oriented-rectangle <-> circle clearance (`oriented_rect_circle_clearance`),
     reporting `intersects` boolean, `safety_margin_m = clearance - fender_margin`, and particle hit ratio
     explicitly labeled as model estimate (`p_hit_model_est`, `n_eff_particles`).
  2. Passage-level event lifecycle: M-frame confirmation + N-frame release prevents frame-by-frame
     duplicate alarms.
  3. Safety-critical quality preservation: when visual quality drops (`OBSERVATION_LIMITED`), already-active
     risk events are PRESERVED (never falsely cleared as "passed safely"!) with explicit quality metadata.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .contracts import CameraState, Forecast, RiskEvent, SiteBundle, TrackState
from .geo import BridgeGeom, PierGeom, oriented_rect_circle_clearance


@dataclass
class _EventState:
    event_id: str
    track_id: str
    pier_id: str
    t_start_ms: int
    tier: int
    confirm_streak: int
    clear_streak: int
    status: str            # MONITORING | ACTIVE | CLEARED | INTERRUPTED
    last_event: Optional[RiskEvent] = None


class BridgeRiskEngine:
    def __init__(self, cfg: Dict[str, Any]):
        rcfg = cfg.get("risk", {})
        pcfg = cfg.get("prediction", {})
        self.confirm_frames = int(rcfg.get("confirm_frames", 3))
        self.release_frames = int(rcfg.get("release_frames", 5))
        self.t1_p = float(rcfg.get("tier1_p_enter", 0.08))
        self.t2_p = float(rcfg.get("tier2_p_enter", 0.25))
        self.t3_p = float(rcfg.get("tier3_p_enter", 0.45))
        self.cpa_warn_m = float(rcfg.get("cpa_warn_m", 55.0))
        self.cpa_high_m = float(rcfg.get("cpa_high_m", 25.0))
        self.preserve_on_qloss = bool(rcfg.get("preserve_active_event_on_quality_loss", True))
        self.response_delay_s = float(pcfg.get("response_delay_s", 20.0))
        self.n_particles = int(pcfg.get("n_particles", 128))
        self._active: Dict[Tuple[str, str], _EventState] = {}
        self._event_seq = 0

    @staticmethod
    def _seed(track_id: str, t_ms: int) -> int:
        h = hashlib.blake2b(f"risk:{track_id}:{t_ms}".encode("utf-8"), digest_size=4).digest()
        return int.from_bytes(h, "little")

    def _next_event_id(self, track_id: str, pier_id: str, t_ms: int) -> str:
        self._event_seq += 1
        return f"EVT-{self._event_seq:04d}-{track_id}-{pier_id}-{t_ms}"

    def update(
        self,
        track_states: Sequence[TrackState],
        forecasts: Sequence[Forecast],
        site_bundle: Optional[SiteBundle],
        cam_state: Optional[CameraState] = None,
    ) -> List[RiskEvent]:
        if site_bundle is None or not site_bundle.bridge:
            return []
        bridge = BridgeGeom.from_config(site_bundle.bridge)
        if not bridge.piers:
            return []

        fc_by_id = {f.track_id: f for f in forecasts}
        tr_by_id = {t.track_id: t for t in track_states}
        cam_limited = (cam_state is not None) and (cam_state.quality_status != "OK")

        emitted: List[RiskEvent] = []
        seen_keys = set()

        for tr in track_states:
            fc = fc_by_id.get(tr.track_id)
            if fc is None or len(fc.mean_en) < 2:
                continue

            mean_en = np.asarray(fc.mean_en, dtype=np.float64)
            times = np.asarray(fc.times_s, dtype=np.float64)
            std_tot = np.asarray(fc.std_total_m, dtype=np.float64)
            half_l = 0.5 * float(tr.est_length_m or 75.0)
            half_b = max(4.5, 0.17 * half_l * 2.0 * 0.5)

            # Heading along forecast segments
            d_en = np.diff(mean_en, axis=0, prepend=mean_en[0:1])
            d_en[0] = [math.sin(tr.course_rad), math.cos(tr.course_rad)]
            seg_crs = np.arctan2(d_en[:, 0], d_en[:, 1])

            # Deterministic correlated particle cloud around mean trajectory
            rng = np.random.default_rng(self._seed(tr.track_id, tr.t_ms))
            a_n = rng.normal(size=(self.n_particles, 1, 2))
            b_n = rng.normal(size=(self.n_particles, 1, 2))
            frac = np.sqrt(np.maximum(times, 0.5) / max(float(times[-1]), 1.0))[None, :, None]
            part_en = mean_en[None, :, :] + std_tot[None, :, None] * (0.55 * a_n + 0.80 * frac * b_n)

            # Find worst-threat pier for this vessel
            best_pier: Optional[PierGeom] = None
            best_tuple = None  # (p_hit, -min_clr)
            best_stats: Dict[str, Any] = {}

            for pier in bridge.piers:
                clr_mean, inter_mean = oriented_rect_circle_clearance(
                    mean_en[:, 0], mean_en[:, 1], seg_crs, half_l, half_b, pier.east_m, pier.north_m, pier.radius_m
                )
                cpa_idx = int(np.argmin(clr_mean))
                min_clr = float(clr_mean[cpa_idx])
                intersects_nom = bool(inter_mean[cpa_idx])
                ttc_s = float(times[cpa_idx]) if cpa_idx > 0 else 0.0

                # Evaluate particles against pier protection zone (pier_radius + fender_margin)
                p_clr, p_inter = oriented_rect_circle_clearance(
                    part_en[:, :, 0], part_en[:, :, 1], seg_crs[None, :], half_l, half_b,
                    pier.east_m, pier.north_m, pier.radius_m + pier.fender_margin_m
                )
                min_p_clr = np.min(p_clr, axis=1)
                p_hit = float(np.mean(np.any(p_inter, axis=1)))
                clr_p10 = float(np.quantile(min_p_clr, 0.10))
                clr_p90 = float(np.quantile(min_p_clr, 0.90))

                score = (p_hit, -min_clr)
                if best_tuple is None or score > best_tuple:
                    best_tuple = score
                    best_pier = pier
                    best_stats = {
                        "min_clr": min_clr,
                        "intersects": intersects_nom,
                        "safety_margin": min_clr - pier.fender_margin_m,
                        "p_hit": p_hit,
                        "clr_p10": clr_p10,
                        "clr_p90": clr_p90,
                        "ttc_s": ttc_s,
                    }

            if best_pier is None:
                continue

            # Nomoto avoidance time tau_min = response_delay + maneuver turn time
            L_m = float(tr.est_length_m or 75.0)
            T_nom = float(np.clip(0.32 * L_m, 12.0, 55.0))
            tau_min = float(self.response_delay_s + 0.85 * T_nom)
            ttc_s = best_stats["ttc_s"]
            dt_avail = float(ttc_s - tau_min) if (ttc_s > 0 and best_stats["min_clr"] < 250.0) else None

            p_hit = best_stats["p_hit"]
            min_clr = best_stats["min_clr"]

            # Raw tier determination
            raw_tier = 0
            if (p_hit >= self.t3_p and dt_avail is not None and dt_avail <= 0.0) or best_stats["intersects"]:
                raw_tier = 3
            elif p_hit >= self.t2_p or (min_clr <= self.cpa_high_m and ttc_s > 0):
                raw_tier = 2
            elif p_hit >= self.t1_p or (min_clr <= self.cpa_warn_m and ttc_s > 0):
                raw_tier = 1

            q_status = "OBSERVATION_LIMITED" if (cam_limited or tr.quality_status != "OK") else "OK"
            q_reason = (cam_state.quality_reason if (cam_state and cam_limited) else tr.quality_reason)

            key = (tr.track_id, best_pier.id)
            seen_keys.add(key)
            es = self._active.get(key)

            # Passage-level hysteresis + safety-preserving quality gate!
            if raw_tier >= 1:
                if es is None:
                    es = _EventState(
                        event_id=self._next_event_id(tr.track_id, best_pier.id, tr.t_ms),
                        track_id=tr.track_id,
                        pier_id=best_pier.id,
                        t_start_ms=tr.t_ms,
                        tier=raw_tier,
                        confirm_streak=1,
                        clear_streak=0,
                        status="MONITORING",
                    )
                    self._active[key] = es
                else:
                    es.confirm_streak += 1
                    es.clear_streak = 0
                    es.tier = max(es.tier, raw_tier) if es.status == "ACTIVE" else raw_tier
                if es.confirm_streak >= self.confirm_frames or raw_tier == 3:
                    es.status = "ACTIVE"
            elif es is not None and es.status in ("ACTIVE", "MONITORING"):
                if q_status != "OK" and self.preserve_on_qloss:
                    # CRITICAL: NEVER clear an active risk event while vision is degraded!
                    es.clear_streak = 0
                else:
                    es.clear_streak += 1
                    if es.clear_streak >= self.release_frames:
                        es.status = "CLEARED"

            eff_tier = es.tier if (es is not None and es.status == "ACTIVE") else (0 if raw_tier == 0 else raw_tier)
            eff_status = es.status if es is not None else "CLEARED"
            dur_s = round((tr.t_ms - es.t_start_ms) / 1000.0, 1) if es is not None else 0.0
            ev_id = es.event_id if es is not None else f"SAFE-{tr.track_id}-{best_pier.id}"

            if q_status != "OK" and eff_status == "ACTIVE":
                rec = f"OBSERVATION_LOCKED ({q_reason}): retain active {best_pier.id} alert; request VTS/operator visual check"
            elif eff_tier == 3:
                rec = f"CRITICAL: {tr.track_id} approaching {best_pier.id} PoNR; request immediate VTS/watch-officer verification for emergency response"
            elif eff_tier == 2:
                rec = f"WARNING: {tr.track_id} deviating toward {best_pier.id} (clearance {min_clr:.0f} m); recommend VTS/VHF course check"
            elif eff_tier == 1:
                rec = f"WATCH: {tr.track_id} predicted clearance to {best_pier.id} is {min_clr:.0f} m; maintain active tracking"
            else:
                rec = f"CLEAR: normal passage (nearest pier {best_pier.id} clearance {min_clr:.0f} m)"

            ev = RiskEvent(
                event_id=ev_id,
                track_id=tr.track_id,
                pier_id=best_pier.id,
                t_issue_ms=tr.t_ms,
                duration_s=dur_s,
                tier=eff_tier,
                status=eff_status,
                min_clearance_m=round(min_clr, 1),
                clearance_p10_m=round(best_stats["clr_p10"], 1),
                clearance_p90_m=round(best_stats["clr_p90"], 1),
                intersects=best_stats["intersects"],
                safety_margin_m=round(best_stats["safety_margin"], 1),
                p_hit_model_est=round(p_hit, 3),
                n_eff_particles=self.n_particles,
                ttc_s=round(ttc_s, 1) if ttc_s > 0 else None,
                tau_min_s=round(tau_min, 1),
                dt_avail_s=round(dt_avail, 1) if dt_avail is not None else None,
                quality_status=q_status,
                quality_reason=q_reason,
                recommendation=rec,
            )
            if es is not None:
                es.last_event = ev
                if es.status == "CLEARED":
                    self._active.pop(key, None)
            emitted.append(ev)

        # Preserve or mark INTERRUPTED any previously ACTIVE event whose vessel vanished during quality loss!
        for key, es in list(self._active.items()):
            if key not in seen_keys and es.status == "ACTIVE" and es.last_event is not None:
                if cam_limited and self.preserve_on_qloss:
                    kept = RiskEvent(**{**es.last_event.__dict__, "quality_status": "OBSERVATION_LIMITED",
                                        "quality_reason": cam_state.quality_reason if cam_state else "degraded"})
                    emitted.append(kept)
                elif key[0] not in tr_by_id:
                    es.status = "INTERRUPTED"
                    inter_ev = RiskEvent(**{**es.last_event.__dict__, "status": "INTERRUPTED",
                                            "quality_status": "DEGRADED", "quality_reason": "track_lost_before_clear"})
                    emitted.append(inter_ev)
                    self._active.pop(key, None)

        return emitted
