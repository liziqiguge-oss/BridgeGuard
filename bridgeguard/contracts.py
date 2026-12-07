"""
Strict Versioned Data Contracts for BridgeGuard.

Design principles:
  - Timestamps strictly integer milliseconds (`t_ms`), separating data time from compute latency (`proc_ms`).
  - Local bridge metric coordinates `(east_m, north_m)` with heading clockwise from North in radians.
  - Explicit observation vs extrapolation markers, AIS age, matching confidence, and quality degradation states.
  - Strictly JSON-safe serialization (NO NaN / Inf values allowed in JSON outputs).
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple


def sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None and convert numpy scalars/arrays cleanly."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if hasattr(obj, "item") and callable(obj.item):
        return sanitize_json(obj.item())
    if hasattr(obj, "tolist") and callable(obj.tolist):
        return sanitize_json(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(x) for x in obj]
    return str(obj)


def to_json_line(obj: Any) -> str:
    data = asdict(obj) if hasattr(obj, "__dataclass_fields__") else obj
    return json.dumps(sanitize_json(data), ensure_ascii=False, allow_nan=False)


@dataclass
class FramePacket:
    camera_id: str
    stream_epoch: int
    frame_id: int
    t_ms: int
    image: Optional[Any] = None   # BGR ndarray when decoded from video, None in box-replay mode
    pts_ms: Optional[int] = None
    utc_ms: Optional[int] = None


@dataclass
class Detection:
    det_id: int
    bbox_xywh: Tuple[float, float, float, float]  # [x, y, w, h] in native image pixels
    confidence: float = 1.0
    mmsi_hint: Optional[str] = None               # ONLY set in diagnostic GT-fusion replay or post-matching
    bow_px: Optional[Tuple[float, float]] = None  # Future hook for bow/stern waterline keypoints
    stern_px: Optional[Tuple[float, float]] = None


@dataclass
class AisObservation:
    mmsi: str
    t_obs_ms: int        # Exact AIS packet observation timestamp (epoch ms or video-relative ms)
    t_recv_ms: int       # Arrival / stream snapshot timestamp
    east_m: float
    north_m: float
    sog_mps: float
    cog_rad: float       # Clockwise from North (0 = North, pi/2 = East)
    heading_rad: Optional[float] = None
    ship_type: Optional[int] = None


@dataclass
class CameraState:
    t_ms: int
    cam_e: float
    cam_n: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    height_m: float                # Effective vertical height above active water surface
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int
    registration_valid: bool = True
    n_inliers: int = 0
    median_px: Optional[float] = None
    last_valid_reg_ms: Optional[int] = None
    calibration_source: str = "raw_camera_para"  # raw_camera_para | decoupled_struct_water | online_ais_recal
    water_level_source: str = "nominal"          # nominal | pier_waterline | gauge_record | high_conf_ais
    quality_status: str = "OK"                   # OK | OBSERVATION_LIMITED | INVALID_GEOMETRY
    quality_reason: Optional[str] = None


@dataclass
class TrackState:
    track_id: str
    t_ms: int
    last_observed_ms: Optional[int]
    east_m: float
    north_m: float
    ve_mps: float
    vn_mps: float
    speed_mps: float
    course_rad: float                            # Clockwise from North
    cov_en: List[float]                          # [var_e, cov_en, cov_en, var_n] in m^2
    pos_std_m: float                             # Isotropic 1-sigma horizontal std (m)
    obs_state: str                               # OBSERVED | EXTRAPOLATED | TERMINATED
    source_mode: str                             # ais_only | vision_only | ais_vision_fusion
    ais_age_s: Optional[float] = None            # Seconds since last fresh AIS packet (None if no AIS)
    match_conf: Optional[float] = None           # [0, 1] Vision<->AIS matching confidence
    est_length_m: Optional[float] = None         # Progressive multi-frame vessel length estimate
    est_length_n: int = 0                        # Number of reliable frames contributing to length
    length_source: str = "prior"                 # prior | progressive_multi_frame
    drift_angle_deg: Optional[float] = None      # |heading - course| anomaly cue when available
    bbox_xywh: Optional[List[float]] = None
    r_geo_m: Optional[float] = None              # Pure geometric ray distance (diagnostic)
    r_fused_m: Optional[float] = None            # Fused camera-to-ship range (diagnostic)
    imm_p_steady: Optional[float] = None
    imm_p_maneuver: Optional[float] = None
    tan_speed_mps: Optional[float] = None        # Causal horizontal optical-flow speed along river (read-only for forecast!)
    tan_is_downbound: Optional[bool] = None      # Causal visual direction along Yangtze axis (True=downbound)
    quality_status: str = "OK"                   # OK | OBSERVATION_LIMITED | OCCLUDED_EXTRAP
    quality_reason: Optional[str] = None


@dataclass
class Forecast:
    track_id: str
    t_issue_ms: int
    predictor_version: str
    horizons_s: List[float]
    times_s: List[float]
    mean_en: List[List[float]]                   # [[e, n], ...]
    std_init_m: List[float]                      # Initial state localization uncertainty component
    std_motion_m: List[float]                    # Motion propagation uncertainty component
    std_total_m: List[float]                     # Combined 1-sigma radius
    fairway_regime: str = "NORMAL_FAIRWAY"       # NORMAL_FAIRWAY | OFF_FAIRWAY_ANOMALY | DRIFT_EXCURSION
    modes_en: Optional[List[List[List[float]]]] = None
    mode_weights: Optional[List[float]] = None


@dataclass
class RiskEvent:
    event_id: str
    track_id: str
    pier_id: str
    t_issue_ms: int
    duration_s: float
    tier: int                                    # 0=SAFE, 1=WATCH, 2=WARNING, 3=EMERGENCY
    status: str                                  # ACTIVE | MONITORING | CLEARED | INTERRUPTED
    min_clearance_m: float                       # Shortest non-negative hull-to-pier distance (0 if intersects)
    clearance_p10_m: float
    clearance_p90_m: float
    intersects: bool
    safety_margin_m: float                       # min_clearance_m - fender_margin_m (can be negative)
    p_hit_model_est: float                       # Particle hit fraction (explicitly labeled model estimate)
    n_eff_particles: int
    ttc_s: Optional[float]
    tau_min_s: float
    dt_avail_s: Optional[float]
    rule_version: str = "bridgeguard_v1"
    quality_status: str = "OK"
    quality_reason: Optional[str] = None
    recommendation: str = ""


@dataclass
class QualityEvent:
    scope: str                                   # stream | camera | vessel
    entity_id: str
    status: str                                  # OK | OBSERVATION_LIMITED | DEGRADED | INTERRUPTED
    reason: str
    t_enter_ms: int
    t_recover_ms: Optional[int] = None


@dataclass
class SiteBundle:
    site_id: str
    version: str
    datum_lat0: float
    datum_lon0: float
    river_axis_deg: float
    ref_vid: Optional[str]
    ref_camera: Dict[str, Any]                   # Serialized GeoCamera
    per_video_cameras: Dict[str, Dict[str, Any]] # Per-video calibrated cameras (strictly from prepare fold!)
    water_level_by_vid: Dict[str, Dict[str, Any]]
    bridge: Dict[str, Any]                       # Surveyed bridge piers + fairways in EN
    fairway_centerline_en: List[List[float]]     # Soft-constraint river centerline polyline [[e, n], ...]
    train_videos: List[str]
    train_manifest_sha256: str
    calibration_method: str
    group_l1_stats: Dict[str, Any] = field(default_factory=dict)
    skyline_memory_path: Optional[str] = None
    river_speed_prior_mps: float = 3.2
    river_up_speed_mps: float = 2.6
    river_down_speed_mps: float = 3.8
    vision_range_model_path: Optional[str] = None
    vision_range_meta: Dict[str, Any] = field(default_factory=dict)
    created_utc: str = ""
