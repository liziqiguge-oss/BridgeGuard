"""
Metric Bridge-Zone Coordinate Frame, Pinhole Water-Plane GeoCamera, and Exact Hull-Pier Geometry.

Coordinate conventions (identical across prepare, replay, evaluate, and visualization):
  - World East-North-Up `(E, N, Z)` in meters anchored at `(LAT0=30.6168, LON0=114.3314)` (Wuhan Erqi Bridge).
  - Heading / Course `psi`: clockwise from True North in radians (`0 = North`, `pi/2 = East`).
    Velocity vector: `vE = U * sin(psi)`, `vN = U * cos(psi)`.
  - Camera basis `(right, down, forward)` in world `(E, N, Up)`:
      `forward = [sin(yaw)*cos(pitch), cos(yaw)*cos(pitch), sin(pitch)]`
      `right0  = [cos(yaw), -sin(yaw), 0]`
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LAT0 = 30.6168
LON0 = 114.3314
M_PER_DEG_LAT = 110860.0
M_PER_DEG_LON = 111320.0 * math.cos(math.radians(LAT0))


def lonlat_to_en(lon: Any, lat: Any) -> Tuple[np.ndarray, np.ndarray]:
    lon_a = np.asarray(lon, dtype=np.float64)
    lat_a = np.asarray(lat, dtype=np.float64)
    return (lon_a - LON0) * M_PER_DEG_LON, (lat_a - LAT0) * M_PER_DEG_LAT


def en_to_lonlat(e: Any, n: Any) -> Tuple[np.ndarray, np.ndarray]:
    e_a = np.asarray(e, dtype=np.float64)
    n_a = np.asarray(n, dtype=np.float64)
    return e_a / M_PER_DEG_LON + LON0, n_a / M_PER_DEG_LAT + LAT0


@dataclass(frozen=True)
class GeoCamera:
    cam_e: float
    cam_n: float
    yaw_deg: float
    pitch_deg: float
    height_m: float
    fx: float
    fy: float
    cx: float
    cy: float
    roll_deg: float = 0.0
    width: int = 2560
    height: int = 1440

    @classmethod
    def from_camera_para(cls, path: str) -> "GeoCamera":
        txt = open(path, encoding="utf-8").read().strip().strip("[]")
        v = [float(x) for x in txt.split(",")]
        e, n = lonlat_to_en(v[0], v[1])
        return cls(
            cam_e=float(e),
            cam_n=float(n),
            yaw_deg=float(v[2]),
            pitch_deg=float(v[3]),
            height_m=float(v[4]),
            fx=float(v[7]),
            fy=float(v[8]),
            cx=float(v[9]),
            cy=float(v[10]),
        )

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeoCamera":
        return cls(
            cam_e=float(d["cam_e"]),
            cam_n=float(d["cam_n"]),
            yaw_deg=float(d["yaw_deg"]),
            pitch_deg=float(d["pitch_deg"]),
            height_m=float(d["height_m"]),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d["cx"]),
            cy=float(d["cy"]),
            roll_deg=float(d.get("roll_deg", 0.0)),
            width=int(d.get("width", 2560)),
            height=int(d.get("height", 1440)),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def with_params(self, **kw: Any) -> "GeoCamera":
        return replace(self, **kw)

    def basis(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns orthonormal (right, down, forward) in world (E, N, Up)."""
        y = math.radians(self.yaw_deg)
        p = math.radians(self.pitch_deg)
        r = math.radians(self.roll_deg)
        fwd = np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), math.sin(p)], dtype=np.float64)
        right0 = np.array([math.cos(y), -math.sin(y), 0.0], dtype=np.float64)
        up0 = np.cross(right0, fwd)
        n_up = float(np.linalg.norm(up0))
        if n_up > 1e-12:
            up0 = up0 / n_up
        right = math.cos(r) * right0 + math.sin(r) * up0
        up = -math.sin(r) * right0 + math.cos(r) * up0
        return right, -up, fwd

    def rotation_matrix(self) -> np.ndarray:
        """World-from-camera SO(3) rotation W = [right, down, forward]."""
        r, d, f = self.basis()
        return np.column_stack([r, d, f])

    def pixel_to_ray_world(self, u: Any, v: Any) -> np.ndarray:
        u_a = np.atleast_1d(np.asarray(u, dtype=np.float64))
        v_a = np.atleast_1d(np.asarray(v, dtype=np.float64))
        right, down, fwd = self.basis()
        d = (
            fwd[None, :]
            + ((u_a - self.cx) / self.fx)[:, None] * right[None, :]
            + ((v_a - self.cy) / self.fy)[:, None] * down[None, :]
        )
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        return d / np.maximum(norms, 1e-12)

    def pixel_to_en(self, u: Any, v: Any, elev_m: float = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Intersect pixel ray(s) with horizontal plane at `elev_m` above water."""
        d = self.pixel_to_ray_world(u, v)
        dz = d[:, 2]
        valid = dz < -1e-5
        t = np.where(valid, (elev_m - self.height_m) / np.where(valid, dz, -1.0), np.nan)
        valid = valid & np.isfinite(t) & (t > 10.0) & (t < 8000.0)
        e = np.where(valid, self.cam_e + t * d[:, 0], np.nan)
        n = np.where(valid, self.cam_n + t * d[:, 1], np.nan)
        return e, n, valid

    def en_to_pixel(self, e: Any, n: Any, elev_m: Any = 0.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        e_a = np.atleast_1d(np.asarray(e, dtype=np.float64))
        n_a = np.atleast_1d(np.asarray(n, dtype=np.float64))
        z_a = np.broadcast_to(np.atleast_1d(np.asarray(elev_m, dtype=np.float64)), e_a.shape)
        right, down, fwd = self.basis()
        p = np.stack([e_a - self.cam_e, n_a - self.cam_n, z_a - self.height_m], axis=-1)
        zc = p @ fwd
        xc = p @ right
        yc = p @ down
        valid = zc > 1.0
        zs = np.where(valid, zc, 1.0)
        return self.cx + self.fx * xc / zs, self.cy + self.fy * yc / zs, valid

    def pixel_to_bearing_dep(self, u: float, v: float) -> Tuple[float, float]:
        """Return (bearing_rad clockwise from North, depression_rad positive downward)."""
        d = self.pixel_to_ray_world(u, v)[0]
        bearing = math.atan2(float(d[0]), float(d[1]))
        horiz = math.hypot(float(d[0]), float(d[1]))
        dep = math.atan2(-float(d[2]), max(horiz, 1e-9))
        return bearing, dep

    def range_std_m(self, range_m: Any, sigma_v_px: float = 2.5) -> np.ndarray:
        """First-order water-plane range std: sigma_R ~ R^2 * sigma_v / (fy * h)."""
        r = np.asarray(range_m, dtype=np.float64)
        return (r * r * sigma_v_px) / (self.fy * max(self.height_m, 0.8))

    def water_height_from_pier_pixel(self, pier_e: float, pier_n: float, v_waterline_px: float, u_px: Optional[float] = None) -> Optional[float]:
        """
        Decoupled 1-DOF water-level estimation:
        Given FROZEN camera pose (R, f) and known pier horizontal location (pier_e, pier_n),
        solve exact camera height above live river surface `h_water = -z_water_rel` from pier waterline pixel!
        """
        if u_px is None:
            u_arr, _, ok = self.en_to_pixel(pier_e, pier_n, 0.0)
            if not bool(ok[0]):
                return None
            u_px = float(u_arr[0])
        d = self.pixel_to_ray_world(u_px, v_waterline_px)[0]
        dh = math.hypot(float(d[0]), float(d[1]))
        if dh < 1e-5 or d[2] >= -1e-5:
            return None
        r_horiz = math.hypot(pier_e - self.cam_e, pier_n - self.cam_n)
        t = r_horiz / dh
        h_water = -t * float(d[2])
        if 0.8 <= h_water <= 85.0:
            return float(h_water)
        return None


def rotation_matrix_to_ypr(W: np.ndarray) -> Tuple[float, float, float]:
    """Exact inverse of GeoCamera.basis(): W = [right, down, forward] -> (yaw, pitch, roll) deg."""
    right = W[:, 0]
    fwd = W[:, 2]
    pitch = math.asin(float(np.clip(fwd[2], -1.0, 1.0)))
    yaw = math.atan2(float(fwd[0]), float(fwd[1])) % (2.0 * math.pi)
    right0 = np.array([math.cos(yaw), -math.sin(yaw), 0.0], dtype=np.float64)
    up0 = np.cross(right0, fwd)
    n_up = float(np.linalg.norm(up0))
    if n_up > 1e-12:
        up0 = up0 / n_up
    roll = math.atan2(float(np.dot(right, up0)), float(np.dot(right, right0)))
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def apply_relative_rotation(cam_ref: GeoCamera, R_ref_from_q: np.ndarray,
                            zoom_q_over_ref: float = 1.0,
                            template_cam: Optional[GeoCamera] = None) -> GeoCamera:
    W_q = cam_ref.rotation_matrix() @ R_ref_from_q
    yaw, pitch, roll = rotation_matrix_to_ypr(W_q)
    base = template_cam if template_cam is not None else cam_ref
    return base.with_params(
        yaw_deg=yaw,
        pitch_deg=pitch,
        roll_deg=roll,
        fx=base.fx * float(zoom_q_over_ref),
        fy=base.fy * float(zoom_q_over_ref),
    )


# --------------------------------------------------------------------------- Exact Oriented-Hull <-> Pier Distance
def oriented_rect_circle_clearance(
    cx: np.ndarray,
    cz: np.ndarray,
    course_rad: np.ndarray,
    half_len_m: float,
    half_beam_m: float,
    pier_e: float,
    pier_n: float,
    pier_radius_m: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact shortest non-negative Euclidean distance from an oriented ship hull rectangle
    (center `(cx, cz)`, length `2*half_len_m` along `course_rad` clockwise from North,
    width `2*half_beam_m`) to a circular pier of radius `pier_radius_m`.

    Returns:
      - `clearance_m`: >= 0.0 (0.0 whenever hull intersects pier)
      - `intersects` : bool array (True if signed distance <= 0.0)
    Strictly invariant to rigid SE(2) translations and rotations!
    """
    cx_a = np.asarray(cx, dtype=np.float64)
    cz_a = np.asarray(cz, dtype=np.float64)
    psi = np.asarray(course_rad, dtype=np.float64)

    # Ship forward unit vector in (E, N): f = [sin(psi), cos(psi)], starboard right: r = [cos(psi), -sin(psi)]
    fe, fn = np.sin(psi), np.cos(psi)
    re, rn = np.cos(psi), -np.sin(psi)

    de = float(pier_e) - cx_a
    dn = float(pier_n) - cz_a
    # Pier center in ship body frame (along-hull u, beam-wise v)
    u = de * fe + dn * fn
    v = de * re + dn * rn

    # Shortest distance from point (u, v) to axis-aligned box [-hl, hl] x [-hb, hb]
    du = np.maximum(np.abs(u) - float(half_len_m), 0.0)
    dv = np.maximum(np.abs(v) - float(half_beam_m), 0.0)
    dist_outside = np.hypot(du, dv)
    inside_depth = np.minimum(np.maximum(np.abs(u) - float(half_len_m), np.abs(v) - float(half_beam_m)), 0.0)
    signed_to_hull = np.where((du > 0.0) | (dv > 0.0), dist_outside, inside_depth)
    signed_clearance = signed_to_hull - float(pier_radius_m)
    intersects = signed_clearance <= 0.0
    clearance_m = np.maximum(signed_clearance, 0.0)
    return clearance_m, intersects


@dataclass
class PierGeom:
    id: str
    name: str
    east_m: float
    north_m: float
    radius_m: float
    fender_margin_m: float
    is_pylon: bool = False


@dataclass
class BridgeGeom:
    bridge_id: str
    name: str
    deck_height_m: float
    pylon_height_m: float
    deck_width_m: float
    piers: List[PierGeom]
    fairways: List[Dict[str, Any]]

    @classmethod
    def from_config(cls, cfg: Dict[str, Any]) -> "BridgeGeom":
        piers: List[PierGeom] = []
        for p in cfg.get("piers", []):
            if "east_m" in p and "north_m" in p:
                pe, pn = float(p["east_m"]), float(p["north_m"])
            else:
                e_a, n_a = lonlat_to_en(float(p["lon"]), float(p["lat"]))
                pe, pn = float(e_a), float(n_a)
            rad = 0.5 * (float(p.get("radius_x_m", 18.0)) + float(p.get("radius_z_m", 22.0)))
            piers.append(
                PierGeom(
                    id=str(p["id"]),
                    name=str(p.get("name", p["id"])),
                    east_m=pe,
                    north_m=pn,
                    radius_m=rad,
                    fender_margin_m=float(p.get("fender_margin_m", 10.0)),
                    is_pylon=bool(p.get("is_pylon", False)),
                )
            )
        fws: List[Dict[str, Any]] = []
        for f in cfg.get("fairways", []):
            if "east_m" in f and "north_m" in f:
                fe, fn = float(f["east_m"]), float(f["north_m"])
            else:
                e_a, n_a = lonlat_to_en(float(f["lon"]), float(f["lat"]))
                fe, fn = float(e_a), float(n_a)
            fws.append({
                "id": str(f.get("id", f.get("name", "FW"))),
                "name": str(f.get("name", "Main Navigable Span")),
                "east_m": fe,
                "north_m": fn,
                "half_width_m": float(f.get("half_width_m", 250.0)),
            })
        return cls(
            bridge_id=str(cfg.get("bridge_id", "bridge")),
            name=str(cfg.get("name", "Yangtze River Bridge")),
            deck_height_m=float(cfg.get("deck_height_m", 36.0)),
            pylon_height_m=float(cfg.get("pylon_height_m", 190.0)),
            deck_width_m=float(cfg.get("deck_width_m", 32.0)),
            piers=piers,
            fairways=fws,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "bridge_id": self.bridge_id,
            "name": self.name,
            "deck_height_m": self.deck_height_m,
            "pylon_height_m": self.pylon_height_m,
            "deck_width_m": self.deck_width_m,
            "piers": [asdict(p) for p in self.piers],
            "fairways": self.fairways,
        }

    def axis_frame(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (origin_en, tangent_unit, river_normal_unit) from pier line."""
        if len(self.piers) < 2:
            return np.zeros(2), np.array([1.0, 0.0]), np.array([0.0, 1.0])
        pts = np.array([[p.east_m, p.north_m] for p in self.piers], dtype=np.float64)
        pylons = [p for p in self.piers if p.is_pylon]
        origin = np.mean([[p.east_m, p.north_m] for p in pylons], axis=0) if pylons else np.mean(pts, axis=0)
        vec = pts[-1] - pts[0]
        t = vec / max(float(np.linalg.norm(vec)), 1e-9)
        n = np.array([-t[1], t[0]], dtype=np.float64)
        # Orient river normal roughly downstream (+NE, 42 deg CW from North)
        river_ref = np.array([math.sin(math.radians(42.0)), math.cos(math.radians(42.0))])
        if float(np.dot(n, river_ref)) < 0.0:
            n = -n
        return origin, t, n

    def en_to_bridge_sd(self, e: float, n: float) -> Tuple[float, float]:
        origin, t, rn = self.axis_frame()
        d = np.array([e - origin[0], n - origin[1]], dtype=np.float64)
        return float(np.dot(d, t)), float(np.dot(d, rn))
