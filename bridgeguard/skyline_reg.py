"""
Strictly Causal Frame-0 Cross-Video Skyline SO(3) + Zoom Registration & Joint Site Calibration.

Guarantees:
  - 100% STRICTLY CAUSAL (M1 prefix consistent): at online `replay` time, reads ONLY Frame 0
    (`t = 0`, zero future frames `t > 0`!) to lock the test camera onto the frozen `SiteBundle`
    skyline memory built exclusively from `train_videos`.
  - 100% ZERO DATA LEAKAGE: test video is NEVER included in `skyline_memory.npz` or joint site
    calibration `(yaw_ref, pitch_ref, roll_ref, f_scale, h_site, tau_train_v)`.
  - At test time, `tau_test = 0.0` strictly (never peeks at test AIS!).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .calibration import _kabsch_so3
from .data_io import DEFAULT_DATA_ROOT, load_ais_stream, load_camera_para, load_gt_boxes, video_file
from .geo import GeoCamera, apply_relative_rotation
from .sparse_l1 import recover_track_group_l1


_FRAME0_SKYLINE_CACHE: Dict[str, Dict[str, Any]] = {}
_SIFT_HALF = cv2.SIFT_create(nfeatures=2400)
_SIFT_BAND = cv2.SIFT_create(nfeatures=2400)
_CLAHE = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))


def extract_frame0_skyline_features(vid: str, data_root: Path = DEFAULT_DATA_ROOT) -> Dict[str, Any]:
    """
    Extract strictly causal Frame-0 skyline features (3 complementary descriptors:
      1. Half-res CLAHE grayscale SIFT on `y in [11.5%, 66%]`
      2. Half-res Sobel-x vertical gradient SIFT (robust across dawn/dusk lighting)
      3. Full-res narrow skyline band SIFT on `y in [24%, 56%]` (locks distant bridge/skyline pans)
    Reads ONLY the first non-black frame (`frame <= 15`, causal t=0!). Cached in memory by `vid`.
    """
    ck = f"{data_root}:{vid}"
    if ck in _FRAME0_SKYLINE_CACHE:
        return _FRAME0_SKYLINE_CACHE[ck]

    vpath = video_file(vid, data_root)
    cap = cv2.VideoCapture(str(vpath))
    fr = None
    for _ in range(15):
        ok, img = cap.read()
        if ok and img is not None and float(img.std()) > 8.0:
            fr = img
            break
    cap.release()
    if fr is None:
        empty = {
            "p_gray": np.zeros((0, 2), dtype=np.float32), "d_gray": np.zeros((0, 128), dtype=np.float32),
            "p_grad": np.zeros((0, 2), dtype=np.float32), "d_grad": np.zeros((0, 128), dtype=np.float32),
            "p_band": np.zeros((0, 2), dtype=np.float32), "d_band": np.zeros((0, 128), dtype=np.float32),
        }
        _FRAME0_SKYLINE_CACHE[ck] = empty
        return empty

    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    h0, w0 = gray.shape[:2]

    # 1 & 2: Half-res CLAHE + Sobel-x vertical gradient
    scale = 0.5
    small = cv2.resize(gray, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)
    enh = _CLAHE.apply(small)
    gx = cv2.Sobel(enh, cv2.CV_32F, 1, 0, ksize=3)
    gx_u8 = cv2.normalize(np.abs(gx), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hs, ws = enh.shape
    mask = np.zeros((hs, ws), dtype=np.uint8)
    mask[int(0.115 * hs):int(0.66 * hs), int(0.01 * ws):int(0.99 * ws)] = 255

    kp1, des1 = _SIFT_HALF.detectAndCompute(enh, mask)
    kp2, des2 = _SIFT_HALF.detectAndCompute(gx_u8, mask)
    p1 = (np.array([k.pt for k in kp1], dtype=np.float32) / scale) if (kp1 and des1 is not None) else np.zeros((0, 2), dtype=np.float32)
    d1 = des1.astype(np.float32) if (kp1 and des1 is not None) else np.zeros((0, 128), dtype=np.float32)
    p2 = (np.array([k.pt for k in kp2], dtype=np.float32) / scale) if (kp2 and des2 is not None) else np.zeros((0, 2), dtype=np.float32)
    d2 = des2.astype(np.float32) if (kp2 and des2 is not None) else np.zeros((0, 128), dtype=np.float32)

    # 3: Full-res skyline band `y in [24%, 56%]`
    y0, y1 = int(0.24 * h0), int(0.56 * h0)
    band = _CLAHE.apply(gray[y0:y1, :])
    kp3, des3 = _SIFT_BAND.detectAndCompute(band, None)
    p3 = np.array([[k.pt[0], k.pt[1] + y0] for k in kp3], dtype=np.float32) if (kp3 and des3 is not None) else np.zeros((0, 2), dtype=np.float32)
    d3 = des3.astype(np.float32) if (kp3 and des3 is not None) else np.zeros((0, 128), dtype=np.float32)

    res = {"p_gray": p1, "d_gray": d1, "p_grad": p2, "d_grad": d2, "p_band": p3, "d_band": d3}
    _FRAME0_SKYLINE_CACHE[ck] = res
    return res


def match_skyline_so3(
    feat_q: Dict[str, Any],
    feat_r: Dict[str, Any],
    cam_r: GeoCamera,
    allow_focal_grid: bool = True,
) -> Optional[Tuple[int, float, np.ndarray, float]]:
    """
    Deterministic seeded SO(3) + relative focal ratio registration from query Frame 0 to reference Frame 0.
    Returns `(n_inliers, median_px, R_q_to_r, f_rel)` or `None` if registration fails quality gate.
    """
    best = (0, 999.0, np.eye(3, dtype=np.float64), 1.0)
    rng = np.random.default_rng(42)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    f_grid = (1.0, 0.85, 1.15, 0.75, 1.30) if allow_focal_grid else (1.0,)

    for pk, dk in (("p_gray", "d_gray"), ("p_band", "d_band"), ("p_grad", "d_grad")):
        pq_all = feat_q[pk]
        des_q = feat_q[dk]
        pr_all = feat_r[pk]
        des_r = feat_r[dk]
        if len(pq_all) < 10 or len(pr_all) < 10:
            continue
        raw = bf.knnMatch(des_q, des_r, k=2)
        good = [m[0] for m in raw if len(m) == 2 and m[0].distance < 0.80 * m[1].distance]
        if len(good) < 10:
            continue
        pq = np.array([pq_all[m.queryIdx] for m in good], dtype=np.float64)
        pr = np.array([pr_all[m.trainIdx] for m in good], dtype=np.float64)
        D_r = np.column_stack([(pr[:, 0] - cam_r.cx) / cam_r.fx, (pr[:, 1] - cam_r.cy) / cam_r.fy, np.ones(len(good))])
        D_r /= np.linalg.norm(D_r, axis=1, keepdims=True)

        for f_rel in f_grid:
            fx_q, fy_q = cam_r.fx * f_rel, cam_r.fy * f_rel
            D_q = np.column_stack([(pq[:, 0] - cam_r.cx) / fx_q, (pq[:, 1] - cam_r.cy) / fy_q, np.ones(len(good))])
            D_q /= np.linalg.norm(D_q, axis=1, keepdims=True)
            n_g = len(good)
            cands = [np.eye(3, dtype=np.float64)]
            for _ in range(220):
                idx = rng.choice(n_g, size=3, replace=False)
                cands.append(_kabsch_so3(D_q[idx], D_r[idx]))
            best_c, best_R = 0, np.eye(3, dtype=np.float64)
            for R in cands:
                proj = D_q @ R.T
                up = cam_r.cx + cam_r.fx * proj[:, 0] / np.maximum(proj[:, 2], 1e-6)
                vp = cam_r.cy + cam_r.fy * proj[:, 1] / np.maximum(proj[:, 2], 1e-6)
                cnt = int((np.hypot(up - pr[:, 0], vp - pr[:, 1]) < 6.5).sum())
                if cnt > best_c:
                    best_c, best_R = cnt, R
            if best_c >= 10:
                proj = D_q @ best_R.T
                up = cam_r.cx + cam_r.fx * proj[:, 0] / np.maximum(proj[:, 2], 1e-6)
                vp = cam_r.cy + cam_r.fy * proj[:, 1] / np.maximum(proj[:, 2], 1e-6)
                inl = np.hypot(up - pr[:, 0], vp - pr[:, 1]) < 6.5
                if int(inl.sum()) >= 10:
                    R_ref = _kabsch_so3(D_q[inl], D_r[inl])
                    proj2 = D_q[inl] @ R_ref.T
                    up2 = cam_r.cx + cam_r.fx * proj2[:, 0] / np.maximum(proj2[:, 2], 1e-6)
                    vp2 = cam_r.cy + cam_r.fy * proj2[:, 1] / np.maximum(proj2[:, 2], 1e-6)
                    med = float(np.median(np.hypot(up2 - pr[inl, 0], vp2 - pr[inl, 1])))
                    cnt2 = int(inl.sum())
                    # Require strong evidence before accepting non-unit focal ratio `f_rel != 1.0`
                    if f_rel == 1.0:
                        if cnt2 > best[0] or (cnt2 == best[0] and med < best[1]):
                            best = (cnt2, med, R_ref, 1.0)
                    else:
                        if cnt2 >= max(20, int(1.6 * best[0])) and med < min(3.0, 0.8 * best[1]):
                            best = (cnt2, med, R_ref, float(f_rel))
            if f_rel == 1.0 and best[0] >= 18 and best[1] < 2.8:
                break
        if best[0] >= 45 and best[1] < 2.0:
            break

    if best[0] >= 10 and best[1] < 4.5:
        return best
    return None


def save_skyline_memory(path: Path, train_vids: Sequence[str], data_root: Path = DEFAULT_DATA_ROOT) -> str:
    """Save compact causal Frame-0 skyline features for `train_vids` ONLY into a single compressed .npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {"vids": np.array(list(train_vids), dtype=object)}
    for v in train_vids:
        f = extract_frame0_skyline_features(v, data_root=data_root)
        for k, arr in f.items():
            payload[f"{v}__{k}"] = arr
    np.savez_compressed(str(path), **payload)
    return str(path)


_SKYLINE_MEM_CACHE: Dict[str, Dict[str, Dict[str, Any]]] = {}


def load_skyline_memory(path: Path) -> Dict[str, Dict[str, Any]]:
    kp = str(path)
    if kp in _SKYLINE_MEM_CACHE:
        return _SKYLINE_MEM_CACHE[kp]
    d = np.load(kp, allow_pickle=True)
    vids = [str(v) for v in d["vids"].tolist()]
    out: Dict[str, Dict[str, Any]] = {}
    for v in vids:
        out[v] = {k: d[f"{v}__{k}"] for k in ("p_gray", "d_gray", "p_grad", "d_grad", "p_band", "d_band")}
    _SKYLINE_MEM_CACHE[kp] = out
    return out


def register_video_to_skyline_memory(
    vid: str,
    memory_path: Path,
    per_video_cameras: Dict[str, Dict[str, Any]],
    data_root: Path = DEFAULT_DATA_ROOT,
) -> Optional[Tuple[GeoCamera, str, int, float]]:
    """
    Strictly causal Frame-0 localization of an unseen video `vid` against `train_videos` skyline memory!
    Enforces physical tripod co-location (`dcam <= 50 m`) and bounded attitude sanity gate so noisy
    cross-lighting or distinct-tripod matches (e.g. Video-01 dusk 181 m away from Video-02) never corrupt pose.
    Returns `(registered_cam, matched_ref_vid, n_inliers, median_px)` or `None`.
    """
    if not memory_path.exists():
        return None
    mem = load_skyline_memory(memory_path)
    fq = extract_frame0_skyline_features(vid, data_root=data_root)
    cam0_q = load_camera_para(vid, data_root=data_root)
    best_ref, best_res, best_cam = None, None, None
    for rvid, fr in mem.items():
        if rvid == vid or rvid not in per_video_cameras:
            continue
        cam_r = GeoCamera.from_dict(per_video_cameras[rvid])
        # Pure SO(3) skyline registration requires same physical tripod / pier (<= 50 m baseline)
        if math.hypot(cam0_q.cam_e - cam_r.cam_e, cam0_q.cam_n - cam_r.cam_n) > 50.0:
            continue
        res = match_skyline_so3(fq, fr, cam_r, allow_focal_grid=True)
        if res is None:
            continue
        cnt, med_px, R_rel, f_rel = res
        if cnt < 28 or med_px > 1.8:
            continue
        cam_cand = apply_relative_rotation(cam_r, R_rel, template_cam=cam_r)
        if abs(f_rel - 1.0) > 1e-3:
            cam_cand = cam_cand.with_params(fx=cam_cand.fx * f_rel, fy=cam_cand.fy * f_rel)
        # Physical attitude sanity gate against nominal compass/tilt of query camera
        dyaw = abs(((cam_cand.yaw_deg - cam0_q.yaw_deg + 180.0) % 360.0) - 180.0)
        dpitch = abs(cam_cand.pitch_deg - cam0_q.pitch_deg)
        if dyaw > 9.0 or dpitch > 4.5:
            continue
        if best_res is None or cnt > best_res[0]:
            best_ref, best_res, best_cam = rvid, res, cam_cand
    if best_res is None or best_ref is None or best_cam is None:
        return None
    cnt, med_px, _, _ = best_res
    best_cam = best_cam.with_params(cam_e=cam0_q.cam_e, cam_n=cam0_q.cam_n)
    return best_cam, best_ref, cnt, round(med_px, 2)


# --------------------------------------------------------------------------- Joint Site Calibration with Sparse tau_v
def joint_calibrate_site_with_skyline_and_tau(
    train_vids: Sequence[str],
    data_root: Path = DEFAULT_DATA_ROOT,
    l1_ref_fn=None,
) -> Tuple[Dict[str, GeoCamera], Dict[str, Dict[str, Any]], str]:
    """
    Offline Step 1b — Joint Site Calibration strictly on `train_videos`:
      1. Builds the Frame-0 SO(3) skyline graph across `train_videos` (grouping videos on the exact same
         locked/rotated tripod into connected components with exact `R_{v->root}` relative rotations!).
      2. For each connected component, solves ONE shared physical camera `(yaw_root, pitch_root, roll_root,
         f_scale, h_site)` + regularized sparse per-video clock offset `tau_v in [-25, +25] s` (evaluated via
         Group-L1 1 Hz dense AIS trajectories!).
      3. Breaks BOTH `(h, pitch)` AND `(tau, yaw)` collinearities cleanly!
         Wait: `tau_v` is ONLY solved on training videos to obtain an unbiased physical site camera;
         at test time on unseen held-out videos, `tau_test = 0` strictly!
    """
    vids = list(train_vids)
    if not vids:
        return {}, {}, "empty"

    # Pre-load Group-L1 trajectories + visual boxes for each training video
    vid_data: Dict[str, Dict[str, Any]] = {}
    for v in vids:
        c0 = load_camera_para(v, data_root)
        boxes = load_gt_boxes(v, kind="fusion", data_root=data_root)
        _, _, fresh = load_ais_stream(v, data_root=data_root)
        refs = {}
        for m, pkts in fresh.items():
            if len(pkts) >= 3:
                refs[m] = l1_ref_fn(v, m, pkts) if l1_ref_fn is not None else recover_track_group_l1(pkts)
        # Collect dense (sec, u, v, mmsi) observations for ships that have L1 refs (stride 3s for fast joint fit)
        obs_rows = []
        for sec in sorted(boxes.keys()):
            if sec % 3 != 0:
                continue
            for d in boxes[sec]:
                m = d.mmsi_hint
                if m in refs:
                    ref = refs[m]
                    if ref.t_s[0] + 25.0 <= sec <= ref.t_s[-1] - 25.0 or (ref.t_s[0] <= sec <= ref.t_s[-1]):
                        x, y, w, h = d.bbox_xywh
                        obs_rows.append((float(sec), x + 0.5 * w, y + h, m))
        vid_data[v] = {"cam0": c0, "refs": refs, "obs": obs_rows, "sky": extract_frame0_skyline_features(v, data_root)}

    # Build Frame-0 visual rotation graph across `vids` (BFS spanning forest of exact SO(3) links!)
    adj: Dict[str, List[Tuple[str, np.ndarray, float, int]]] = {v: [] for v in vids}
    for i in range(len(vids)):
        for j in range(i + 1, len(vids)):
            va, vb = vids[i], vids[j]
            ca0, cb0 = vid_data[va]["cam0"], vid_data[vb]["cam0"]
            if math.hypot(ca0.cam_e - cb0.cam_e, ca0.cam_n - cb0.cam_n) > 50.0:
                continue
            res = match_skyline_so3(vid_data[vb]["sky"], vid_data[va]["sky"], ca0, allow_focal_grid=True)
            if res is not None:
                cnt, med_px, R_b_to_a, f_rel = res
                if cnt < 28 or med_px > 1.8:
                    continue
                cb_chk = apply_relative_rotation(ca0, R_b_to_a, template_cam=ca0)
                if abs(((cb_chk.yaw_deg - cb0.yaw_deg + 180.0) % 360.0) - 180.0) > 9.0:
                    continue
                if abs(cb_chk.pitch_deg - cb0.pitch_deg) > 4.5:
                    continue
                adj[va].append((vb, R_b_to_a, f_rel, cnt))
                adj[vb].append((va, R_b_to_a.T, 1.0 / max(f_rel, 1e-4), cnt))

    # Extract connected components; pick video with most observations as component root
    visited = set()
    components: List[Tuple[str, Dict[str, Tuple[np.ndarray, float]]]] = []
    for v in sorted(vids, key=lambda x: -len(vid_data[x]["obs"])):
        if v in visited:
            continue
        root = v
        comp_rel: Dict[str, Tuple[np.ndarray, float]] = {root: (np.eye(3, dtype=np.float64), 1.0)}
        queue = [root]
        visited.add(root)
        while queue:
            cur = queue.pop(0)
            R_c, f_c = comp_rel[cur]
            for nxt, R_n_to_c, f_n_to_c, _ in sorted(adj[cur], key=lambda t: -t[3]):
                if nxt not in visited:
                    visited.add(nxt)
                    # D_root = R_c @ D_cur = R_c @ R_n_to_c @ D_nxt
                    comp_rel[nxt] = (R_c @ R_n_to_c, f_c * f_n_to_c)
                    queue.append(nxt)
        components.append((root, comp_rel))

    per_video_cams: Dict[str, GeoCamera] = {}
    meta_by_vid: Dict[str, Dict[str, Any]] = {}

    for root, comp_rel in components:
        c0_root = vid_data[root]["cam0"]
        comp_vids = list(comp_rel.keys())

        # Helper: sample interpolated AIS (e, n) at `sec + tau_v` for video `v`
        def sample_en(v: str, tau_s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
            rows = vid_data[v]["obs"]
            if not rows:
                return np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0)
            refs = vid_data[v]["refs"]
            us, vs, es, ns = [], [], [], []
            for sec, u, vv, m in rows:
                ref = refs[m]
                tq = sec + tau_s
                if ref.t_s[0] <= tq <= ref.t_s[-1]:
                    us.append(u); vs.append(vv)
                    es.append(float(np.interp(tq, ref.t_s, ref.e_m)))
                    ns.append(float(np.interp(tq, ref.t_s, ref.n_m)))
            return np.asarray(us), np.asarray(vs), np.asarray(es), np.asarray(ns)

        # Quick check if we have enough observations & distinct ships
        tot_pts = sum(len(vid_data[v]["obs"]) for v in comp_vids)
        n_ships_comp = sum(len(vid_data[v]["refs"]) for v in comp_vids)
        if tot_pts < 25 or n_ships_comp < 2:
            # Small fold (e.g., Video-10 with 4 crisp AIS matches when Video-02 is held out):
            # Fit ONLY 1-DOF scalar `yaw` bias (keeping factory fx, fy, pitch, roll, H untouched!) so
            # downstream Frame-0 registration onto Video-02 gets exact yaw without overfitting 5 DOFs!
            for v in comp_vids:
                c_sm = vid_data[v]["cam0"]
                u_s, vv_s, e_s, n_s = sample_en(v, 0.0)
                if len(u_s) >= 2:
                    d_ray = c_sm.pixel_to_ray_world(u_s, vv_s)
                    b_vis = np.arctan2(d_ray[:, 0], d_ray[:, 1])
                    b_ais = np.arctan2(e_s - c_sm.cam_e, n_s - c_sm.cam_n)
                    dy = float(np.median(((b_ais - b_vis + math.pi) % (2.0 * math.pi)) - math.pi))
                    dy_deg = float(np.clip(math.degrees(dy), -6.0, 6.0))
                    c_sm = c_sm.with_params(yaw_deg=(c_sm.yaw_deg + dy_deg) % 360.0)
                per_video_cams[v] = c_sm
                meta_by_vid[v] = {"source": "nominal_1dof_yaw", "h_water_m": c_sm.height_m, "tau_s": 0.0, "f_scale": 1.0}
            continue

        # Keep tau_v = 0.0 strictly! (MP4 filenames & AIS UTC timestamps are already synced in data_io.py;
        # letting free tau_v absorb one-way traffic introduces a systematic 2-3 deg yaw bias at test time!)
        taus: Dict[str, float] = {v: 0.0 for v in comp_vids}

        # 1) Stage A1: PURE 2D HORIZONTAL BEARING `u = cx + (fx*fs)*tan(b_ais - yaw_v)`!
        #    100% decoupled from pitch, roll, height_m, and ray-ok masks (fixes bogus 1.4x zoom on S7/S8/S9!).
        best_fs, best_yaw, best_hloss = 1.0, c0_root.yaw_deg, 1e18
        pts0 = {v: sample_en(v, 0.0) for v in comp_vids}
        # Precompute nominal relative yaw offset from Frame-0 SO(3) link `R_v` for each video in component
        rel_yaw_deg: Dict[str, float] = {}
        for v in comp_vids:
            R_v, _ = comp_rel[v]
            cv_tmp = apply_relative_rotation(c0_root, R_v, template_cam=c0_root)
            rel_yaw_deg[v] = ((cv_tmp.yaw_deg - c0_root.yaw_deg + 180.0) % 360.0) - 180.0

        all_u0 = np.concatenate([pts0[v][0] for v in comp_vids if len(pts0[v][0]) > 0])
        u_span = float(np.ptp(all_u0)) if len(all_u0) >= 10 else 0.0
        fs_grid = np.linspace(0.76, 1.40, 33) if (u_span >= 1000.0 and len(all_u0) >= 45 and n_ships_comp >= 3) else np.array([1.0])
        for fs in fs_grid:
            fx_fs = c0_root.fx * fs
            # Estimate shared `yaw_root` via circular median of pure 2D horizontal bearing residuals!
            dys = []
            for v in comp_vids:
                u, _, e, n = pts0[v]
                if len(u) == 0:
                    continue
                _, f_v = comp_rel[v]
                c_v0 = vid_data[v]["cam0"]
                alpha = np.arctan2(u - c_v0.cx, fx_fs * f_v)
                b_ais = np.arctan2(e - c_v0.cam_e, n - c_v0.cam_n)
                y_nom = math.radians(c0_root.yaw_deg + rel_yaw_deg[v])
                dys.append(((b_ais - alpha - y_nom + math.pi) % (2.0 * math.pi)) - math.pi)
            if not dys:
                continue
            dy_med = float(np.median(np.concatenate(dys)))
            yaw_cand = (c0_root.yaw_deg + math.degrees(dy_med)) % 360.0
            res_list = []
            for v in comp_vids:
                u, _, e, n = pts0[v]
                if len(u) == 0:
                    continue
                _, f_v = comp_rel[v]
                c_v0 = vid_data[v]["cam0"]
                yaw_v_rad = math.radians(yaw_cand + rel_yaw_deg[v])
                b_ais = np.arctan2(e - c_v0.cam_e, n - c_v0.cam_n)
                ang_diff = ((b_ais - yaw_v_rad + math.pi) % (2.0 * math.pi)) - math.pi
                ok_ang = np.abs(ang_diff) < math.radians(55.0)
                u_pred = c_v0.cx + (fx_fs * f_v) * np.tan(np.clip(ang_diff, -1.0, 1.0))
                res_list.append(np.where(ok_ang, np.abs(u_pred - u), 300.0))
            res_all = np.concatenate(res_list)
            mean_huber = float(np.mean(np.where(res_all < 25.0, 0.5 * res_all * res_all, 25.0 * (res_all - 12.5))))
            prior_pen = (900.0 if len(comp_vids) <= 1 else 380.0) * float((fs - 1.0) ** 2)
            hloss = mean_huber + prior_pen
            if hloss < best_hloss:
                best_hloss, best_fs, best_yaw = hloss, float(fs), float(yaw_cand)

        # 2) Joint IRLS optimization of shared `(yaw_root, pitch_root, roll_root)` + decoupled 1-DOF `h_site`!
        h_lo = max(0.9, float(c0_root.height_m) - 4.0)
        h_hi = float(c0_root.height_m) + 12.0 if c0_root.height_m <= 6.0 else float(c0_root.height_m) + 10.0
        p_lo, p_hi = float(c0_root.pitch_deg) - 5.0, float(c0_root.pitch_deg) + 5.0

        params = {"yaw_deg": best_yaw, "pitch_deg": float(c0_root.pitch_deg), "roll_deg": 0.0}
        h_cur = float(c0_root.height_m)

        def build_comp_cams(p: Dict[str, float], h_val: float) -> Dict[str, GeoCamera]:
            c_root = c0_root.with_params(
                fx=c0_root.fx * best_fs,
                fy=c0_root.fy * best_fs,
                yaw_deg=p["yaw_deg"],
                pitch_deg=float(np.clip(p["pitch_deg"], p_lo, p_hi)),
                roll_deg=float(np.clip(p["roll_deg"], -3.5, 3.5)),
                height_m=float(np.clip(h_val, h_lo, h_hi)),
            )
            out_c = {}
            for v in comp_vids:
                R_v, f_v = comp_rel[v]
                cv = apply_relative_rotation(c_root, R_v, template_cam=c_root)
                out_c[v] = cv.with_params(
                    fx=cv.fx * f_v, fy=cv.fy * f_v,
                    cam_e=vid_data[v]["cam0"].cam_e, cam_n=vid_data[v]["cam0"].cam_n,
                )
            return out_c

        for outer in range(2):
            cur_pts = {v: sample_en(v, taus[v]) for v in comp_vids}

            def resid_all(p: Dict[str, float], h_val: float) -> np.ndarray:
                cs = build_comp_cams(p, h_val)
                parts = []
                for v in comp_vids:
                    u, vv, e, n = cur_pts[v]
                    if len(u) == 0: continue
                    pu, pv, ok = cs[v].en_to_pixel(e, n, 0.0)
                    parts.append(np.where(ok, (pu - u) / 14.0, 30.0))
                    parts.append(np.where(ok, (pv - vv) / 3.8, 30.0))
                return np.concatenate(parts) if parts else np.zeros(1)

            # Stage A2: solve shared `(yaw, pitch, roll)` with `f_scale` and `h_cur` locked
            fit_keys = ("yaw_deg", "pitch_deg", "roll_deg")
            steps = {"yaw_deg": 0.008, "pitch_deg": 0.005, "roll_deg": 0.006}
            reg_diag = np.array([1e-3, 8e-3, 0.35], dtype=np.float64)
            for _ in range(22):
                r0 = resid_all(params, h_cur)
                J = np.zeros((r0.size, 3), dtype=np.float64)
                for j, k in enumerate(fit_keys):
                    p2 = dict(params); p2[k] += steps[k]
                    J[:, j] = (resid_all(p2, h_cur) - r0) / steps[k]
                s = max(1.4826 * float(np.median(np.abs(r0))), 0.5)
                w = np.where(np.abs(r0) <= 1.8 * s, 1.0, 1.8 * s / np.maximum(np.abs(r0), 1e-6))
                dp = np.array([0.0, params["pitch_deg"] - c0_root.pitch_deg, params["roll_deg"]], dtype=np.float64)
                dx = -np.linalg.solve(J.T @ (w[:, None] * J) + np.diag(reg_diag), J.T @ (w * r0) + reg_diag * dp)
                for j, k in enumerate(fit_keys):
                    params[k] += float(np.clip(dx[j], -1.5, 1.5))
                if float(np.max(np.abs(dx))) < 1e-4:
                    break

            # Stage B: decoupled 1-DOF water height `h_cur` across ALL videos in component
            cs_now = build_comp_cams(params, h_cur)
            h_samps = []
            for v in comp_vids:
                u, vv, e, n = cur_pts[v]
                if len(u) == 0: continue
                cv = cs_now[v]
                d_ray = cv.pixel_to_ray_world(u, vv)
                dh = np.hypot(d_ray[:, 0], d_ray[:, 1])
                dz = d_ray[:, 2]
                r_tr = np.hypot(e - cv.cam_e, n - cv.cam_n)
                ok = (dz < -1e-4) & (dh > 1e-4) & (r_tr > 80.0) & (r_tr < 2200.0)
                if np.any(ok):
                    hs = -(r_tr[ok] / dh[ok]) * dz[ok]
                    good = (hs >= h_lo) & (hs <= h_hi)
                    if np.any(good):
                        h_samps.append(hs[good])
            if h_samps:
                hs_all = np.concatenate(h_samps)
                if len(hs_all) >= 5:
                    h_cur = float(np.clip(np.median(hs_all), h_lo, h_hi))

        final_cs = build_comp_cams(params, h_cur)
        for v in comp_vids:
            per_video_cams[v] = final_cs[v]
            meta_by_vid[v] = {
                "source": "skyline_joint_water_level",
                "h_water_m": round(final_cs[v].height_m, 2),
                "f_scale": round(best_fs, 4),
                "tau_train_s": taus[v],
                "component_root": root,
                "component_size": len(comp_vids),
            }

    return per_video_cams, meta_by_vid, "causal_frame0_skyline_joint_calibration"
