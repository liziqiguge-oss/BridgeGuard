"""
BridgeGuard CLI Entrypoint:
  python -m bridgeguard prepare  --site S1_high_erqi --train Video-01,Video-02 --out artifacts/S1
  python -m bridgeguard replay   --video Video-10 --bundle artifacts/S1 --mode ais_vision_fusion --out runs/r1
  python -m bridgeguard evaluate --run runs/r1 --video Video-10 --out eval/r1
  python -m bridgeguard serve    --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import evaluate_run, load_site_bundle, prepare_site_bundle, replay_video


def main() -> None:
    parser = argparse.ArgumentParser(prog="bridgeguard", description="BridgeGuard Engineering CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Offline site calibration + Group-L1 bundle builder")
    p_prep.add_argument("--site", required=True, help="Site ID from configs/yangtze_sites.json")
    p_prep.add_argument("--train", required=True, help="Comma-separated training video IDs (e.g. Video-01,Video-02)")
    p_prep.add_argument("--heldout", default="", help="Optional comma-separated heldout videos (leakage guard)")
    p_prep.add_argument("--out", required=True, help="Output artifact directory")
    p_prep.add_argument("--no-struct-ctrl", action="store_true", help="Disable fixed structural control points")
    p_prep.add_argument("--group-l1-audit", action="store_true", help="Run offline Group-L1 maskout audit")

    p_rep = sub.add_parser("replay", help="Strictly causal single-pass replay")
    p_rep.add_argument("--video", required=True, help="Video ID (e.g. Video-10)")
    p_rep.add_argument("--bundle", default="", help="Path to SiteBundle directory")
    p_rep.add_argument("--mode", default="ais_vision_fusion", choices=["ais_only", "vision_only", "ais_vision_fusion"])
    p_rep.add_argument("--predictor", default="soft_fairway_nomoto", choices=["const_vel", "soft_fairway_nomoto"])
    p_rep.add_argument("--raw-calib", action="store_true", help="Use raw camera_para.txt instead of calibrated bundle")
    p_rep.add_argument("--input-source", default="gt_fusion_boxes", choices=["gt_fusion_boxes", "raw_video_decode"])
    p_rep.add_argument("--max-s", type=float, default=None, help="Optional prefix duration cap in seconds")
    p_rep.add_argument("--out", required=True, help="Run output directory")
    p_rep.add_argument("--overwrite", action="store_true")

    p_ev = sub.add_parser("evaluate", help="Independent post-hoc evaluation against raw AIS & Group-L1 reference")
    p_ev.add_argument("--run", required=True, help="Closed replay run directory")
    p_ev.add_argument("--video", required=True, help="Video ID")
    p_ev.add_argument("--out", required=True, help="Evaluation output directory")

    p_srv = sub.add_parser("serve", help="Launch live BridgeGuard web command center")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    args = parser.parse_args()
    if args.cmd == "prepare":
        train_v = [x.strip() for x in args.train.split(",") if x.strip()]
        held_v = [x.strip() for x in args.heldout.split(",") if x.strip()] or None
        b = prepare_site_bundle(
            site_id=args.site,
            train_videos=train_v,
            heldout_videos=held_v,
            out_dir=Path(args.out),
            use_structural_control_points=not args.no_struct_ctrl,
            run_group_l1_audit=args.group_l1_audit,
        )
        print(json.dumps({"ok": True, "site_id": b.site_id, "ref_vid": b.ref_vid, "method": b.calibration_method, "out": args.out}, ensure_ascii=False))
    elif args.cmd == "replay":
        bundle = load_site_bundle(Path(args.bundle)) if args.bundle else None
        m = replay_video(
            vid=args.video,
            bundle=bundle,
            out_dir=Path(args.out),
            mode=args.mode,
            predictor_method=args.predictor,
            use_calibration=not args.raw_calib,
            input_source=args.input_source,
            max_duration_s=args.max_s,
            overwrite=args.overwrite,
        )
        print(json.dumps({"ok": True, "complete": m["complete"], "frames": m["n_frames_processed"], "latency_total": m["latency_ms"]["total"]}, ensure_ascii=False))
    elif args.cmd == "evaluate":
        res = evaluate_run(Path(args.run), args.video, out_dir=Path(args.out))
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.cmd == "serve":
        import uvicorn
        uvicorn.run("web.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
