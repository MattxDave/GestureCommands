#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from mmpose.apis import MMPoseInferencer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Webcam whole-body pose with RTMDet + MMPose"
    )
    parser.add_argument("--device", default="cuda:0", help="cpu or cuda:0")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument(
        "--det-model",
        default="rtmdet_x_8xb32-300e_coco",
        help="MMDetection model name or config path",
    )
    parser.add_argument(
        "--pose-model",
        default="td-hm_hrnet-w48_8xb32-210e_coco-wholebody-384x288",
        help="MMPose model name or config path",
    )
    parser.add_argument("--det-weights", default=None, help="Detector checkpoint")
    parser.add_argument("--pose-weights", default=None, help="Pose checkpoint")
    parser.add_argument("--out", default=None, help="Output video path")
    parser.add_argument("--jsonl", default=None, help="Output JSONL path")
    parser.add_argument(
        "--no-overlay",
        action="store_true",
        help="Disable drawing keypoints on the output frame",
    )
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument(
        "--force-color",
        action="store_true",
        help="Try to force a color camera format (MJPG/YUYV)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "v4l2"],
        default="auto",
        help="Video backend to use (Linux only supports v4l2 or auto)",
    )
    parser.add_argument(
        "--print-camera-info",
        action="store_true",
        help="Log camera FOURCC and frame shape once on startup",
    )
    parser.add_argument("--width", type=int, default=None, help="Capture width")
    parser.add_argument("--height", type=int, default=None, help="Capture height")
    parser.add_argument(
        "--pixel-format",
        choices=["auto", "MJPG", "YUYV"],
        default="auto",
        help="Force pixel format when opening the camera",
    )
    return parser.parse_args()


def pick_vis_frame(result: dict, fallback: np.ndarray) -> np.ndarray:
    vis = result.get("visualization")
    if isinstance(vis, list) and vis:
        vis = vis[0]
    if isinstance(vis, np.ndarray):
        if vis.ndim == 2 or (vis.ndim == 3 and vis.shape[2] == 1):
            return fallback
        if vis.mean() < 1 and fallback.mean() > 1:
            return fallback
        return vis
    return fallback


def draw_keypoints(frame: np.ndarray, predictions: list, kpt_thr: float = 0.3) -> None:
    if not predictions:
        return
    stack = list(predictions)
    while stack:
        pred = stack.pop(0)
        if isinstance(pred, list):
            stack.extend(pred)
            continue
        if not isinstance(pred, dict):
            continue
        kpts = np.asarray(pred.get("keypoints", []), dtype=float)
        scores = np.asarray(pred.get("keypoint_scores", []), dtype=float)
        if kpts.ndim != 2 or scores.ndim != 1:
            continue
        for (x, y), score in zip(kpts, scores):
            if score < kpt_thr:
                continue
            cv2.circle(frame, (int(x), int(y)), 2, (0, 255, 0), -1)


def main() -> None:
    args = parse_args()

    inferencer = MMPoseInferencer(
        pose2d=args.pose_model,
        pose2d_weights=args.pose_weights,
        det_model=args.det_model,
        det_weights=args.det_weights,
        device=args.device,
    )

    if args.backend == "v4l2":
        cap = cv2.VideoCapture(args.camera_id, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera {args.camera_id}")

    cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    if args.pixel_format != "auto":
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.pixel_format))
    elif args.force_color:
        for fourcc in ("MJPG", "YUYV"):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    writer = None
    jsonl_fp = None

    try:
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))

        if args.jsonl:
            jsonl_path = Path(args.jsonl)
            jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            jsonl_fp = jsonl_path.open("w", encoding="utf-8")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if args.print_camera_info:
                fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
                fourcc = "".join(
                    [chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]
                )
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(
                    "Camera FOURCC="
                    f"{fourcc} size={width}x{height} frame_shape={frame.shape} dtype={frame.dtype}",
                    flush=True,
                )
                args.print_camera_info = False

            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
            elif frame.shape[2] == 1:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

            result = next(inferencer(frame, return_vis=True, black_background=False))
            vis_frame = pick_vis_frame(result, frame)

            if jsonl_fp:
                json.dump(result.get("predictions", {}), jsonl_fp)
                jsonl_fp.write("\n")

            if writer:
                writer.write(vis_frame)

            if not args.no_show:
                if vis_frame.ndim == 2:
                    vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_GRAY2BGR)
                elif vis_frame.shape[2] == 1:
                    vis_frame = cv2.cvtColor(vis_frame, cv2.COLOR_GRAY2BGR)

                if not args.no_overlay:
                    draw_keypoints(vis_frame, result.get("predictions", []))

                cv2.imshow("MMPose WholeBody", vis_frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
    finally:
        if jsonl_fp:
            jsonl_fp.close()
        if writer:
            writer.release()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
