"""
Test YOLO hand detector (detector.pt) and visualize bounding boxes overlaid on images.

Usage:
  # Test on a folder of images:
  python scripts/test_yolo_detector.py --img_folder test_video/head_rgb_left/extracted_images

  # Test on a video file:
  python scripts/test_yolo_detector.py --video test_video/example.mp4

  # Custom options:
  python scripts/test_yolo_detector.py --img_folder /path/to/imgs --conf 0.2 --max_frames 50
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__) + '/..')

import argparse
import cv2
import numpy as np
import torch
from pathlib import Path
from glob import glob
from natsort import natsorted
from tqdm import tqdm
from ultralytics import YOLO

# Colors: left=green, right=red (BGR)
COLORS = {
    0: (0, 200, 0),    # left hand  - green
    1: (0, 0, 220),    # right hand - red
}
LABELS = {0: "Left", 1: "Right"}


def draw_boxes(img, boxes_xyxy, confs, classes):
    """Draw bboxes with class label and confidence on a copy of `img`."""
    vis = img.copy()
    H, W = vis.shape[:2]
    for i, (box, conf, cls) in enumerate(zip(boxes_xyxy, confs, classes)):
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        color = COLORS.get(int(cls), (200, 200, 0))
        label = f"{LABELS.get(int(cls), str(int(cls)))}  {conf:.2f}"

        # bbox rectangle
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

        # label background
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        ty = max(y1 - 4, th + baseline)
        cv2.rectangle(vis, (x1, ty - th - baseline), (x1 + tw, ty), color, -1)
        cv2.putText(vis, label, (x1, ty - baseline // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return vis


def extract_frames_from_video(video_path, max_frames=None):
    """Yield (frame_idx, frame_bgr) from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield idx, frame
        idx += 1
        if max_frames is not None and idx >= max_frames:
            break
    cap.release()


def run_detector(model, img_bgr, conf_thresh):
    """Run YOLO predict (no tracking) and return (boxes_xyxy, confs, classes)."""
    with torch.no_grad():
        results = model.predict(img_bgr, conf=conf_thresh, verbose=False)[0]
    if results.boxes is None or len(results.boxes) == 0:
        return np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int)
    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    classes = results.boxes.cls.cpu().numpy().astype(int)
    return boxes, confs, classes


def print_summary(per_frame_stats, total_frames):
    n_with_det = sum(1 for s in per_frame_stats if s["n_det"] > 0)
    n_left = sum(s["n_left"] for s in per_frame_stats)
    n_right = sum(s["n_right"] for s in per_frame_stats)
    avg_conf = (
        np.mean([c for s in per_frame_stats for c in s["confs"]])
        if any(s["confs"] for s in per_frame_stats)
        else float("nan")
    )
    print("\n=== Detection Summary ===")
    print(f"  Total frames processed  : {total_frames}")
    print(f"  Frames with detections  : {n_with_det}  ({100*n_with_det/max(total_frames,1):.1f}%)")
    print(f"  Total left-hand  dets   : {n_left}")
    print(f"  Total right-hand dets   : {n_right}")
    print(f"  Mean confidence (all)   : {avg_conf:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Test YOLO hand detector with bbox overlay")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--img_folder", type=str,
                     help="Folder of input images (*.jpg / *.png)")
    src.add_argument("--video", type=str,
                     help="Input video file (.mp4 etc.)")

    parser.add_argument("--detector_pt", type=str,
                        default="./weights/external/detector.pt",
                        help="Path to detector.pt weights")
    parser.add_argument("--conf", type=float, default=0.2,
                        help="YOLO confidence threshold (default: 0.2)")
    parser.add_argument("--out_dir", type=str, default=None,
                        help="Directory to save overlay images "
                             "(default: <input>/yolo_vis or ./yolo_vis_output)")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Stop after this many frames (useful for quick tests)")
    parser.add_argument("--save_video", action="store_true",
                        help="Also write a summary video (overlay_video.mp4) to out_dir")
    args = parser.parse_args()

    # --------------------------------------------------------------------- #
    # Resolve output directory
    # --------------------------------------------------------------------- #
    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.img_folder:
        out_dir = Path(args.img_folder).parent / "yolo_vis"
    else:
        out_dir = Path(args.video).parent / (Path(args.video).stem + "_yolo_vis")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory : {out_dir}")

    # --------------------------------------------------------------------- #
    # Load model
    # --------------------------------------------------------------------- #
    detector_pt = args.detector_pt
    if not os.path.isabs(detector_pt):
        detector_pt = os.path.join(os.path.dirname(__file__), "..", detector_pt)
    detector_pt = os.path.normpath(detector_pt)
    if not os.path.exists(detector_pt):
        raise FileNotFoundError(f"Detector weights not found: {detector_pt}")
    print(f"Loading detector : {detector_pt}")
    model = YOLO(detector_pt)
    print(f"Confidence thresh: {args.conf}")

    # --------------------------------------------------------------------- #
    # Build frame iterator
    # --------------------------------------------------------------------- #
    if args.img_folder:
        imgfiles = natsorted(
            glob(os.path.join(args.img_folder, "*.jpg")) +
            glob(os.path.join(args.img_folder, "*.png"))
        )
        if not imgfiles:
            raise RuntimeError(f"No images found in {args.img_folder}")
        if args.max_frames:
            imgfiles = imgfiles[:args.max_frames]

        def frame_iter():
            for idx, p in enumerate(imgfiles):
                img = cv2.imread(p)
                if img is None:
                    print(f"  WARN: cannot read {p}, skipping")
                    continue
                yield idx, img, os.path.basename(p)

        total_frames = len(imgfiles)
    else:
        def frame_iter():
            for idx, frm in extract_frames_from_video(args.video, args.max_frames):
                yield idx, frm, f"{idx:06d}.jpg"

        cap = cv2.VideoCapture(args.video)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if args.max_frames:
            total_frames = min(total_frames, args.max_frames)
        cap.release()

    # --------------------------------------------------------------------- #
    # Run detection and save overlay images
    # --------------------------------------------------------------------- #
    per_frame_stats = []
    video_writer = None

    print(f"\nRunning detection on {total_frames} frames ...")
    for idx, img_bgr, fname in tqdm(frame_iter(), total=total_frames):
        boxes, confs, classes = run_detector(model, img_bgr, args.conf)

        stat = {
            "frame": idx,
            "n_det": len(boxes),
            "n_left": int(np.sum(classes == 0)),
            "n_right": int(np.sum(classes == 1)),
            "confs": confs.tolist(),
        }
        per_frame_stats.append(stat)

        vis = draw_boxes(img_bgr, boxes, confs, classes)

        # Frame index overlay (top-left corner)
        cv2.putText(vis, f"frame {idx:05d}  dets:{len(boxes)}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (30, 30, 30), 3, cv2.LINE_AA)
        cv2.putText(vis, f"frame {idx:05d}  dets:{len(boxes)}",
                    (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)

        # Save image
        out_path = out_dir / fname
        cv2.imwrite(str(out_path), vis)

        # Optional video writer
        if args.save_video:
            if video_writer is None:
                H, W = vis.shape[:2]
                video_path = str(out_dir / "overlay_video.mp4")
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                video_writer = cv2.VideoWriter(video_path, fourcc, 30, (W, H))
            video_writer.write(vis)

    if video_writer is not None:
        video_writer.release()
        print(f"Saved video      : {out_dir / 'overlay_video.mp4'}")

    print_summary(per_frame_stats, total_frames)
    print(f"\nOverlay images saved to: {out_dir}")


if __name__ == "__main__":
    main()
