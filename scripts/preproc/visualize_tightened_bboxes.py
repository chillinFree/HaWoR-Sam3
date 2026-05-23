"""Visualize SAM3 vs YOLO-tightened bboxes from a sam3_lr_cache.json.

After running the dual-prompt pipeline with YOLO bbox tightening (Stage A3),
each verified track frame may carry:
    - ``bbox_xyxy``       : final bbox handed to MANO (YOLO-tight or SAM3 fallback)
    - ``bbox_xyxy_sam3``  : original SAM3 bbox (only present on tightened frames)
    - ``bbox_source``     : "yolo_tightened" | "sam3"
    - ``yolo_conf``       : YOLO confidence on tightened frames
    - ``containment``     : intersection(yolo, sam3) / area(yolo)

This script overlays both rectangles on the source frame for every Nth frame
so the operator can eyeball whether arms are being correctly cropped off.

Usage:
    python scripts/preproc/visualize_tightened_bboxes.py \
        --cache_json test_video/head_rgb_left/sam3_lr_cache.json \
        --img_folder test_video/head_rgb_left/extracted_images
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from glob import glob

import cv2
import numpy as np


# Colors in BGR for cv2.
COLOR_SAM3 = (40, 40, 220)        # red   - original SAM3 bbox (with arm)
COLOR_TIGHTENED = (40, 220, 40)   # green - YOLO-tightened bbox
COLOR_KEPT_SAM3 = (40, 180, 220)  # amber - SAM3 bbox kept (YOLO missed but
                                  #         not part of a short interp gap)


def _natural_key(p):
    name = os.path.splitext(os.path.basename(p))[0]
    try:
        return (0, int(name))
    except ValueError:
        return (1, name)


def _list_frames(img_folder):
    paths = sorted(
        glob(os.path.join(img_folder, "*.jpg"))
        + glob(os.path.join(img_folder, "*.png")),
        key=_natural_key,
    )
    return paths


def _draw_box(img, box, color, label, label_above=True):
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    cv2.rectangle(img, (x0, y0), (x1, y1), color, 2)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    if label_above:
        ty = max(y0 - 4, th + baseline + 2)
    else:
        ty = min(y1 + th + baseline + 4, img.shape[0] - 2)
    cv2.rectangle(
        img,
        (x0, ty - th - baseline),
        (x0 + tw + 4, ty),
        color, -1,
    )
    cv2.putText(
        img, label, (x0 + 2, ty - baseline // 2),
        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Visualize SAM3 vs YOLO-tightened bboxes."
    )
    parser.add_argument("--cache_json", required=True,
                        help="Path to sam3_lr_cache.json")
    parser.add_argument("--img_folder", default=None,
                        help="Folder of source frames. Defaults to "
                             "<seq>/extracted_images (sibling of the cache JSON).")
    parser.add_argument("--out_dir", default=None,
                        help="Output directory. Defaults to "
                             "<seq>/sam3_tightened_vis/")
    parser.add_argument("--stride", type=int, default=5,
                        help="Draw one frame every N frames (default 5).")
    parser.add_argument("--max_frames", type=int, default=None,
                        help="Optional cap on number of frames drawn.")
    args = parser.parse_args()

    cache_path = os.path.abspath(args.cache_json)
    seq_folder = os.path.dirname(cache_path)
    if args.img_folder:
        img_folder = os.path.abspath(args.img_folder)
    else:
        img_folder = os.path.join(seq_folder, "extracted_images")
    out_dir = args.out_dir or os.path.join(seq_folder, "sam3_tightened_vis")
    os.makedirs(out_dir, exist_ok=True)

    if not os.path.exists(cache_path):
        print(f"[viz] ERROR cache JSON not found: {cache_path}", file=sys.stderr)
        sys.exit(2)
    with open(cache_path, "r") as f:
        cache = json.load(f)

    tracks = cache.get("tracks", [])
    if not tracks:
        print(f"[viz] WARN cache has no `tracks` entries; nothing to draw.")
        sys.exit(0)

    imgfiles = _list_frames(img_folder)
    if not imgfiles:
        print(f"[viz] ERROR no frames found in {img_folder}", file=sys.stderr)
        sys.exit(2)

    # Group: frame_idx -> list of (entry, frame_dict)
    frame_to_entries = defaultdict(list)
    for entry in tracks:
        side = entry.get("handedness")
        if side not in ("left", "right"):
            continue
        for fr in entry["frames"]:
            frame_to_entries[int(fr["frame"])].append((entry, fr))

    # Per-side counters
    summary = {
        "left":  {"tightened": 0, "kept_sam3": 0, "area_ratios": [], "yolo_confs": []},
        "right": {"tightened": 0, "kept_sam3": 0, "area_ratios": [], "yolo_confs": []},
    }
    for entry in tracks:
        side = entry.get("handedness")
        if side not in summary:
            continue
        for fr in entry["frames"]:
            src = fr.get("bbox_source", "sam3")
            if src == "yolo_tightened":
                summary[side]["tightened"] += 1
                if "bbox_xyxy_sam3" in fr:
                    sa = fr["bbox_xyxy_sam3"]
                    sam3_area = max(0.0, sa[2] - sa[0]) * max(0.0, sa[3] - sa[1])
                    yb = fr["bbox_xyxy"]
                    yolo_area = max(0.0, yb[2] - yb[0]) * max(0.0, yb[3] - yb[1])
                    if sam3_area > 0:
                        summary[side]["area_ratios"].append(yolo_area / sam3_area)
                if "yolo_conf" in fr:
                    summary[side]["yolo_confs"].append(float(fr["yolo_conf"]))
            else:
                summary[side]["kept_sam3"] += 1

    # Draw
    sorted_frames = sorted(frame_to_entries.keys())
    if args.stride > 1:
        sorted_frames = sorted_frames[::args.stride]
    if args.max_frames:
        sorted_frames = sorted_frames[: args.max_frames]

    n_drawn = 0
    for f in sorted_frames:
        if f >= len(imgfiles):
            continue
        img = cv2.imread(imgfiles[f])
        if img is None:
            continue
        for entry, fr in frame_to_entries[f]:
            side = entry["handedness"]
            oid = int(entry.get("obj_id", -1))
            src = fr.get("bbox_source", "sam3")
            sam3_bbox = fr.get("bbox_xyxy_sam3")
            final_bbox = fr["bbox_xyxy"]

            tag_side = "L" if side == "left" else "R"

            if src == "yolo_tightened":
                if sam3_bbox is not None:
                    _draw_box(
                        img, sam3_bbox, COLOR_SAM3,
                        f"{tag_side} obj{oid} SAM3",
                        label_above=True,
                    )
                cont = fr.get("containment")
                conf = fr.get("yolo_conf")
                lbl = f"{tag_side} obj{oid} YOLO"
                if conf is not None:
                    lbl += f" c={conf:.2f}"
                if cont is not None:
                    lbl += f" ct={cont:.2f}"
                _draw_box(img, final_bbox, COLOR_TIGHTENED, lbl, label_above=False)
            else:
                _draw_box(
                    img, final_bbox, COLOR_KEPT_SAM3,
                    f"{tag_side} obj{oid} SAM3-kept",
                    label_above=True,
                )

        # Frame index banner
        banner = f"frame {f:05d}"
        cv2.putText(img, banner, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, banner, (8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (240, 240, 240), 1, cv2.LINE_AA)

        out_path = os.path.join(out_dir, f"{f:05d}.jpg")
        cv2.imwrite(out_path, img)
        n_drawn += 1

    print(f"[viz] drew {n_drawn} frames -> {out_dir}")
    print("[viz] summary (per side):")
    for side, s in summary.items():
        total = s["tightened"] + s["kept_sam3"]
        mar = float(np.mean(s["area_ratios"])) if s["area_ratios"] else float("nan")
        mc = float(np.mean(s["yolo_confs"])) if s["yolo_confs"] else float("nan")
        print(
            f"  {side:5s}  tightened={s['tightened']:5d}  "
            f"kept_sam3={s['kept_sam3']:5d}  total={total:5d}  "
            f"mean_area_ratio={mar:.3f}  mean_yolo_conf={mc:.3f}"
        )

    meta = cache.get("meta", {})
    stage = meta.get("stage_status", {})
    print(f"[viz] a2_dual_resolve={stage.get('a2_dual_resolve')} "
          f"a3_tighten_yolo={stage.get('a3_tighten_yolo')}")


if __name__ == "__main__":
    main()
