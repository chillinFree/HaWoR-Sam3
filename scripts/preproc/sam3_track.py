"""
Stage A1: SAM 3.1 video promptable concept segmentation, runs in the `sam` conda env.

Reads a folder of extracted frames (e.g. <seq>/extracted_images/0000.jpg ...), runs
SAM 3.1 video propagation with text prompt(s) and writes the meta + raw_tracks
portion of the cache JSON consumed downstream by HaWoR's detect_track.

Two modes:
  * dual prompt (default, recommended): run two propagation passes -- one with
    `--text_prompt_left` (e.g. "left hand"), one with `--text_prompt_right`
    (e.g. "right hand") -- and write `raw_tracks_left` + `raw_tracks_right`.
    Downstream Stage A2 (`_detect_track_sam3_dual_prompt` in
    lib/pipeline/tools.py) trusts the per-side prompt for handedness and only
    falls back to the YOLO verifier when the two prompts collide on the same
    physical hand.
  * single prompt (legacy / fallback, `--mode single`): one pass with
    `--text_prompt` (default "hand"), writes `raw_tracks`. Used by the older
    `_detect_track_sam3` path which still relies on the WiLoR YOLO verifier
    for handedness.

This script intentionally writes only the meta+raw_tracks half of the cache, so
the in-process Stage A2 in the `hawor` env can be re-run cheaply.
"""

import argparse
import glob
import json
import os
import sys
import time
from datetime import datetime

import numpy as np
import torch


# --------------------------------------------------------------------------- #
# Visualization palette (RGB)
# --------------------------------------------------------------------------- #
_VIS_COLORS = [
    (255,  80,  80),   # red    - obj 0
    ( 80, 160, 255),   # blue   - obj 1
    ( 80, 230, 110),   # green  - obj 2
    (255, 200,  60),   # orange - obj 3
    (190,  80, 255),   # purple - obj 4
    ( 80, 230, 230),   # cyan   - obj 5
]


def _color_for_obj(oid):
    return _VIS_COLORS[int(oid) % len(_VIS_COLORS)]


def _draw_frame_vis(img_path, obj_ids, masks_np, bboxes_xyxy,
                     bbox_sources=None, mask_alpha=0.45):
    """Overlay colored masks + their tight mask-derived bboxes on one frame.

    The mask shown here is the same cleaned, image-space mask that the bbox
    was computed from in ``_bbox_from_mask`` so the two are always consistent.

    Args:
        img_path: path to original JPEG/PNG frame
        obj_ids: list[int]
        masks_np: list[np.ndarray (H,W) bool | None]  -- None means bbox-only
            (xywh fallback path).
        bboxes_xyxy: list[list[4]] absolute pixel coords
        bbox_sources: optional list of strings ("mask" | "xywh_fallback");
            controls the small ``[M]`` / ``[X]`` label tag.
        mask_alpha: float, mask fill opacity

    Returns:
        PIL Image (RGB).
    """
    from PIL import Image, ImageDraw
    img = Image.open(img_path).convert("RGB")
    W, H = img.size

    if bbox_sources is None:
        bbox_sources = [None] * len(obj_ids)

    for oid, mask_np, bbox, src in zip(obj_ids, masks_np, bboxes_xyxy, bbox_sources):
        color = _color_for_obj(oid)

        if mask_np is not None:
            m = mask_np
            if m.ndim == 3:
                m = m[0]
            # Defensive resize: the propagate loop already feeds us image-space
            # masks, so this branch is a no-op in the common case.
            if m.shape != (H, W):
                from PIL import Image as _Img
                m_img = _Img.fromarray(m.astype(np.uint8) * 255, "L")
                m_img = m_img.resize((W, H), resample=_Img.NEAREST)
                m = np.asarray(m_img) > 127
            overlay = np.zeros((H, W, 4), dtype=np.uint8)
            overlay[m] = (*color, int(255 * mask_alpha))
            mask_pil = Image.fromarray(overlay, "RGBA")
            img = img.convert("RGBA")
            img.paste(mask_pil, (0, 0), mask_pil)
            img = img.convert("RGB")

        draw = ImageDraw.Draw(img)
        x0, y0, x1, y1 = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
        draw.rectangle([x0, y0, x1, y1], outline=color, width=2)

        if src == "mask":
            tag = "M"
        elif src == "xywh_fallback":
            tag = "X"
        else:
            tag = "?"
        label = f"obj{oid}[{tag}]"
        lx = max(0, x0 + 2)
        ly = max(0, y0 - 14)
        for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
            draw.text((lx + dx, ly + dy), label, fill=(0, 0, 0))
        draw.text((lx, ly), label, fill=color)

    return img


def _natural_sort_key(p):
    name = os.path.splitext(os.path.basename(p))[0]
    try:
        return (0, int(name))
    except ValueError:
        return (1, name)


def _list_frames(img_folder):
    paths = sorted(glob.glob(os.path.join(img_folder, "*.jpg")), key=_natural_sort_key)
    if not paths:
        paths = sorted(glob.glob(os.path.join(img_folder, "*.png")), key=_natural_sort_key)
    return paths


def _read_image_size(path):
    from PIL import Image
    with Image.open(path) as im:
        return im.size  # (W, H)


def _xywh_rel_to_xyxy_abs(xywh_rel, W, H):
    x, y, w, h = float(xywh_rel[0]), float(xywh_rel[1]), float(xywh_rel[2]), float(xywh_rel[3])
    x0 = max(0.0, x * W)
    y0 = max(0.0, y * H)
    x1 = min(float(W), (x + w) * W)
    y1 = min(float(H), (y + h) * H)
    return [x0, y0, x1, y1]


def _largest_cc_mask(mask_bool):
    """Return the connected component containing the densest region of `mask_bool`.

    Implementation notes:
      * Uses **one** PIL flood-fill, seeded at the argmax of a box-blurred copy
        of the mask. The blur smears each pixel over its neighbourhood, so the
        brightest pixel after blur is guaranteed to sit inside the largest
        dense blob (isolated 1-2 px noise gets averaged down to ~0).
      * This avoids the O(num_components x N) cost of enumerating every CC,
        which is critical because SAM 3.1 occasionally emits masks with
        hundreds of scattered single-pixel noise components -- the naive
        "while-floodfill-until-empty" approach hangs on such frames.
      * Only PIL + numpy; no cv2/scipy/skimage (sam3 env does not have them).

    Args:
        mask_bool: np.ndarray (H, W) bool. Empty masks are returned as-is.

    Returns:
        np.ndarray (H, W) bool with only the largest connected component set.
    """
    from PIL import Image, ImageDraw, ImageFilter

    if mask_bool.size == 0 or not mask_bool.any():
        return mask_bool

    arr = (mask_bool.astype(np.uint8) * 255)

    # Density estimate. Box blur radius 3 -> 7x7 averaging window.
    # Restrict the score to foreground pixels so the seed always lands on a
    # mask pixel (otherwise argmax could pick a background pixel near, but
    # outside, the blob).
    blurred = np.asarray(
        Image.fromarray(arr, "L").filter(ImageFilter.BoxBlur(3))
    )
    score = blurred.astype(np.int32) * mask_bool.astype(np.int32)
    if score.max() == 0:
        return mask_bool  # nothing survived blur; bail out

    sy, sx = np.unravel_index(int(np.argmax(score)), score.shape)

    # Flood-fill the chosen component.
    # NOTE: Pillow 12.x has a regression where `Image.fromarray(...)` produces
    # an image whose `pixel.load()` operates on a buffer detached from
    # subsequent writes, so `ImageDraw.floodfill` silently no-ops.
    # Calling `.copy()` forces PIL to materialise its own buffer, which the
    # flood-fill then mutates correctly.
    pil = Image.fromarray(arr, "L").copy()
    ImageDraw.floodfill(pil, (int(sx), int(sy)), 128, thresh=0)
    return np.array(pil) == 128


def _bbox_from_mask(mask_np, image_size):
    """Compute a tight image-space xyxy bbox from a SAM binary mask.

    The mask is first resized (NEAREST) to the target image resolution so the
    bbox coords match the frame's pixel grid -- SAM's `out_binary_masks` can
    come back at a different resolution than the source frame. We then keep
    only the largest connected component to drop stray pixels that would
    otherwise inflate the bounding rectangle.

    Args:
        mask_np: np.ndarray (H_m, W_m) or (1, H_m, W_m) bool/uint8.
        image_size: (W, H) tuple of the target frame's pixel dimensions.

    Returns:
        (xyxy: list[4] float, area: int, cleaned_mask: np.ndarray (H, W) bool)
        or (None, 0, None) if the mask is empty after cleanup.
    """
    if mask_np.ndim == 3:
        mask_np = mask_np[0]
    W, H = int(image_size[0]), int(image_size[1])

    mask_bool = np.asarray(mask_np).astype(bool)
    if mask_bool.shape != (H, W):
        from PIL import Image as _Img
        m_img = _Img.fromarray(mask_bool.astype(np.uint8) * 255, "L")
        m_img = m_img.resize((W, H), resample=_Img.NEAREST)
        mask_bool = np.asarray(m_img) > 127

    cleaned = _largest_cc_mask(mask_bool)

    ys, xs = np.where(cleaned)
    if ys.size == 0:
        return None, 0, None
    x0, x1 = int(xs.min()), int(xs.max() + 1)
    y0, y1 = int(ys.min()), int(ys.max() + 1)
    area = int(cleaned.sum())
    return [float(x0), float(y0), float(x1), float(y1)], area, cleaned


def _ensure_pt_checkpoint(checkpoint_path):
    """Return a path to a `.pt` checkpoint compatible with torch.load.

    The official SAM 3.1 builder calls torch.load() on the checkpoint.
    If the user only has the ComfyUI-style fp16 .safetensors file we convert
    it into a sibling .pt once and reuse the cached file thereafter.
    """
    if checkpoint_path is None:
        return None
    if checkpoint_path.endswith(".pt") or checkpoint_path.endswith(".pth"):
        return checkpoint_path
    if checkpoint_path.endswith(".safetensors"):
        pt_path = checkpoint_path[: -len(".safetensors")] + ".pt"
        if os.path.exists(pt_path) and os.path.getsize(pt_path) > 0:
            print(f"[sam3] using cached .pt checkpoint: {pt_path}", flush=True)
            return pt_path
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise RuntimeError(
                "safetensors is required to convert the .safetensors checkpoint; "
                "pip install safetensors in the sam env."
            ) from e
        print(f"[sam3] converting {checkpoint_path} -> {pt_path} (one-time) ...", flush=True)
        state_dict = load_file(checkpoint_path)
        torch.save({"model": state_dict}, pt_path)
        print(f"[sam3] wrote {pt_path} ({os.path.getsize(pt_path) / 1e9:.2f} GB)", flush=True)
        return pt_path
    return checkpoint_path


def _resolve_checkpoint_path(cli_arg):
    """Pick the SAM 3.1 checkpoint path to use, in priority:
       1. --checkpoint CLI arg
       2. HAWOR_SAM3_CKPT env var
       3. <repo_root>/weights/sam/checkpoints/sam3.1_multiplex*.{pt,safetensors}
       4. None (fall back to HuggingFace auto-download in the builder)
    """
    if cli_arg:
        return cli_arg
    env = os.environ.get("HAWOR_SAM3_CKPT")
    if env:
        return env
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cand_dir = os.path.join(repo_root, "weights", "sam", "checkpoints")
    if os.path.isdir(cand_dir):
        for ext in (".pt", ".pth", ".safetensors"):
            for name in sorted(os.listdir(cand_dir)):
                if name.startswith("sam3.1_multiplex") and name.endswith(ext):
                    return os.path.join(cand_dir, name)
    return None


def _propagate_one_prompt(predictor, session_id, text_prompt, img_paths,
                           vis_dir=None, vis_stride=5, vis_tag=""):
    """Run one (reset -> add_prompt -> propagate) pass with `text_prompt`.

    Returns a dict[int -> dict] keyed by frame_idx with keys
        'obj_ids', 'bboxes_xyxy', 'mask_areas', 'scores', 'bbox_sources'.

    The bboxes are always in absolute image-pixel xyxy. The primary path
    derives the bbox from the SAM binary mask (after resizing to image
    resolution + keeping the largest connected component); we only fall
    back to ``out_boxes_xywh`` when the mask is empty/missing, and log a
    warning so the operator can audit those frames downstream.
    """
    predictor.handle_request(
        request=dict(type="reset_session", session_id=session_id)
    )

    print(f"[sam3] adding text prompt '{text_prompt}' at frame 0 ...", flush=True)
    predictor.handle_request(
        request=dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=0,
            text=text_prompt,
        )
    )

    if vis_dir:
        os.makedirs(vis_dir, exist_ok=True)
        print(f"[sam3] vis frames -> {vis_dir} (stride={vis_stride})", flush=True)

    # Image dimensions of the source frames -- needed up-front so we can
    # resize masks into image space before computing bboxes.
    W, H = _read_image_size(img_paths[0])

    print(f"[sam3] propagating ({vis_tag or text_prompt}) across video ...", flush=True)
    outputs_per_frame = {}
    t_start = time.time()
    n_yielded = 0
    n_vis_saved = 0
    n_fallback = 0

    for response in predictor.handle_stream_request(
        request=dict(type="propagate_in_video", session_id=session_id)
    ):
        frame_idx = int(response["frame_index"])
        out = response["outputs"]
        obj_ids = out["out_obj_ids"]
        if torch.is_tensor(obj_ids):
            obj_ids_list = obj_ids.detach().cpu().tolist()
        else:
            obj_ids_list = list(obj_ids)

        masks = out.get("out_binary_masks", None)
        boxes_xywh = out.get("out_boxes_xywh", None)
        probs = out.get("out_probs", None)

        per_frame = {
            "obj_ids": [],
            "bboxes_xyxy": [],
            "mask_areas": [],
            "scores": [],
            "bbox_sources": [],
        }

        vis_masks_np = []
        vis_bboxes = []
        vis_oids = []
        vis_sources = []

        for k, oid in enumerate(obj_ids_list):
            score = float(probs[k]) if probs is not None and len(probs) > k else 1.0

            bbox = None
            area = 0
            mask_np_for_vis = None
            bbox_source = None

            if masks is not None and len(masks) > k:
                mask_t = masks[k]
                if torch.is_tensor(mask_t):
                    mask_np = mask_t.detach().cpu().numpy().astype(bool)
                else:
                    mask_np = np.asarray(mask_t).astype(bool)
                bbox, area, cleaned_mask = _bbox_from_mask(mask_np, (W, H))
                if bbox is not None:
                    mask_np_for_vis = cleaned_mask
                    bbox_source = "mask"

            if bbox is None and boxes_xywh is not None and len(boxes_xywh) > k:
                row = boxes_xywh[k]
                if torch.is_tensor(row):
                    row = row.detach().cpu().tolist()
                else:
                    row = list(row)
                if max(row) <= 1.5:
                    bbox = _xywh_rel_to_xyxy_abs(row, W, H)
                else:
                    bbox = [float(v) for v in row]
                bbox_source = "xywh_fallback"
                n_fallback += 1
                print(
                    f"[sam3] WARN mask empty/missing at frame {frame_idx} "
                    f"obj {int(oid)}; using out_boxes_xywh fallback bbox={bbox}",
                    flush=True,
                )

            if bbox is None:
                continue

            per_frame["obj_ids"].append(int(oid))
            per_frame["bboxes_xyxy"].append([float(v) for v in bbox])
            per_frame["mask_areas"].append(int(area))
            per_frame["scores"].append(score)
            per_frame["bbox_sources"].append(bbox_source)

            vis_oids.append(int(oid))
            vis_masks_np.append(mask_np_for_vis)
            vis_bboxes.append([float(v) for v in bbox])
            vis_sources.append(bbox_source)

        outputs_per_frame[frame_idx] = per_frame
        n_yielded += 1

        if vis_dir and frame_idx % vis_stride == 0 and vis_oids:
            if frame_idx < len(img_paths):
                try:
                    vis_img = _draw_frame_vis(
                        img_paths[frame_idx],
                        vis_oids,
                        vis_masks_np,
                        vis_bboxes,
                        bbox_sources=vis_sources,
                    )
                    vis_path = os.path.join(vis_dir, f"{frame_idx:04d}.jpg")
                    vis_img.save(vis_path, quality=90)
                    n_vis_saved += 1
                except Exception as e:
                    print(f"[sam3] vis WARN frame {frame_idx}: {e}", flush=True)

    elapsed = time.time() - t_start
    print(f"[sam3] propagated {n_yielded} frames in {elapsed:.1f}s "
          f"({vis_tag or text_prompt}); xywh_fallback={n_fallback}", flush=True)
    if vis_dir:
        print(f"[sam3] saved {n_vis_saved} vis frames to {vis_dir}", flush=True)

    return outputs_per_frame


def _resolve_use_fa3(mode):
    """Decide whether to enable FlashAttention 3 in the SAM 3.1 builder.

    FA3 (the ``flash_attn_interface`` Hopper kernel) only runs on H100/H200
    class GPUs (compute capability >= 9.0). On older GPUs the kernel aborts
    with "FlashAttention only supports Ampere GPUs or newer" -- the message
    is misleading; the Hopper variant truly needs Hopper.

    Args:
        mode: one of ``"auto"``, ``"yes"``, ``"no"``.

    Returns:
        bool: True to pass ``use_fa3=True`` to the SAM 3.1 builder.
    """
    if mode == "yes":
        return True
    if mode == "no":
        return False
    if not torch.cuda.is_available():
        print("[sam3] use_fa3=auto -> CUDA unavailable; disabling FA3.", flush=True)
        return False
    try:
        major, minor = torch.cuda.get_device_capability(0)
    except Exception as e:
        print(f"[sam3] use_fa3=auto -> could not query device capability ({e}); "
              f"disabling FA3.", flush=True)
        return False
    enable = major >= 9
    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "?"
    print(f"[sam3] use_fa3=auto -> device='{dev_name}' sm={major}.{minor}; "
          f"FA3 {'enabled (Hopper+)' if enable else 'disabled (non-Hopper)'}.",
          flush=True)
    return enable


def run_sam3_video(img_folder, prompts, device, checkpoint_path,
                   vis_dir=None, vis_stride=5, use_fa3=True):
    """Run SAM 3.1 multiplex video tracking with one or more text prompts.

    Args:
        prompts: list of (side_tag, text_prompt) tuples. ``side_tag`` is used
            for cache keys and vis subdirs; common values are
            ``"left"`` / ``"right"`` for dual mode and ``"all"`` for single
            mode.
        vis_dir: parent directory for mask-overlay vis frames; per-prompt
            subdirectories ``<vis_dir>/<side_tag>/`` are created (single
            mode also uses ``<vis_dir>/<side_tag>/`` to keep schema uniform).
        vis_stride: save one vis frame every this many frames (default 5).
        use_fa3: whether to enable FlashAttention 3 in the SAM 3.1 model
            (Hopper-only; set False on Ampere or earlier).

    Returns:
        outputs_by_side: dict[side_tag -> outputs_per_frame], where each
            ``outputs_per_frame`` is dict[int -> dict] with keys
            'obj_ids', 'bboxes_xyxy', 'mask_areas', 'scores' (absolute pixel
            xyxy).
        H, W: int (image dimensions probed from frame 0).
        meta_extra: dict with model/version info plus the prompt mapping.
    """
    from sam3.model_builder import build_sam3_multiplex_video_predictor

    pt_ckpt = _ensure_pt_checkpoint(checkpoint_path)
    if pt_ckpt is not None:
        print(f"[sam3] loading local checkpoint: {pt_ckpt}", flush=True)
    else:
        print(f"[sam3] no local checkpoint found; builder will download from HF",
              flush=True)
    print(f"[sam3] building multiplex video predictor "
          f"(device={device}, use_fa3={use_fa3}) ...", flush=True)
    predictor = build_sam3_multiplex_video_predictor(
        checkpoint_path=pt_ckpt, use_fa3=use_fa3
    )

    print(f"[sam3] starting session on {img_folder} ...", flush=True)
    response = predictor.handle_request(
        request=dict(
            type="start_session",
            resource_path=img_folder,
        )
    )
    session_id = response["session_id"]

    img_paths = _list_frames(img_folder)
    W, H = _read_image_size(img_paths[0])

    outputs_by_side = {}
    for side_tag, text_prompt in prompts:
        side_vis_dir = None
        if vis_dir:
            side_vis_dir = os.path.join(vis_dir, side_tag)
        outputs_by_side[side_tag] = _propagate_one_prompt(
            predictor=predictor,
            session_id=session_id,
            text_prompt=text_prompt,
            img_paths=img_paths,
            vis_dir=side_vis_dir,
            vis_stride=vis_stride,
            vis_tag=side_tag,
        )

    meta_extra = {
        "sam3_model": "sam3.1_multiplex",
        "sam3_prompts": {tag: prompt for tag, prompt in prompts},
        "sam3_predictor_class": predictor.__class__.__name__,
        "mask_bbox_strategy": "largest_cc_image_space",
        "use_fa3": bool(use_fa3),
    }
    return outputs_by_side, H, W, meta_extra


def aggregate_to_raw_tracks(outputs_per_frame, num_frames, min_mask_area, min_track_frames):
    """Group per-frame detections by obj_id; apply mask_area + min_track_frames filters."""
    obj_to_frames = {}
    for f in range(num_frames):
        per = outputs_per_frame.get(f)
        if per is None:
            continue
        sources = per.get("bbox_sources") or ["mask"] * len(per["obj_ids"])
        for oid, bbox, area, score, src in zip(
            per["obj_ids"], per["bboxes_xyxy"], per["mask_areas"],
            per["scores"], sources,
        ):
            if area > 0 and area < min_mask_area:
                continue
            obj_to_frames.setdefault(int(oid), []).append(
                {
                    "frame": int(f),
                    "bbox_xyxy": [round(float(v), 2) for v in bbox],
                    "score": round(float(score), 4),
                    "mask_area": int(area),
                    "bbox_source": str(src) if src is not None else "mask",
                }
            )

    raw_tracks = []
    dropped = 0
    for oid in sorted(obj_to_frames):
        frames = obj_to_frames[oid]
        if len(frames) < min_track_frames:
            dropped += 1
            continue
        raw_tracks.append(
            {
                "obj_id": int(oid),
                "num_valid_frames": len(frames),
                "frames": frames,
            }
        )

    print(
        f"[sam3] obj_ids: kept {len(raw_tracks)} / dropped {dropped} "
        f"(min_track_frames={min_track_frames}, min_mask_area={min_mask_area})",
        flush=True,
    )
    return raw_tracks


def write_cache(out_path, meta, raw_tracks_by_side):
    """Merge into existing cache.

    ``raw_tracks_by_side`` is a dict mapping side tag (``"left"``, ``"right"``,
    or ``"all"`` for single-prompt mode) to its list of raw_tracks. The cache
    keys are:

    - ``raw_tracks_left`` / ``raw_tracks_right``  for dual-prompt mode (the
      preferred mode used by ``_detect_track_sam3_dual_prompt``).
    - ``raw_tracks`` (single list) for legacy single-prompt mode, consumed by
      the older YOLO-verifier path ``_detect_track_sam3``.

    Any pre-existing ``tracks`` (built by Stage A2) is dropped because it is
    derived from a stale raw_tracks layout. Both pre-existing
    ``raw_tracks_left/right`` and ``raw_tracks`` are also cleared so the new
    layout fully replaces the old one.
    """
    payload = {}
    if os.path.exists(out_path):
        try:
            with open(out_path, "r") as f:
                payload = json.load(f)
        except Exception:
            payload = {}

    for stale_key in ("raw_tracks", "raw_tracks_left", "raw_tracks_right"):
        if stale_key in payload:
            del payload[stale_key]

    payload["meta"] = meta
    counts = []
    for side, raw_tracks in raw_tracks_by_side.items():
        if side == "all":
            payload["raw_tracks"] = raw_tracks
        else:
            payload[f"raw_tracks_{side}"] = raw_tracks
        counts.append(f"{side}={len(raw_tracks)}")

    if "tracks" in payload:
        del payload["tracks"]
        # Invalidate every known A2 marker so whichever path re-runs A2 will
        # rebuild `tracks` from the new raw_tracks layout.
        for a2_key in ("a2_yolo_verify", "a2_dual_resolve"):
            meta.setdefault("stage_status", {})[a2_key] = "stale"
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=1)
    print(f"[sam3] wrote {out_path} ({', '.join(counts)})", flush=True)


def main():
    parser = argparse.ArgumentParser(description="SAM 3.1 video tracking (Stage A1)")
    parser.add_argument("--img_folder", required=True,
                        help="Folder containing extracted frames (.jpg/.png)")
    parser.add_argument("--out", required=True,
                        help="Output cache JSON path (e.g. <seq>/sam3_lr_cache.json)")
    parser.add_argument("--mode", choices=("dual", "single"), default="dual",
                        help="dual: two passes with --text_prompt_left + "
                             "--text_prompt_right (default, recommended). "
                             "single: legacy one-pass mode using --text_prompt, "
                             "downstream YOLO verifier is then required.")
    parser.add_argument("--text_prompt", default="hand",
                        help="(single mode only) one concept prompt covering "
                             "both hands.")
    parser.add_argument("--text_prompt_left", default="left hand",
                        help="(dual mode) prompt for the LEFT-hand pass.")
    parser.add_argument("--text_prompt_right", default="right hand",
                        help="(dual mode) prompt for the RIGHT-hand pass.")
    parser.add_argument("--min_mask_area", type=int, default=200)
    parser.add_argument("--min_track_frames", type=int, default=16)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--checkpoint", default=None,
                        help="Path to SAM 3.1 checkpoint (.pt or .safetensors). "
                             "Defaults to HAWOR_SAM3_CKPT env var or "
                             "<repo>/weights/sam/checkpoints/sam3.1_multiplex*.{pt,safetensors}")
    parser.add_argument("--vis_dir", default=None,
                        help="Parent directory to save mask-overlay vis frames. "
                             "In dual mode, per-side subdirs (left/, right/) "
                             "are created. Defaults to <out_dir>/sam3_vis. "
                             "Pass --no_vis to disable entirely.")
    parser.add_argument("--vis_stride", type=int, default=5,
                        help="Save a vis frame every N frames (default 5).")
    parser.add_argument("--no_vis", action="store_true",
                        help="Disable vis frame saving entirely.")
    parser.add_argument(
        "--use_fa3",
        choices=("auto", "yes", "no"),
        default=os.environ.get("HAWOR_SAM3_USE_FA3", "auto"),
        help="Enable FlashAttention 3 in the SAM 3.1 model. FA3 only runs on "
             "Hopper (H100/H200) GPUs; on Ampere/Turing/Volta or older it "
             "aborts at runtime. 'auto' (default) inspects the local GPU's "
             "compute capability and disables FA3 when SM < 9.0. Override via "
             "HAWOR_SAM3_USE_FA3=auto|yes|no.",
    )
    args = parser.parse_args()
    args.checkpoint = _resolve_checkpoint_path(args.checkpoint)
    args.use_fa3 = _resolve_use_fa3(args.use_fa3)

    if not args.no_vis and args.vis_dir is None:
        args.vis_dir = os.path.join(os.path.dirname(os.path.abspath(args.out)), "sam3_vis")

    paths = _list_frames(args.img_folder)
    if not paths:
        print(f"[sam3] no frames found in {args.img_folder}", file=sys.stderr)
        sys.exit(2)
    num_frames = len(paths)
    W, H = _read_image_size(paths[0])
    print(f"[sam3] {num_frames} frames at {W}x{H} from {args.img_folder} "
          f"(mode={args.mode})", flush=True)

    if args.mode == "dual":
        prompts = [
            ("left", args.text_prompt_left),
            ("right", args.text_prompt_right),
        ]
    else:
        prompts = [("all", args.text_prompt)]

    outputs_by_side, H_out, W_out, meta_extra = run_sam3_video(
        args.img_folder, prompts, args.device, args.checkpoint,
        vis_dir=args.vis_dir,
        vis_stride=args.vis_stride,
        use_fa3=args.use_fa3,
    )
    if (H_out, W_out) != (H, W):
        print(
            f"[sam3] WARN size mismatch: probe={W}x{H}, predictor={W_out}x{H_out}; "
            f"using probe values",
            flush=True,
        )

    raw_tracks_by_side = {}
    for side, outputs_per_frame in outputs_by_side.items():
        raw_tracks_by_side[side] = aggregate_to_raw_tracks(
            outputs_per_frame,
            num_frames=num_frames,
            min_mask_area=args.min_mask_area,
            min_track_frames=args.min_track_frames,
        )

    params = {
        "min_mask_area": args.min_mask_area,
        "min_track_frames": args.min_track_frames,
        "mode": args.mode,
    }
    if args.mode == "dual":
        params["text_prompt_left"] = args.text_prompt_left
        params["text_prompt_right"] = args.text_prompt_right
    else:
        params["text_prompt"] = args.text_prompt

    meta = {
        "video_img_folder": os.path.abspath(args.img_folder),
        "num_frames": num_frames,
        "img_size": [W, H],
        "created_at_a1": datetime.now().isoformat(timespec="seconds"),
        **meta_extra,
        "params": params,
        "stage_status": {"a1_sam3": "done"},
        "a1_mode": args.mode,
    }
    if args.vis_dir:
        meta["vis_dir"] = args.vis_dir
        meta["vis_stride"] = args.vis_stride
    write_cache(args.out, meta, raw_tracks_by_side)


if __name__ == "__main__":
    main()
