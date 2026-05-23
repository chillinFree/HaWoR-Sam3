import json
import os
import subprocess
import sys
from datetime import datetime

import cv2
import joblib
from tqdm import tqdm
import numpy as np
import torch
from hawor.utils.process import run_mano, run_mano_left

from lib.eval_utils.custom_utils import cam_to_img, load_gt_cam
from ultralytics import YOLO


if torch.cuda.is_available():
    autocast = torch.cuda.amp.autocast
else:
    class autocast:
        def __init__(self, enabled=True):
            pass
        def __enter__(self):
            pass
        def __exit__(self, *args):
            pass


# --------------------------------------------------------------------------- #
# Default knobs for the SAM3 + YOLO-verifier hand-track pipeline. Each one can
# be overridden via an env var (so demo.py / users can tweak without editing).
# --------------------------------------------------------------------------- #
_SAM3_DEFAULTS = dict(
    detector_pt_path="./weights/external/detector.pt",
    # Dual-prompt mode (new default)
    sam3_prompt_left="left hand",
    sam3_prompt_right="right hand",
    collision_iou_thr=0.5,
    collision_centroid_frac=0.05,
    collision_min_common_frac=0.5,
    collision_min_common_frames=8,
    # High-IoU short-circuit: when the two tracks have near-identical bboxes
    # on even a small number of common frames, that's unambiguous evidence
    # they lock onto the same physical hand. This catches late-sequence
    # collisions (e.g. one hand exits frame and SAM3 starts tracking the
    # other hand under both prompts) that the min_common_* gates would miss
    # because the primary on one side is sparse / partially-occluded.
    collision_high_iou_thr=0.85,
    collision_high_iou_min_common=4,
    # When the collision rescue ends up dropping one whole side, try to
    # promote the next-best alt track on that side that does NOT collide
    # with the kept opposite-side tracks. See _try_alt_rescue_after_collision
    # for the full logic. Disable with HAWOR_COLLISION_ALT_RESCUE=0.
    collision_alt_rescue=True,
    # Single-prompt legacy mode
    sam3_text_prompt="hand",
    # Shared
    min_mask_area=200,
    min_track_frames=16,
    # YOLO verifier knobs (used by legacy sam3 mode and by dual-mode collision rescue)
    verifier_sample_n=30,
    verifier_yolo_conf=0.05,
    min_confident_votes=3,
    sam3_yolo_match_iou_thr=0.15,
    duplicate_track_iou_thr=0.40,
    # Stage A3: YOLO bbox tightening (replaces SAM3 "hand+arm" bbox with the
    # WiLoR detector's hand-only bbox when it is contained inside the SAM3 box)
    tighten_with_yolo=True,
    tighten_yolo_conf=0.05,
    tighten_containment_thr=0.5,
    tighten_max_interp_gap=2,
)


def _env_bool(value, default):
    if value is None or value == "":
        return default
    return str(value).strip().lower() not in ("0", "false", "no", "off")


def _env_override(key, default, cast):
    v = os.environ.get(key)
    if v is None or v == "":
        return default
    try:
        return cast(v)
    except Exception:
        return default


def _resolve_sam3_params():
    p = dict(_SAM3_DEFAULTS)
    p["detector_pt_path"] = _env_override("HAWOR_DETECTOR_PT", p["detector_pt_path"], str)
    p["sam3_text_prompt"] = _env_override("HAWOR_SAM3_PROMPT", p["sam3_text_prompt"], str)
    p["sam3_prompt_left"] = _env_override("HAWOR_SAM3_PROMPT_LEFT", p["sam3_prompt_left"], str)
    p["sam3_prompt_right"] = _env_override("HAWOR_SAM3_PROMPT_RIGHT", p["sam3_prompt_right"], str)
    p["collision_iou_thr"] = _env_override("HAWOR_COLLISION_IOU_THR", p["collision_iou_thr"], float)
    p["collision_centroid_frac"] = _env_override("HAWOR_COLLISION_CENTROID_FRAC", p["collision_centroid_frac"], float)
    p["collision_min_common_frac"] = _env_override("HAWOR_COLLISION_MIN_COMMON_FRAC", p["collision_min_common_frac"], float)
    p["collision_min_common_frames"] = _env_override("HAWOR_COLLISION_MIN_COMMON_FRAMES", p["collision_min_common_frames"], int)
    p["collision_high_iou_thr"] = _env_override("HAWOR_COLLISION_HIGH_IOU_THR", p["collision_high_iou_thr"], float)
    p["collision_high_iou_min_common"] = _env_override("HAWOR_COLLISION_HIGH_IOU_MIN_COMMON", p["collision_high_iou_min_common"], int)
    p["collision_alt_rescue"] = _env_bool(os.environ.get("HAWOR_COLLISION_ALT_RESCUE"), p["collision_alt_rescue"])
    p["min_mask_area"] = _env_override("HAWOR_MIN_MASK_AREA", p["min_mask_area"], int)
    p["min_track_frames"] = _env_override("HAWOR_MIN_TRACK_FRAMES", p["min_track_frames"], int)
    p["verifier_sample_n"] = _env_override("HAWOR_VERIFIER_SAMPLE_N", p["verifier_sample_n"], int)
    p["verifier_yolo_conf"] = _env_override("HAWOR_VERIFIER_YOLO_CONF", p["verifier_yolo_conf"], float)
    p["min_confident_votes"] = _env_override("HAWOR_MIN_CONF_VOTES", p["min_confident_votes"], int)
    p["sam3_yolo_match_iou_thr"] = _env_override("HAWOR_MATCH_IOU_THR", p["sam3_yolo_match_iou_thr"], float)
    p["duplicate_track_iou_thr"] = _env_override("HAWOR_DUP_IOU_THR", p["duplicate_track_iou_thr"], float)
    p["tighten_with_yolo"] = _env_bool(os.environ.get("HAWOR_TIGHTEN_WITH_YOLO"), p["tighten_with_yolo"])
    p["tighten_yolo_conf"] = _env_override("HAWOR_TIGHTEN_YOLO_CONF", p["tighten_yolo_conf"], float)
    p["tighten_containment_thr"] = _env_override("HAWOR_TIGHTEN_CONTAINMENT_THR", p["tighten_containment_thr"], float)
    p["tighten_max_interp_gap"] = _env_override("HAWOR_TIGHTEN_MAX_INTERP_GAP", p["tighten_max_interp_gap"], int)
    return p


# --------------------------------------------------------------------------- #
# Geometry helpers
# --------------------------------------------------------------------------- #
def _iou_xyxy(a, b):
    """IoU on absolute xyxy boxes. Returns 0 for malformed boxes."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0)
    iy0 = max(ay0, by0)
    ix1 = min(ax1, bx1)
    iy1 = min(ay1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    aarea = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
    barea = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
    union = aarea + barea - inter
    if union <= 0:
        return 0.0
    return float(inter / union)


def _sample_evenly(values, n):
    if len(values) <= n:
        return list(values)
    idx = np.linspace(0, len(values) - 1, num=n).round().astype(int)
    return [values[int(i)] for i in idx]


# --------------------------------------------------------------------------- #
# Stage A2: YOLO handedness verifier (in-process, hawor env)
# --------------------------------------------------------------------------- #
def yolo_handedness_verify(raw_tracks, imgfiles, params, log_prefix="[yolo-verify]"):
    """Vote left/right for every SAM3 obj_id by running detector.pt only on the
    sampled frames where some obj_id is still unconfirmed. Pure greedy IoU
    matching; YOLO's track_id is intentionally discarded.

    Returns:
        per_obj: dict[obj_id] -> {
            'votes_left': int, 'votes_right': int,
            'samples_taken': int, 'frames_attempted': int,
            'handedness': 'left' | 'right' | 'unknown',
        }
    """
    yolo = YOLO(params["detector_pt_path"])

    # Build index: obj_id -> {frame -> bbox_xyxy}
    obj_frame_box = {}
    for tr in raw_tracks:
        oid = int(tr["obj_id"])
        m = {}
        for f in tr["frames"]:
            m[int(f["frame"])] = list(map(float, f["bbox_xyxy"]))
        obj_frame_box[oid] = m

    obj_ids = list(obj_frame_box.keys())
    if not obj_ids:
        return {}

    # Per-obj sample lists, then collapse to a sorted "frames to inspect" list
    # tagged with the set of obj_ids that need a check there.
    n_per_obj = params["verifier_sample_n"]
    frame_to_oids = {}
    for oid, m in obj_frame_box.items():
        sampled = _sample_evenly(sorted(m.keys()), n_per_obj)
        for f in sampled:
            frame_to_oids.setdefault(f, set()).add(oid)

    confirmed = set()
    per_obj = {oid: {"votes_left": 0, "votes_right": 0, "samples_taken": 0,
                     "frames_attempted": 0} for oid in obj_ids}
    min_votes = params["min_confident_votes"]
    iou_thr = params["sam3_yolo_match_iou_thr"]
    yolo_conf = params["verifier_yolo_conf"]

    pbar = tqdm(sorted(frame_to_oids.keys()), desc="yolo-verify", leave=False)
    for f in pbar:
        unconfirmed_in_frame = frame_to_oids[f] - confirmed
        if not unconfirmed_in_frame:
            continue
        if len(confirmed) >= len(obj_ids):
            break

        if f >= len(imgfiles):
            continue
        img = cv2.imread(imgfiles[f])
        if img is None:
            continue

        with torch.no_grad():
            res = yolo.predict(img, conf=yolo_conf, verbose=False)[0]
        if res.boxes is None or len(res.boxes) == 0:
            for oid in unconfirmed_in_frame:
                per_obj[oid]["frames_attempted"] += 1
            continue

        cand_xyxy = res.boxes.xyxy.cpu().numpy()
        cand_cls = res.boxes.cls.cpu().numpy().astype(int)

        # Greedy IoU match: sort all (sam3_obj, yolo_cand) pairs by IoU desc
        pairs = []
        for oid in unconfirmed_in_frame:
            sam3_box = obj_frame_box[oid][f]
            for ci in range(len(cand_xyxy)):
                v = _iou_xyxy(sam3_box, cand_xyxy[ci].tolist())
                if v >= iou_thr:
                    pairs.append((v, oid, ci))
        pairs.sort(reverse=True)

        used_o, used_c = set(), set()
        attempted_oids = set()
        for v, oid, ci in pairs:
            if oid in used_o or ci in used_c:
                continue
            cls = int(cand_cls[ci])
            side = "left" if cls == 0 else "right"
            per_obj[oid][f"votes_{side}"] += 1
            per_obj[oid]["samples_taken"] += 1
            used_o.add(oid)
            used_c.add(ci)
            attempted_oids.add(oid)
            if max(per_obj[oid]["votes_left"], per_obj[oid]["votes_right"]) >= min_votes:
                confirmed.add(oid)

        for oid in unconfirmed_in_frame:
            per_obj[oid]["frames_attempted"] += 1

    pbar.close()

    for oid, v in per_obj.items():
        if v["votes_left"] == 0 and v["votes_right"] == 0:
            v["handedness"] = "unknown"
        elif v["votes_left"] >= v["votes_right"]:
            v["handedness"] = "left" if v["votes_left"] >= min_votes else "unknown"
        else:
            v["handedness"] = "right" if v["votes_right"] >= min_votes else "unknown"

    n_known = sum(v["handedness"] != "unknown" for v in per_obj.values())
    print(
        f"{log_prefix} confirmed {n_known}/{len(per_obj)} obj_ids "
        f"(votes thr={min_votes}, iou_match_thr={iou_thr}, yolo_conf={yolo_conf})",
        flush=True,
    )
    return per_obj


# --------------------------------------------------------------------------- #
# Stage A3: per-frame bbox tightening with WiLoR detector.pt
# --------------------------------------------------------------------------- #
def _containment_xyxy(small, big):
    """Return intersection(small, big) / area(small).

    When the SAM3 bbox includes the bare forearm and the WiLoR detector
    bbox covers only the hand, the YOLO box is essentially a subset of the
    SAM3 box. Containment is close to 1.0 in that case while IoU drops in
    proportion to the size mismatch, so we use containment as the match
    metric and not IoU. Returns 0 for malformed boxes.
    """
    sx0, sy0, sx1, sy1 = small
    bx0, by0, bx1, by1 = big
    ix0 = max(sx0, bx0)
    iy0 = max(sy0, by0)
    ix1 = min(sx1, bx1)
    iy1 = min(sy1, by1)
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    sarea = max(0.0, sx1 - sx0) * max(0.0, sy1 - sy0)
    if sarea <= 0:
        return 0.0
    return float(inter / sarea)


def _bbox_area(box):
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _tighten_track_bboxes_with_yolo(
    verified, imgfiles, params, log_prefix="[tighten]"
):
    """In-place tighten ``frames[].bbox_xyxy`` on each entry of ``verified``.

    For every (entry, frame) pair, query the WiLoR YOLO detector on that
    frame, pick the detection whose class matches the entry's handedness
    and whose containment-in-SAM3-bbox is highest. If the best containment
    clears ``tighten_containment_thr``, replace the SAM3 bbox with the YOLO
    bbox (keeping the original under ``bbox_xyxy_sam3``).

    Hybrid miss handling: when YOLO fails to detect the side for a short
    consecutive run (<= ``tighten_max_interp_gap`` frames), those frames
    are dropped from the entry so that HaWoR's downstream
    ``interpolate_bboxes`` fills them from neighbours. Longer YOLO-miss
    runs retain the original SAM3 bbox to avoid creating large holes.

    Returns a dict with per-side counters that the caller can stuff into
    ``rescue_meta``.
    """
    if not verified:
        return {"left": {}, "right": {}}

    yolo = YOLO(params["detector_pt_path"])
    yolo_conf = float(params["tighten_yolo_conf"])
    cont_thr = float(params["tighten_containment_thr"])
    max_gap = int(params["tighten_max_interp_gap"])

    # frame_idx -> list[(entry, frame_dict)]
    frame_to_entries = {}
    for entry in verified:
        if entry.get("handedness") not in ("left", "right"):
            continue
        for fr in entry["frames"]:
            frame_to_entries.setdefault(int(fr["frame"]), []).append((entry, fr))

    if not frame_to_entries:
        return {"left": {}, "right": {}}

    # Per-entry tracking: hit (frame with replacement) or miss (no YOLO match)
    entry_hits = {id(e): set() for e in verified}
    entry_misses = {id(e): set() for e in verified}
    ratio_acc = {id(e): [] for e in verified}
    yolo_conf_acc = {id(e): [] for e in verified}

    pbar = tqdm(sorted(frame_to_entries.keys()), desc="yolo-tighten", leave=False)
    for f in pbar:
        if f >= len(imgfiles):
            for entry, _fr in frame_to_entries[f]:
                entry_misses[id(entry)].add(f)
            continue
        img = cv2.imread(imgfiles[f])
        if img is None:
            for entry, _fr in frame_to_entries[f]:
                entry_misses[id(entry)].add(f)
            continue

        with torch.no_grad():
            res = yolo.predict(img, conf=yolo_conf, verbose=False)[0]

        if res.boxes is None or len(res.boxes) == 0:
            for entry, _fr in frame_to_entries[f]:
                entry_misses[id(entry)].add(f)
            continue

        ybox = res.boxes.xyxy.cpu().numpy()
        ycls = res.boxes.cls.cpu().numpy().astype(int)
        yconfs = res.boxes.conf.cpu().numpy()

        for entry, fr in frame_to_entries[f]:
            target_cls = 0 if entry["handedness"] == "left" else 1
            sam3_box = [float(v) for v in fr["bbox_xyxy"]]
            best_ci = -1
            best_cont = -1.0
            for ci in range(len(ybox)):
                if int(ycls[ci]) != target_cls:
                    continue
                cont = _containment_xyxy(ybox[ci].tolist(), sam3_box)
                if cont > best_cont:
                    best_cont = cont
                    best_ci = ci

            if best_ci < 0 or best_cont < cont_thr:
                entry_misses[id(entry)].add(f)
                continue

            yolo_box = [round(float(v), 2) for v in ybox[best_ci].tolist()]
            if "bbox_xyxy_sam3" not in fr:
                fr["bbox_xyxy_sam3"] = [round(float(v), 2) for v in sam3_box]
            sam3_area = _bbox_area(sam3_box)
            yolo_area = _bbox_area(yolo_box)
            if sam3_area > 0:
                ratio_acc[id(entry)].append(yolo_area / sam3_area)
            yolo_conf_acc[id(entry)].append(float(yconfs[best_ci]))
            fr["bbox_xyxy"] = yolo_box
            fr["bbox_source"] = "yolo_tightened"
            fr["yolo_conf"] = round(float(yconfs[best_ci]), 4)
            fr["containment"] = round(float(best_cont), 4)
            entry_hits[id(entry)].add(f)

    pbar.close()

    # Hybrid miss handling: drop short consecutive-miss runs so HaWoR
    # interpolates them; keep SAM3 bbox on longer runs.
    summary = {"left": {"n_entries": 0, "n_tightened": 0, "n_kept_sam3": 0,
                          "n_dropped_for_interp": 0, "area_ratios": [],
                          "yolo_confs": []},
                "right": {"n_entries": 0, "n_tightened": 0, "n_kept_sam3": 0,
                          "n_dropped_for_interp": 0, "area_ratios": [],
                          "yolo_confs": []}}

    for entry in verified:
        side = entry.get("handedness")
        if side not in ("left", "right"):
            continue
        summary[side]["n_entries"] += 1

        frames_sorted = sorted(entry["frames"], key=lambda fr: int(fr["frame"]))
        hits = entry_hits[id(entry)]
        misses = entry_misses[id(entry)]

        # Walk the (sorted) frame list and identify maximal runs of
        # adjacent-frame-index misses.
        drop_indices = set()
        run_idx = []
        for i, fr in enumerate(frames_sorted):
            t = int(fr["frame"])
            is_miss = t in misses
            if is_miss:
                if run_idx and int(frames_sorted[run_idx[-1]]["frame"]) == t - 1:
                    run_idx.append(i)
                else:
                    if 0 < len(run_idx) <= max_gap:
                        drop_indices.update(run_idx)
                    run_idx = [i]
            else:
                if 0 < len(run_idx) <= max_gap:
                    drop_indices.update(run_idx)
                run_idx = []
        if 0 < len(run_idx) <= max_gap:
            drop_indices.update(run_idx)

        kept = []
        for i, fr in enumerate(frames_sorted):
            t = int(fr["frame"])
            if i in drop_indices:
                summary[side]["n_dropped_for_interp"] += 1
                continue
            if t in hits:
                summary[side]["n_tightened"] += 1
            else:
                fr.setdefault("bbox_source", "sam3")
                summary[side]["n_kept_sam3"] += 1
            kept.append(fr)
        entry["frames"] = kept

        summary[side]["area_ratios"].extend(ratio_acc[id(entry)])
        summary[side]["yolo_confs"].extend(yolo_conf_acc[id(entry)])

    out = {}
    for side, s in summary.items():
        ar = s.pop("area_ratios")
        yc = s.pop("yolo_confs")
        s["mean_area_ratio"] = round(float(np.mean(ar)), 4) if ar else None
        s["mean_yolo_conf"] = round(float(np.mean(yc)), 4) if yc else None
        out[side] = s

    print(
        f"{log_prefix} left: tightened={out['left']['n_tightened']} "
        f"kept_sam3={out['left']['n_kept_sam3']} "
        f"dropped={out['left']['n_dropped_for_interp']} "
        f"mean_area_ratio={out['left']['mean_area_ratio']} | "
        f"right: tightened={out['right']['n_tightened']} "
        f"kept_sam3={out['right']['n_kept_sam3']} "
        f"dropped={out['right']['n_dropped_for_interp']} "
        f"mean_area_ratio={out['right']['mean_area_ratio']} "
        f"(conf={yolo_conf}, containment_thr={cont_thr}, max_gap={max_gap})",
        flush=True,
    )
    return out


# --------------------------------------------------------------------------- #
# Conflict resolution: two obj_ids voted to the same side
# --------------------------------------------------------------------------- #
def _track_pair_dup_iou(raw_track_a, raw_track_b):
    """Median IoU on common frames between two raw tracks (xyxy bboxes)."""
    fa = {int(f["frame"]): list(map(float, f["bbox_xyxy"])) for f in raw_track_a["frames"]}
    fb = {int(f["frame"]): list(map(float, f["bbox_xyxy"])) for f in raw_track_b["frames"]}
    common = sorted(set(fa.keys()) & set(fb.keys()))
    if not common:
        return 0.0, 0
    ious = [_iou_xyxy(fa[f], fb[f]) for f in common]
    return float(np.median(ious)), len(common)


def resolve_conflicts(per_obj, raw_tracks, dup_iou_thr, log_prefix="[conflict]"):
    """Detect 'two obj_ids end up on the same side'. If their masks overlap a
    lot, they are duplicates (drop the loser); otherwise we flip the loser's
    label to the other side. Returns the (possibly modified) per_obj dict and
    a 'kept' set of obj_ids.
    """
    raw_by_id = {int(t["obj_id"]): t for t in raw_tracks}

    by_side = {"left": [], "right": []}
    for oid, v in per_obj.items():
        if v["handedness"] in by_side:
            by_side[v["handedness"]].append(oid)

    kept = {oid for oid, v in per_obj.items() if v["handedness"] != "unknown"}
    dropped = []
    flipped = []

    for side in ("left", "right"):
        members = list(by_side[side])
        if len(members) <= 1:
            continue
        # Sort losers by total votes ascending
        members.sort(key=lambda o: max(per_obj[o]["votes_left"], per_obj[o]["votes_right"]))
        winner = members[-1]
        for loser in members[:-1]:
            dup_iou, n_common = _track_pair_dup_iou(raw_by_id[winner], raw_by_id[loser])
            other = "right" if side == "left" else "left"
            if dup_iou >= dup_iou_thr and n_common >= 1:
                # Same physical hand -> drop the loser
                kept.discard(loser)
                per_obj[loser]["handedness"] = "duplicate_dropped"
                per_obj[loser]["duplicate_resolution"] = {
                    "winner_obj_id": winner,
                    "dup_iou_median": round(dup_iou, 4),
                    "n_common_frames": n_common,
                }
                dropped.append(loser)
            else:
                # Spatially separated; flip loser to the other side
                if per_obj[loser][f"votes_{other}"] > 0:
                    per_obj[loser]["handedness"] = other
                    per_obj[loser]["duplicate_resolution"] = {
                        "winner_obj_id": winner,
                        "dup_iou_median": round(dup_iou, 4),
                        "n_common_frames": n_common,
                        "flipped_to": other,
                    }
                    flipped.append(loser)
                else:
                    # No evidence for the other side either -> drop
                    kept.discard(loser)
                    per_obj[loser]["handedness"] = "unknown"
                    per_obj[loser]["duplicate_resolution"] = {
                        "winner_obj_id": winner,
                        "dup_iou_median": round(dup_iou, 4),
                        "n_common_frames": n_common,
                        "flipped_to": "unknown",
                    }
                    dropped.append(loser)

    if dropped or flipped:
        print(f"{log_prefix} dropped={dropped} flipped={flipped} "
              f"(dup_iou_thr={dup_iou_thr})", flush=True)
    return per_obj, kept


# --------------------------------------------------------------------------- #
# Dual-prompt helpers (used by _detect_track_sam3_dual_prompt)
# --------------------------------------------------------------------------- #
def _pick_top_track(raw_tracks_side, min_track_frames, log_prefix="[dual-prompt]"):
    """Choose the best raw_track for one side.

    Sort criterion: (num_valid_frames, mean_score). Returns (track, alt_tracks)
    where ``track`` is the top-1 or None if no candidate passes
    ``min_track_frames``, and ``alt_tracks`` is the list of additional strong
    candidates (also above the threshold) -- used only for warning.
    """
    if not raw_tracks_side:
        return None, []

    def _key(tr):
        n = int(tr.get("num_valid_frames", len(tr.get("frames", []))))
        scores = [float(f.get("score", 1.0)) for f in tr.get("frames", [])]
        mean_s = float(np.mean(scores)) if scores else 0.0
        return (n, mean_s)

    sorted_tracks = sorted(raw_tracks_side, key=_key, reverse=True)
    top = sorted_tracks[0]
    top_n = int(top.get("num_valid_frames", len(top.get("frames", []))))
    if top_n < min_track_frames:
        return None, []

    alt = [t for t in sorted_tracks[1:]
           if int(t.get("num_valid_frames", len(t.get("frames", [])))) >= min_track_frames]
    if alt:
        alt_ids = [int(t["obj_id"]) for t in alt]
        print(
            f"{log_prefix} WARN extra strong candidates {alt_ids} ignored "
            f"(top-1 obj_id={int(top['obj_id'])}, n_valid={top_n})",
            flush=True,
        )
    return top, alt


def _track_centroid_dist_median(raw_track_a, raw_track_b):
    """Median Euclidean distance between bbox centroids on common frames.

    Returns (distance_px, n_common). Used as an auxiliary collision check
    that catches cases where the two prompts pick the *same* hand but the
    bboxes happen to drift slightly (low IoU yet near-identical centroid).
    """
    fa = {int(f["frame"]): list(map(float, f["bbox_xyxy"])) for f in raw_track_a["frames"]}
    fb = {int(f["frame"]): list(map(float, f["bbox_xyxy"])) for f in raw_track_b["frames"]}
    common = sorted(set(fa.keys()) & set(fb.keys()))
    if not common:
        return float("inf"), 0
    dists = []
    for f in common:
        ax = 0.5 * (fa[f][0] + fa[f][2])
        ay = 0.5 * (fa[f][1] + fa[f][3])
        bx = 0.5 * (fb[f][0] + fb[f][2])
        by = 0.5 * (fb[f][1] + fb[f][3])
        dists.append(((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5)
    return float(np.median(dists)), len(common)


def _detect_collision(left_track, right_track, params, img_size):
    """Decide whether the two top picks are actually the same physical hand.

    Returns a dict with diagnostic fields and ``is_collision: bool``. If
    either side is None, no collision is possible.
    """
    info = {
        "is_collision": False,
        "n_common_frames": 0,
        "iou_median": 0.0,
        "centroid_dist_median": float("inf"),
        "centroid_dist_thr_px": None,
        "reason": "no_common_frames",
    }
    if left_track is None or right_track is None:
        info["reason"] = "one_side_missing"
        return info

    iou_med, n_common = _track_pair_dup_iou(left_track, right_track)
    info["iou_median"] = round(iou_med, 4)
    info["n_common_frames"] = n_common
    if n_common == 0:
        return info

    W, H = img_size
    diag = float((W ** 2 + H ** 2) ** 0.5)
    centroid_dist_thr = float(params["collision_centroid_frac"]) * diag
    info["centroid_dist_thr_px"] = round(centroid_dist_thr, 2)
    cent_med, _ = _track_centroid_dist_median(left_track, right_track)
    info["centroid_dist_median"] = round(cent_med, 2)

    # High-IoU short-circuit. Pixel-near-identical bboxes on >= K common
    # frames is unambiguous proof that the two prompts locked onto the
    # same physical hand, even if K is too small for the statistical
    # min_common_frames / min_common_frac gates below. Without this,
    # a primary track that's sparse / partially-occluded (e.g. the "real"
    # left hand disappearing mid-sequence) would slip past collision
    # detection because there aren't enough common frames to even
    # evaluate, while the IoU signal is already saying "same hand".
    high_iou_thr = float(params["collision_high_iou_thr"])
    high_iou_min_common = int(params["collision_high_iou_min_common"])
    if iou_med >= high_iou_thr and n_common >= high_iou_min_common:
        info["is_collision"] = True
        info["reason"] = (
            f"high_iou_override(iou={iou_med:.3f}>=thr={high_iou_thr}, "
            f"n_common={n_common}>={high_iou_min_common})"
        )
        return info

    len_l = int(left_track.get("num_valid_frames", len(left_track.get("frames", []))))
    len_r = int(right_track.get("num_valid_frames", len(right_track.get("frames", []))))
    min_common_required = max(
        int(params["collision_min_common_frames"]),
        int(params["collision_min_common_frac"] * min(len_l, len_r)),
    )
    if n_common < min_common_required:
        info["reason"] = (
            f"insufficient_common_frames({n_common} < {min_common_required})"
        )
        return info

    iou_hit = iou_med >= float(params["collision_iou_thr"])
    centroid_hit = cent_med < centroid_dist_thr

    # Require BOTH high IoU and near-identical centroid before declaring a
    # collision. Empirically the two real hands often sit very close in image
    # space (e.g. holding the same object) which gives ``centroid_hit=True``
    # while their masks remain distinct (low IoU). The previous OR criterion
    # would drop one whole side in that case. The high-IoU short-circuit
    # above still catches the genuine "both prompts locked onto the same
    # physical hand" case, even with low common-frame counts.
    if iou_hit and centroid_hit:
        info["is_collision"] = True
        info["reason"] = (
            f"iou>=thr={iou_hit} centroid<thr={centroid_hit}"
        )
    else:
        info["reason"] = (
            f"spatially_separated(iou_hit={iou_hit}, centroid_hit={centroid_hit})"
        )
    return info


def _alt_collides_any(alt_track, opposite_accepted, params, img_size):
    """True if ``alt_track`` collides with ANY opposite-side accepted track.

    Reuses ``_detect_collision`` (IoU + median centroid distance on common
    frames) so the threshold semantics stay identical to the top-vs-top
    collision check. Tracks with no temporal overlap return
    ``is_collision=False`` from ``_detect_collision`` already, so they pose
    no risk.
    """
    for other in opposite_accepted:
        if other is None:
            continue
        info = _detect_collision(alt_track, other, params, img_size)
        if info["is_collision"]:
            return True
    return False


def _try_alt_rescue_after_collision(
    dropped_side, alt_pool, kept_opposite_tracks, params, img_size,
    rescue_meta, verified, log_prefix="[dual-prompt:alt-rescue]",
):
    """When the collision-rescue logic decided to drop one whole side, walk
    that side's alt_tracks (already sorted by ``_pick_top_track``) and promote
    the first one that does NOT collide with the kept opposite-side tracks.

    The rescued track is appended to ``verified`` with
    ``handedness=dropped_side`` and tagged ``alt_role="rescue"``. This lets us
    recover from cases like video 2 where SAM3's "right hand" prompt's top-1
    obj_8 was a duplicate of the left top-1 obj_0 (high_iou_override fired),
    but obj_0/obj_10 (also right-side raw_tracks) cover earlier/later frames
    and don't collide with the kept left track.

    Controlled by env ``HAWOR_COLLISION_ALT_RESCUE`` (default ``"1"``); set
    ``"0"`` to keep the legacy behaviour of dropping the side outright.
    Always writes the outcome under ``rescue_meta["alt_rescue"]`` for
    debuggability.
    """
    enabled = params.get("collision_alt_rescue", True)
    rescue_meta.setdefault("alt_rescue", {
        "enabled": bool(enabled),
        "dropped_side": dropped_side,
        "tried": [],
        "accepted_obj_id": None,
    })
    if not enabled:
        return None
    if not alt_pool:
        rescue_meta["alt_rescue"]["tried"].append(
            {"obj_id": None, "result": "no_alt_candidates"})
        return None

    for cand in alt_pool:
        oid = int(cand["obj_id"])
        if _alt_collides_any(cand, kept_opposite_tracks, params, img_size):
            rescue_meta["alt_rescue"]["tried"].append(
                {"obj_id": oid, "result": "collides_with_opposite"})
            continue
        verified.append(_track_to_cache_entry(
            cand, dropped_side,
            extra={
                "alt_role": "rescue",
                "collision_resolution": {
                    "winner": dropped_side,
                    "method": "alt_rescue_after_collision",
                    "fallback_obj_id": oid,
                },
            },
        ))
        rescue_meta["alt_rescue"]["tried"].append(
            {"obj_id": oid, "result": "accepted"})
        rescue_meta["alt_rescue"]["accepted_obj_id"] = oid
        n_valid = int(cand.get("num_valid_frames", len(cand.get("frames", []))))
        print(
            f"{log_prefix} promoted {dropped_side} alt obj_id={oid} "
            f"({n_valid} valid frames) after collision drop",
            flush=True,
        )
        return cand

    rescue_meta["alt_rescue"]["tried"].append(
        {"obj_id": None, "result": "all_alt_collided"})
    print(
        f"{log_prefix} no non-colliding alt for {dropped_side}; "
        f"side stays dropped",
        flush=True,
    )
    return None


def _track_to_cache_entry(raw_track, handedness, extra=None,
                           top_same_side=None, alt_max_gap=float("inf")):
    """Convert a raw_track (Stage A1 output) into the cache.tracks schema
    consumed by ``_build_full_length_tracks``.

    When ``extra.get("alt_role") == "secondary"`` and ``top_same_side`` is
    provided, each frame additionally carries ``gap_to_top`` -- the absolute
    temporal distance to the nearest top-track frame on the same side. This
    is the "+-N borrow" quality tag: small gaps mean we trust the alt as a
    direct extension of the top track, large gaps mean it's a more
    speculative pickup (different temporal segment, possibly different
    hand instance).

    ``alt_max_gap`` is a hard cutoff: alt frames with ``gap_to_top``
    strictly greater than this value are dropped from the entry. Defaults
    to ``+inf`` (no cutoff), so behavior matches the original implementation
    when not gating.
    """
    is_secondary = bool(extra) and extra.get("alt_role") == "secondary"
    top_frames = None
    if is_secondary and top_same_side is not None:
        tf = sorted({int(f["frame"]) for f in top_same_side.get("frames", [])})
        top_frames = tf if tf else None

    out_frames = []
    for f in raw_track["frames"]:
        frame_entry = {
            "frame": int(f["frame"]),
            "bbox_xyxy": [round(float(v), 2) for v in f["bbox_xyxy"]],
            "score": float(f.get("score", 1.0)),
        }
        if is_secondary:
            t = int(f["frame"])
            if top_frames is None:
                gap = float("inf")
            else:
                gap = float(min(abs(t - tf) for tf in top_frames))
            if gap > alt_max_gap:
                continue
            # JSON cannot serialise inf -> use a sentinel string for that case
            frame_entry["gap_to_top"] = gap if gap != float("inf") else None
        out_frames.append(frame_entry)

    entry = {
        "obj_id": int(raw_track["obj_id"]),
        "handedness": handedness,
        "frames": out_frames,
    }
    if extra:
        entry.update(extra)
    return entry


# --------------------------------------------------------------------------- #
# Cache I/O + subprocess to sam env
# --------------------------------------------------------------------------- #
def _cache_path_for(imgfiles):
    """imgfiles[0] = <seq>/extracted_images/0000.jpg -> <seq>/sam3_lr_cache.json"""
    img_folder = os.path.dirname(imgfiles[0])
    seq_folder = os.path.dirname(img_folder)
    return os.path.join(seq_folder, "sam3_lr_cache.json"), img_folder, seq_folder


def _load_cache(cache_path):
    if not os.path.exists(cache_path):
        return None
    try:
        with open(cache_path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(f"[detect_track] WARN failed to read cache {cache_path}: {e}", flush=True)
        return None


def _run_sam3_subprocess(img_folder, cache_path, params, mode="dual"):
    """Invoke scripts/preproc/sam3_track.py inside the sam env via `conda run`.

    Args:
        mode: "dual" -> pass --text_prompt_left / --text_prompt_right.
              "single" -> pass --text_prompt (legacy YOLO-verifier path).
    """
    sam_env = os.environ.get("HAWOR_SAM_ENV", "sam3")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    script = os.path.join(repo_root, "scripts", "preproc", "sam3_track.py")
    cmd = [
        "conda", "run", "-n", sam_env, "--no-capture-output",
        "python", script,
        "--img_folder", os.path.abspath(img_folder),
        "--out", os.path.abspath(cache_path),
        "--mode", mode,
        "--min_mask_area", str(params["min_mask_area"]),
        "--min_track_frames", str(params["min_track_frames"]),
    ]
    if mode == "dual":
        cmd += [
            "--text_prompt_left", params["sam3_prompt_left"],
            "--text_prompt_right", params["sam3_prompt_right"],
        ]
    else:
        cmd += ["--text_prompt", params["sam3_text_prompt"]]
    if os.environ.get("HAWOR_SAM3_CKPT"):
        cmd += ["--checkpoint", os.environ["HAWOR_SAM3_CKPT"]]
    use_fa3 = os.environ.get("HAWOR_SAM3_USE_FA3")
    if use_fa3 is not None and use_fa3 != "":
        # Forward explicitly so the value survives `conda run` env scrubbing
        # and is visible in the printed command for debugging.
        cmd += ["--use_fa3", use_fa3]
    print(f"[detect_track] spawning sam env: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, cwd=repo_root)


# --------------------------------------------------------------------------- #
# Build full-length tracks dict (matches detect_track_gt schema)
# --------------------------------------------------------------------------- #
def _build_full_length_tracks(cache, num_frames):
    """Cache 'tracks' (sparse, per obj_id) -> {0: [left full-length], 1: [right full-length]}.

    Each entry is a per-frame dict with fields exactly as in detect_track_gt
    (lib/pipeline/tools.py:264-289):
        {'frame': t, 'det': bool, 'det_box': np.ndarray (1,5),
         'det_handedness': np.ndarray (1,)}
    Missing frames carry det=False, det_box=zeros, det_handedness=zeros so
    interpolate_bboxes() in hawor_video.py can fill the [first,last] gap.
    """
    by_side = {"left": [], "right": []}
    for tr in cache.get("tracks", []):
        side = tr.get("handedness")
        if side in ("left", "right"):
            by_side[side].append(tr)

    side_to_frame_map = {"left": {}, "right": {}}
    for side, tracks in by_side.items():
        for tr in tracks:
            for fr in tr["frames"]:
                t = int(fr["frame"])
                bbox = list(map(float, fr["bbox_xyxy"]))
                score = float(fr.get("score", 1.0))
                # Prefer the entry from the higher-vote track if collisions occur
                # (which can happen if duplicate_dropped wasn't applied for some reason).
                if t in side_to_frame_map[side]:
                    if score < side_to_frame_map[side][t][1]:
                        continue
                side_to_frame_map[side][t] = (bbox, score)

    out = {}
    side_to_id = {"left": 5000, "right": 10000}
    side_to_cls = {"left": 0.0, "right": 1.0}
    for side, frame_map in side_to_frame_map.items():
        track_id = side_to_id[side]
        cls_val = side_to_cls[side]
        track_list = []
        for t in range(num_frames):
            subj = {"frame": int(t)}
            if t in frame_map:
                bbox, score = frame_map[t]
                box5 = np.array([[bbox[0], bbox[1], bbox[2], bbox[3], score]], dtype=np.float32)
                subj["det"] = True
                subj["det_box"] = box5
                subj["det_handedness"] = np.array([cls_val], dtype=np.float32)
            else:
                subj["det"] = False
                subj["det_box"] = np.zeros((1, 5), dtype=np.float32)
                subj["det_handedness"] = np.zeros((1,), dtype=np.float32)
            track_list.append(subj)
        out[track_id] = track_list

    # Always emit both sides, even if empty -- keeps downstream `tid` iteration stable.
    for side in ("left", "right"):
        if side_to_id[side] not in out:
            out[side_to_id[side]] = [
                {
                    "frame": int(t),
                    "det": False,
                    "det_box": np.zeros((1, 5), dtype=np.float32),
                    "det_handedness": np.zeros((1,), dtype=np.float32),
                }
                for t in range(num_frames)
            ]
    return out


# --------------------------------------------------------------------------- #
# Main entry: detect_track (signature preserved for upstream callers)
# --------------------------------------------------------------------------- #
def detect_track(imgfiles, thresh=0.5):
    """Build per-hand tracks for the given video frames.

    Detector path is selected by ``HAWOR_DETECTOR`` env var:

    - ``sam3_dual`` (default): two SAM 3.1 passes with separate "left hand"
      and "right hand" prompts; handedness comes from the prompt directly.
      YOLO is only invoked as a rescue when the two prompts collide on the
      same physical hand (rare).
    - ``sam3``: legacy single-prompt SAM 3.1 followed by a full WiLoR-YOLO
      handedness vote on every obj_id. Kept for benchmarking / regression.
    - ``yolo``: original WiLoR-YOLO track-based detector (no SAM 3.1).
    """
    detector = os.environ.get("HAWOR_DETECTOR", "sam3_dual").lower()
    if detector == "yolo":
        return _detect_track_yolo_only(imgfiles, thresh=thresh)
    if detector == "sam3":
        return _detect_track_sam3(imgfiles, thresh=thresh)
    if detector not in ("sam3_dual", ""):
        print(
            f"[detect_track] WARN unknown HAWOR_DETECTOR={detector!r}; "
            f"falling back to sam3_dual.",
            flush=True,
        )
    return _detect_track_sam3_dual_prompt(imgfiles, thresh=thresh)


def _detect_track_sam3_dual_prompt(imgfiles, thresh=0.5):
    """Default path (HAWOR_DETECTOR=sam3_dual).

    Stage A1: run SAM 3.1 twice with prompts ``params['sam3_prompt_left']`` and
    ``params['sam3_prompt_right']``. Each pass produces a list of
    ``raw_tracks`` in the cache (``raw_tracks_left`` / ``raw_tracks_right``).

    Stage A2: per-side top-1 selection -> collision detection -> YOLO rescue
    (only on the two conflicting obj_ids). The result is materialized into the
    same ``cache["tracks"]`` schema consumed by ``_build_full_length_tracks``,
    so the downstream pipeline is fully unchanged.
    """
    params = _resolve_sam3_params()
    cache_path, img_folder, _ = _cache_path_for(imgfiles)
    num_frames = len(imgfiles)

    cache = _load_cache(cache_path)
    a1_mode = (cache or {}).get("meta", {}).get("a1_mode")
    have_dual_raw = (
        cache is not None
        and "raw_tracks_left" in cache
        and "raw_tracks_right" in cache
    )

    # --- Stage A1: dual-prompt SAM3 (re-run if cache is missing or in legacy single-prompt layout)
    if not have_dual_raw:
        if cache is not None and a1_mode == "single":
            print(
                f"[detect_track] cache {cache_path} is in legacy single-prompt "
                f"layout; re-running SAM 3.1 in dual-prompt mode.",
                flush=True,
            )
        if os.environ.get("HAWOR_SKIP_AUTO_SAM3", "0") == "1":
            raise RuntimeError(
                f"[detect_track] {cache_path} missing raw_tracks_left/right and "
                f"HAWOR_SKIP_AUTO_SAM3=1; please run "
                f"`scripts/preproc/sam3_track.py --mode dual ...` in the sam env first."
            )
        _run_sam3_subprocess(img_folder, cache_path, params, mode="dual")
        cache = _load_cache(cache_path)
        if cache is None or "raw_tracks_left" not in cache or "raw_tracks_right" not in cache:
            raise RuntimeError(
                f"[detect_track] sam3_track.py --mode dual finished but "
                f"{cache_path} still lacks raw_tracks_left/right; check sam env logs."
            )

    # --- Stage A2: dual-prompt handedness resolution ---
    needs_a2 = (
        "tracks" not in cache
        or cache.get("meta", {})
                 .get("stage_status", {})
                 .get("a2_dual_resolve") in (None, "stale")
    )

    if needs_a2:
        img_size = tuple(cache.get("meta", {}).get("img_size", [0, 0])) or (0, 0)
        if img_size == (0, 0):
            import cv2 as _cv2  # local import; cv2 already imported above
            _img0 = _cv2.imread(imgfiles[0])
            if _img0 is None:
                raise RuntimeError(
                    f"[detect_track] could not read first frame {imgfiles[0]} "
                    f"to determine image size."
                )
            img_size = (int(_img0.shape[1]), int(_img0.shape[0]))

        raw_left = cache.get("raw_tracks_left", [])
        raw_right = cache.get("raw_tracks_right", [])
        top_l, alt_l = _pick_top_track(raw_left, params["min_track_frames"],
                                        log_prefix="[dual-prompt:left]")
        top_r, alt_r = _pick_top_track(raw_right, params["min_track_frames"],
                                        log_prefix="[dual-prompt:right]")

        collision_info = _detect_collision(top_l, top_r, params, img_size)
        rescue_meta = {
            "is_collision": collision_info["is_collision"],
            "iou_median": collision_info["iou_median"],
            "centroid_dist_median": collision_info["centroid_dist_median"],
            "centroid_dist_thr_px": collision_info["centroid_dist_thr_px"],
            "n_common_frames": collision_info["n_common_frames"],
            "reason": collision_info["reason"],
            "top_left_obj_id": int(top_l["obj_id"]) if top_l else None,
            "top_right_obj_id": int(top_r["obj_id"]) if top_r else None,
            "yolo_rescue": False,
        }

        verified = []

        if top_l is None and top_r is None:
            print(
                "[dual-prompt] WARN both prompts returned no track passing "
                f"min_track_frames={params['min_track_frames']}; "
                "downstream will see no hands.",
                flush=True,
            )
        elif collision_info["is_collision"]:
            # The two prompts locked onto the same physical hand. Invoke YOLO
            # *only* on those two obj_ids to decide who wins.
            print(
                f"[dual-prompt] WARN collision detected: "
                f"left_obj={int(top_l['obj_id'])} right_obj={int(top_r['obj_id'])} "
                f"iou_median={collision_info['iou_median']} "
                f"centroid_dist_median={collision_info['centroid_dist_median']}px "
                f"(reason={collision_info['reason']}); "
                f"running YOLO rescue.",
                flush=True,
            )
            rescue_meta["yolo_rescue"] = True
            # Build a minimal raw_tracks list with disambiguated obj_ids so the
            # YOLO verifier votes on each side independently. We tag them with
            # a synthetic offset to avoid colliding with each other when they
            # happen to share obj_id space (left/right come from independent
            # SAM3 sessions).
            l_oid = 100000 + int(top_l["obj_id"])
            r_oid = 200000 + int(top_r["obj_id"])
            l_aliased = dict(top_l, obj_id=l_oid)
            r_aliased = dict(top_r, obj_id=r_oid)
            per_obj = yolo_handedness_verify(
                [l_aliased, r_aliased], imgfiles, params,
                log_prefix="[dual-prompt:rescue]",
            )
            l_hand = per_obj.get(l_oid, {}).get("handedness", "unknown")
            r_hand = per_obj.get(r_oid, {}).get("handedness", "unknown")
            rescue_meta["yolo_vote_left"] = {
                "obj_id": int(top_l["obj_id"]),
                "votes_left": int(per_obj.get(l_oid, {}).get("votes_left", 0)),
                "votes_right": int(per_obj.get(l_oid, {}).get("votes_right", 0)),
                "yolo_handedness": l_hand,
            }
            rescue_meta["yolo_vote_right"] = {
                "obj_id": int(top_r["obj_id"]),
                "votes_left": int(per_obj.get(r_oid, {}).get("votes_left", 0)),
                "votes_right": int(per_obj.get(r_oid, {}).get("votes_right", 0)),
                "yolo_handedness": r_hand,
            }

            # Disambiguate by YOLO votes: prefer the obj that YOLO voted with
            # more confidence for *some* side, then assign each side to the
            # obj YOLO labeled most consistently with that side. If YOLO
            # cannot decide (both unknown or both same side without margin),
            # fall back to dropping the lower-scoring obj.
            l_votes_l = int(per_obj.get(l_oid, {}).get("votes_left", 0))
            l_votes_r = int(per_obj.get(l_oid, {}).get("votes_right", 0))
            r_votes_l = int(per_obj.get(r_oid, {}).get("votes_left", 0))
            r_votes_r = int(per_obj.get(r_oid, {}).get("votes_right", 0))

            # Choose assignment maximizing (votes for assigned side) sum.
            opt_keep_prompt = (l_votes_l) + (r_votes_r)
            opt_swap = (l_votes_r) + (r_votes_l)

            if max(opt_keep_prompt, opt_swap) == 0:
                # YOLO had nothing to say -> keep the higher-scoring obj as
                # the prompt-side it was sampled from, drop the other.
                def _score(tr):
                    return int(tr.get("num_valid_frames", len(tr.get("frames", []))))
                if _score(top_l) >= _score(top_r):
                    verified.append(_track_to_cache_entry(
                        top_l, "left",
                        extra={"collision_resolution": {
                            "winner": "left",
                            "method": "score_fallback",
                            "yolo_vote": rescue_meta["yolo_vote_left"],
                        }},
                    ))
                    rescue_meta["collision_resolution"] = (
                        "kept left (score fallback); dropped right"
                    )
                    _try_alt_rescue_after_collision(
                        dropped_side="right",
                        alt_pool=alt_r,
                        kept_opposite_tracks=[top_l],
                        params=params, img_size=img_size,
                        rescue_meta=rescue_meta, verified=verified,
                    )
                else:
                    verified.append(_track_to_cache_entry(
                        top_r, "right",
                        extra={"collision_resolution": {
                            "winner": "right",
                            "method": "score_fallback",
                            "yolo_vote": rescue_meta["yolo_vote_right"],
                        }},
                    ))
                    rescue_meta["collision_resolution"] = (
                        "kept right (score fallback); dropped left"
                    )
                    _try_alt_rescue_after_collision(
                        dropped_side="left",
                        alt_pool=alt_l,
                        kept_opposite_tracks=[top_r],
                        params=params, img_size=img_size,
                        rescue_meta=rescue_meta, verified=verified,
                    )
            elif opt_keep_prompt >= opt_swap:
                # Prompt-side assignment wins. But the two obj might both
                # collapse to the same physical hand, so we keep both only if
                # YOLO supports them on *different* sides; otherwise drop the
                # weaker one.
                if l_votes_l > 0 and r_votes_r > 0:
                    verified.append(_track_to_cache_entry(
                        top_l, "left",
                        extra={"collision_resolution": {
                            "winner": "kept_left_prompt",
                            "method": "yolo_keep_prompt",
                            "yolo_vote": rescue_meta["yolo_vote_left"],
                        }},
                    ))
                    verified.append(_track_to_cache_entry(
                        top_r, "right",
                        extra={"collision_resolution": {
                            "winner": "kept_right_prompt",
                            "method": "yolo_keep_prompt",
                            "yolo_vote": rescue_meta["yolo_vote_right"],
                        }},
                    ))
                    rescue_meta["collision_resolution"] = (
                        "kept both as left/right per YOLO (prompt assignment)"
                    )
                else:
                    keep_side = "left" if l_votes_l >= r_votes_r else "right"
                    keep_tr = top_l if keep_side == "left" else top_r
                    keep_vote = (rescue_meta["yolo_vote_left"] if keep_side == "left"
                                 else rescue_meta["yolo_vote_right"])
                    verified.append(_track_to_cache_entry(
                        keep_tr, keep_side,
                        extra={"collision_resolution": {
                            "winner": keep_side,
                            "method": "yolo_keep_prompt_single",
                            "yolo_vote": keep_vote,
                        }},
                    ))
                    rescue_meta["collision_resolution"] = (
                        f"kept only {keep_side} per YOLO (prompt assignment "
                        f"with the other side unsupported)"
                    )
                    dropped_side = "right" if keep_side == "left" else "left"
                    _try_alt_rescue_after_collision(
                        dropped_side=dropped_side,
                        alt_pool=alt_r if dropped_side == "right" else alt_l,
                        kept_opposite_tracks=[keep_tr],
                        params=params, img_size=img_size,
                        rescue_meta=rescue_meta, verified=verified,
                    )
            else:
                # Swap wins: the obj from the LEFT prompt is actually the right
                # hand, and vice versa. This is the "SAM3 mislabeled" case.
                if l_votes_r > 0 and r_votes_l > 0:
                    verified.append(_track_to_cache_entry(
                        top_l, "right",
                        extra={"collision_resolution": {
                            "winner": "swap_left_to_right",
                            "method": "yolo_swap",
                            "yolo_vote": rescue_meta["yolo_vote_left"],
                        }},
                    ))
                    verified.append(_track_to_cache_entry(
                        top_r, "left",
                        extra={"collision_resolution": {
                            "winner": "swap_right_to_left",
                            "method": "yolo_swap",
                            "yolo_vote": rescue_meta["yolo_vote_right"],
                        }},
                    ))
                    rescue_meta["collision_resolution"] = (
                        "swapped per YOLO (SAM3 left/right mislabeled)"
                    )
                else:
                    keep_side = "right" if l_votes_r >= r_votes_l else "left"
                    if keep_side == "right":
                        keep_tr = top_l
                        keep_vote = rescue_meta["yolo_vote_left"]
                    else:
                        keep_tr = top_r
                        keep_vote = rescue_meta["yolo_vote_right"]
                    verified.append(_track_to_cache_entry(
                        keep_tr, keep_side,
                        extra={"collision_resolution": {
                            "winner": keep_side,
                            "method": "yolo_swap_single",
                            "yolo_vote": keep_vote,
                        }},
                    ))
                    rescue_meta["collision_resolution"] = (
                        f"kept only {keep_side} per YOLO (swap with the other "
                        f"side unsupported)"
                    )
                    dropped_side = "left" if keep_side == "right" else "right"
                    _try_alt_rescue_after_collision(
                        dropped_side=dropped_side,
                        alt_pool=alt_l if dropped_side == "left" else alt_r,
                        kept_opposite_tracks=[keep_tr],
                        params=params, img_size=img_size,
                        rescue_meta=rescue_meta, verified=verified,
                    )
        else:
            # --- 1. Always emit the top-1 track for each side ---
            if top_l is not None:
                verified.append(_track_to_cache_entry(
                    top_l, "left", extra={"alt_role": "top"}))
            else:
                print(
                    "[dual-prompt] WARN left prompt returned no qualifying "
                    "track; downstream left-hand idx will be empty.",
                    flush=True,
                )
            if top_r is not None:
                verified.append(_track_to_cache_entry(
                    top_r, "right", extra={"alt_role": "top"}))
            else:
                print(
                    "[dual-prompt] WARN right prompt returned no qualifying "
                    "track; downstream right-hand idx will be empty.",
                    flush=True,
                )

            # --- 2. Accept secondary alt tracks (collision-guarded) ---
            try:
                alt_max_gap = float(
                    os.environ.get("HAWOR_ALT_MAX_GAP", "inf")
                )
            except ValueError:
                alt_max_gap = float("inf")
            accepted_left_tracks = [t for t in (top_l,) if t is not None]
            accepted_right_tracks = [t for t in (top_r,) if t is not None]
            alt_accept_log = {
                "left_accepted": [], "left_rejected": [],
                "right_accepted": [], "right_rejected": [],
            }

            def _accept_alts(alts, side, top_same_side,
                             opposite_accepted, same_side_accept_pool):
                side_log_accepted = alt_accept_log[f"{side}_accepted"]
                side_log_rejected = alt_accept_log[f"{side}_rejected"]
                for alt in alts:
                    if _alt_collides_any(alt, opposite_accepted, params, img_size):
                        side_log_rejected.append({
                            "obj_id": int(alt["obj_id"]),
                            "reason": "collision_with_opposite",
                        })
                        continue
                    entry = _track_to_cache_entry(
                        alt, side,
                        extra={"alt_role": "secondary"},
                        top_same_side=top_same_side,
                        alt_max_gap=alt_max_gap,
                    )
                    if not entry["frames"]:
                        side_log_rejected.append({
                            "obj_id": int(alt["obj_id"]),
                            "reason": f"all_frames_gap_gt_{alt_max_gap}",
                        })
                        continue
                    verified.append(entry)
                    same_side_accept_pool.append(alt)
                    side_log_accepted.append({
                        "obj_id": int(alt["obj_id"]),
                        "n_kept": len(entry["frames"]),
                        "n_total": len(alt["frames"]),
                    })

            _accept_alts(
                alt_l, "left",
                top_same_side=top_l,
                opposite_accepted=accepted_right_tracks,
                same_side_accept_pool=accepted_left_tracks,
            )
            _accept_alts(
                alt_r, "right",
                top_same_side=top_r,
                opposite_accepted=accepted_left_tracks,
                same_side_accept_pool=accepted_right_tracks,
            )

            rescue_meta["alt_tracks"] = alt_accept_log
            rescue_meta["alt_max_gap"] = (
                alt_max_gap if alt_max_gap != float("inf") else None
            )
            n_alt_left = len(alt_accept_log["left_accepted"])
            n_alt_right = len(alt_accept_log["right_accepted"])
            if n_alt_left or n_alt_right:
                print(
                    f"[dual-prompt] kept secondary alt tracks: "
                    f"left={n_alt_left} right={n_alt_right} "
                    f"(HAWOR_ALT_MAX_GAP="
                    f"{'inf' if alt_max_gap == float('inf') else alt_max_gap})",
                    flush=True,
                )

        # --- Stage A3: WiLoR YOLO bbox tightening ---
        tighten_status = "skipped"
        if params["tighten_with_yolo"] and verified:
            tighten_summary = _tighten_track_bboxes_with_yolo(
                verified, imgfiles, params,
                log_prefix="[dual-prompt:tighten]",
            )
            rescue_meta["tighten"] = tighten_summary
            tighten_status = "done"

        cache["tracks"] = verified
        cache.setdefault("meta", {})["created_at_a2"] = datetime.now().isoformat(
            timespec="seconds"
        )
        cache["meta"]["verifier"] = "sam3_dual_prompt"
        cache["meta"].setdefault("params", {}).update({
            "sam3_prompt_left": params["sam3_prompt_left"],
            "sam3_prompt_right": params["sam3_prompt_right"],
            "collision_iou_thr": params["collision_iou_thr"],
            "collision_centroid_frac": params["collision_centroid_frac"],
            "collision_min_common_frac": params["collision_min_common_frac"],
            "collision_min_common_frames": params["collision_min_common_frames"],
            "collision_high_iou_thr": params["collision_high_iou_thr"],
            "collision_high_iou_min_common": params["collision_high_iou_min_common"],
            "collision_alt_rescue": params["collision_alt_rescue"],
            "tighten_with_yolo": params["tighten_with_yolo"],
            "tighten_yolo_conf": params["tighten_yolo_conf"],
            "tighten_containment_thr": params["tighten_containment_thr"],
            "tighten_max_interp_gap": params["tighten_max_interp_gap"],
        })
        cache["meta"]["dual_prompt"] = rescue_meta
        cache["meta"].setdefault("stage_status", {})["a2_dual_resolve"] = "done"
        cache["meta"]["stage_status"]["a3_tighten_yolo"] = tighten_status
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=1)
        print(
            f"[detect_track] wrote {len(verified)} verified tracks "
            f"(dual-prompt mode, tighten={tighten_status}) -> {cache_path}",
            flush=True,
        )

    tracks = _build_full_length_tracks(cache, num_frames)
    boxes_ = np.array([], dtype=object)
    tracks_obj = np.array(tracks, dtype=object)
    return boxes_, tracks_obj


def _detect_track_sam3(imgfiles, thresh=0.5):
    """Legacy single-prompt SAM3 + YOLO-verifier path.

    Kept available behind ``HAWOR_DETECTOR=sam3`` for backward-compat /
    benchmarking. The new default is ``_detect_track_sam3_dual_prompt``.
    """
    params = _resolve_sam3_params()
    cache_path, img_folder, _ = _cache_path_for(imgfiles)
    num_frames = len(imgfiles)

    cache = _load_cache(cache_path)
    a1_mode = (cache or {}).get("meta", {}).get("a1_mode")
    have_single_raw = cache is not None and "raw_tracks" in cache

    # --- Stage A1: SAM3 raw_tracks ---
    if not have_single_raw:
        if cache is not None and a1_mode == "dual":
            print(
                f"[detect_track] cache {cache_path} is in dual-prompt layout "
                f"but HAWOR_DETECTOR=sam3 requested single-prompt; re-running "
                f"SAM 3.1 in single-prompt mode.",
                flush=True,
            )
        if os.environ.get("HAWOR_SKIP_AUTO_SAM3", "0") == "1":
            raise RuntimeError(
                f"[detect_track] {cache_path} missing raw_tracks and "
                f"HAWOR_SKIP_AUTO_SAM3=1; please run "
                f"`scripts/preproc/sam3_track.py --mode single` in the sam env first."
            )
        _run_sam3_subprocess(img_folder, cache_path, params, mode="single")
        cache = _load_cache(cache_path)
        if cache is None or "raw_tracks" not in cache:
            raise RuntimeError(
                f"[detect_track] sam3_track.py finished but {cache_path} "
                f"still has no raw_tracks; check sam env logs."
            )

    # --- Stage A2: YOLO handedness verifier + conflict resolution ---
    if "tracks" not in cache or cache.get("meta", {}).get(
        "stage_status", {}
    ).get("a2_yolo_verify") in (None, "stale"):
        per_obj = yolo_handedness_verify(cache["raw_tracks"], imgfiles, params)
        per_obj, kept = resolve_conflicts(
            per_obj, cache["raw_tracks"], params["duplicate_track_iou_thr"]
        )

        # Build cache.tracks: keep only obj_ids with a final left/right label.
        raw_by_id = {int(t["obj_id"]): t for t in cache["raw_tracks"]}
        verified = []
        for oid in sorted(kept):
            if per_obj[oid]["handedness"] not in ("left", "right"):
                continue
            tr = raw_by_id[oid]
            verified.append({
                "obj_id": int(oid),
                "handedness": per_obj[oid]["handedness"],
                "votes_left": int(per_obj[oid]["votes_left"]),
                "votes_right": int(per_obj[oid]["votes_right"]),
                "vote_samples": int(per_obj[oid]["samples_taken"]),
                "duplicate_resolution": per_obj[oid].get("duplicate_resolution"),
                "frames": [
                    {
                        "frame": int(f["frame"]),
                        "bbox_xyxy": [round(float(v), 2) for v in f["bbox_xyxy"]],
                        "score": float(f.get("score", 1.0)),
                    }
                    for f in tr["frames"]
                ],
            })

        # --- Stage A3 (opt-in for legacy single-prompt): YOLO tightening ---
        # The default for `tighten_with_yolo` is True in _SAM3_DEFAULTS, but
        # for the legacy path we only enable it when HAWOR_TIGHTEN_WITH_YOLO
        # is explicitly set to a truthy value, to keep the legacy regression
        # baseline unchanged.
        legacy_tighten_env = os.environ.get("HAWOR_TIGHTEN_WITH_YOLO")
        legacy_tighten_enabled = (
            legacy_tighten_env is not None
            and _env_bool(legacy_tighten_env, False)
        )
        tighten_status = "skipped"
        tighten_summary = None
        if legacy_tighten_enabled and verified:
            tighten_summary = _tighten_track_bboxes_with_yolo(
                verified, imgfiles, params,
                log_prefix="[sam3-legacy:tighten]",
            )
            tighten_status = "done"

        cache["tracks"] = verified
        cache.setdefault("meta", {})["created_at_a2"] = datetime.now().isoformat(
            timespec="seconds"
        )
        cache["meta"]["verifier"] = f"wilor_yolo:{params['detector_pt_path']}"
        cache["meta"].setdefault("params", {}).update({
            "verifier_sample_n": params["verifier_sample_n"],
            "verifier_yolo_conf": params["verifier_yolo_conf"],
            "min_confident_votes": params["min_confident_votes"],
            "sam3_yolo_match_iou_thr": params["sam3_yolo_match_iou_thr"],
            "duplicate_track_iou_thr": params["duplicate_track_iou_thr"],
        })
        if legacy_tighten_enabled:
            cache["meta"]["params"].update({
                "tighten_with_yolo": True,
                "tighten_yolo_conf": params["tighten_yolo_conf"],
                "tighten_containment_thr": params["tighten_containment_thr"],
                "tighten_max_interp_gap": params["tighten_max_interp_gap"],
            })
            if tighten_summary is not None:
                cache["meta"]["tighten"] = tighten_summary
        cache["meta"].setdefault("stage_status", {})["a2_yolo_verify"] = "done"
        cache["meta"]["stage_status"]["a3_tighten_yolo"] = tighten_status
        with open(cache_path, "w") as f:
            json.dump(cache, f, indent=1)
        print(
            f"[detect_track] wrote {len(verified)} verified tracks "
            f"(legacy single-prompt, tighten={tighten_status}) -> {cache_path}",
            flush=True,
        )

    # --- Build full-length tracks dict for the rest of the pipeline ---
    tracks = _build_full_length_tracks(cache, num_frames)

    # boxes_ is kept for backward-compat; stage-A1 path doesn't populate it,
    # since downstream (hawor_video.py) only uses `tracks`.
    boxes_ = np.array([], dtype=object)
    tracks_obj = np.array(tracks, dtype=object)
    return boxes_, tracks_obj


# --------------------------------------------------------------------------- #
# Original YOLO-as-detector path, preserved as fallback (HAWOR_DETECTOR=yolo)
# --------------------------------------------------------------------------- #
def _detect_track_yolo_only(imgfiles, thresh=0.5):
    hand_det_model = YOLO('./weights/external/detector.pt')

    boxes_ = []
    tracks = {}
    for t, imgpath in enumerate(tqdm(imgfiles)):
        img_cv2 = cv2.imread(imgpath)

        with torch.no_grad():
            with autocast():
                results = hand_det_model.track(img_cv2, conf=thresh, persist=True, verbose=False)

                boxes = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                handedness = results[0].boxes.cls.cpu().numpy()
                if not results[0].boxes.id is None:
                    track_id = results[0].boxes.id.cpu().numpy()
                else:
                    track_id = [-1] * len(boxes)

                boxes = np.hstack([boxes, confs[:, None]])
                find_right = False
                find_left = False
                for idx, box in enumerate(boxes):
                    if track_id[idx] == -1:
                        if handedness[[idx]] > 0:
                            id = int(10000)
                        else:
                            id = int(5000)
                    else:
                        id = track_id[idx]
                    subj = dict()
                    subj['frame'] = t
                    subj['det'] = True
                    subj['det_box'] = boxes[[idx]]
                    subj['det_handedness'] = handedness[[idx]]


                    if (not find_right and handedness[[idx]] > 0) or (not find_left and handedness[[idx]]==0):
                        if id in tracks:
                            tracks[id].append(subj)
                        else:
                            tracks[id] = [subj]

                        if handedness[[idx]] > 0:
                            find_right = True
                        elif handedness[[idx]] == 0:
                            find_left = True
    tracks = np.array(tracks, dtype=object)
    boxes_ = np.array(boxes_, dtype=object)

    return boxes_, tracks


def parse_chunks(frame, boxes, min_len=16):
    """ If a track disappear in the middle, 
     we separate it to different segments to estimate the HPS independently. 
     If a segment is less than 16 frames, we get rid of it for now. 
     """
    frame_chunks = []
    boxes_chunks = []
    step = frame[1:] - frame[:-1]
    step = np.concatenate([[0], step])
    breaks = np.where(step != 1)[0]

    start = 0
    for bk in breaks:
        f_chunk = frame[start:bk]
        b_chunk = boxes[start:bk]
        start = bk
        if len(f_chunk)>=min_len:
            frame_chunks.append(f_chunk)
            boxes_chunks.append(b_chunk)

        if bk==breaks[-1]:  # last chunk
            f_chunk = frame[bk:]
            b_chunk = boxes[bk:]
            if len(f_chunk)>=min_len:
                frame_chunks.append(f_chunk)
                boxes_chunks.append(b_chunk)

    return frame_chunks, boxes_chunks

def parse_chunks_hand(frame, boxes, handedness, min_len=16):
    """ If a track disappear in the middle, 
     we separate it to different segments to estimate the HPS independently. 
     If a segment is less than 16 frames, we get rid of it for now. 
     """
    frame_chunks = []
    boxes_chunks = []
    handedness_chunks = []
    step = frame[1:] - frame[:-1]
    step = np.concatenate([[0], step])
    breaks = np.where(step != 1)[0]

    start = 0
    for bk in breaks:
        f_chunk = frame[start:bk]
        b_chunk = boxes[start:bk]
        handedness_chunk = handedness[start:bk]
        start = bk
        if len(f_chunk)>=min_len:
            frame_chunks.append(f_chunk)
            boxes_chunks.append(b_chunk)
            handedness_chunks.append(handedness_chunk)

        if bk==breaks[-1]:  # last chunk
            f_chunk = frame[bk:]
            b_chunk = boxes[bk:]
            handedness_chunk = handedness[bk:]
            if len(f_chunk)>=min_len:
                frame_chunks.append(f_chunk)
                boxes_chunks.append(b_chunk)
                handedness_chunks.append(handedness_chunk)

    return frame_chunks, boxes_chunks, handedness_chunks

def parse_chunks_hand_frame(frame):
    """ If a track disappear in the middle, 
     we separate it to different segments to estimate the HPS independently. 
     If a segment is less than 16 frames, we get rid of it for now. 
     """
    frame_chunks = []
    step = frame[1:] - frame[:-1]
    step = np.concatenate([[0], step])
    breaks = np.where(step != 1)[0]

    start = 0
    for bk in breaks:
        f_chunk = frame[start:bk]
        start = bk
        if len(f_chunk) > 0:
            frame_chunks.append(f_chunk)

        if bk==breaks[-1]:  # last chunk
            f_chunk = frame[bk:]
            if len(f_chunk) > 0:
                frame_chunks.append(f_chunk)

    return frame_chunks

def detect_track_gt(imgfiles, out_path, thresh=0.5, min_size=None, 
                         device='cuda', save_vos=True, video_root=None, video=None, img_focal=None, K_matrix=None, test_video=False, 
                         dataset_type='hot3d', fix_shapedirs=True):
    # load GT mano
    gt_pth = os.path.join(os.path.dirname(out_path), 'anno.pth')
    datasets = joblib.load(gt_pth)
    world_rot = torch.stack([datasets['rot_l'], datasets['rot_r']])
    mano_valid = torch.any(world_rot != 0, dim=-1).numpy()
    world_trans = torch.stack([datasets['trans_l'], datasets['trans_r']])
    world_hand_pose = torch.stack([datasets['pose_l'], datasets['pose_r']])
    world_betas = torch.stack([datasets['betas_l'], datasets['betas_r']])

    # get joints
    gt_trans_l = world_trans[0:1]
    gt_rot_l = world_rot[0:1]
    gt_pose_l = world_hand_pose[0:1]
    gt_betas_l = world_betas[0:1]
    gt_trans_r = world_trans[1:2]
    gt_rot_r = world_rot[1:2]
    gt_pose_r = world_hand_pose[1:2]
    gt_betas_r = world_betas[1:2]

    target_glob_l = run_mano_left(gt_trans_l, gt_rot_l, gt_pose_l, betas=gt_betas_l, fix_shapedirs=fix_shapedirs)
    target_glob_r = run_mano(gt_trans_r, gt_rot_r, gt_pose_r, betas=gt_betas_r)
    world_joints = torch.stack((target_glob_l['joints'][0], target_glob_r['joints'][0]), dim=0).cpu() # B, T, 21, 3 

    R_w2c_gt, t_w2c_gt, _, _ = load_gt_cam(video_root, video, dataset_type=dataset_type)

    cam_j3d = torch.einsum("tij,btnj->btni", R_w2c_gt, world_joints) + t_w2c_gt[None, :, None, :]
    img_cv2 = cv2.imread(imgfiles[0])
    H, W, _ = img_cv2.shape
    img_center = [img_cv2.shape[0] / 2, img_cv2.shape[1] / 2]
    if not K_matrix is None:
        K = torch.from_numpy(K_matrix).float()
    else:
        K = torch.tensor(
            [
                [img_focal, 0, img_center[1]],
                [0, img_focal, img_center[0]],
                [0, 0, 1]
            ]
        )
    cam_j2d = cam_to_img(cam_j3d, K) # max value is H or W (B, T, 21, 2)
    x_coords = cam_j2d[..., 0]
    y_coords = cam_j2d[..., 1]
    
    valid_x = (x_coords >= 0) & (x_coords < W)
    valid_y = (y_coords >= 0) & (y_coords < H)
    valid = valid_x & valid_y
    valid_j2d = torch.sum(valid, axis=-1) >= 2 # (B,T)
    valid_j2d = valid_j2d & mano_valid

    # Run
    boxes_ = []
    handedness_ = []
    for t, imgpath in enumerate(tqdm(imgfiles)):
        with torch.no_grad():
            with autocast():
                # use GT
                boxes = []
                confs = []
                handedness = []
                if valid_j2d[0, t]: # has left hand
                    det_w = x_coords[0, t].max() - x_coords[0, t].min()
                    det_h = y_coords[0, t].max() - y_coords[0, t].min()
                    xmin = max(0, x_coords[0, t].min()-0.2*det_w)
                    ymin = max(0, y_coords[0, t].min()-0.2*det_h)
                    xmax = min(W, x_coords[0, t].max()+0.2*det_w)
                    ymax = min(H, y_coords[0, t].max()+0.2*det_h)
                    boxes.append([xmin, ymin, xmax, ymax])
                    confs.append(1)
                    handedness.append(0)
                if valid_j2d[1, t]: # has right hand
                    det_w = x_coords[1, t].max() - x_coords[1, t].min()
                    det_h = y_coords[1, t].max() - y_coords[1, t].min()
                    xmin = max(0, x_coords[1, t].min()-0.2*det_w)
                    ymin = max(0, y_coords[1, t].min()-0.2*det_h)
                    xmax = min(W, x_coords[1, t].max()+0.2*det_w)
                    ymax = min(H, y_coords[1, t].max()+0.2*det_h)
                    boxes.append([xmin, ymin, xmax, ymax])
                    confs.append(1)
                    handedness.append(1)
                if len(boxes):
                    boxes = np.array(boxes)
                    confs = np.array(confs)
                    handedness = np.array(handedness)
                else:
                    boxes = np.zeros((0,4))
                    confs = np.zeros((0,))
                    handedness = np.zeros((0,))
                boxes = np.hstack([boxes, confs[:, None]])

        boxes_.append(boxes)
        handedness_.append(handedness)

    ### --- Adapt tracks data structure ---
    tracks = {}
    for frame in range(len(boxes_)):         
        handedness = handedness_[frame]
        boxes = boxes_[frame]
        for idx in [0, 1]:  
            subj = {}
            sub_index = np.where(handedness == idx)[0][0] if np.any(handedness == idx) else None
            # add fields
            subj['frame'] = frame 
            if sub_index is None:
                subj['det'] = False
                subj['det_box'] = np.zeros([1, 5])
                subj['det_handedness'] = np.zeros([1,])
            else:
                subj['det'] = True
                subj['det_box'] = boxes[[sub_index]]
                subj['det_handedness'] = handedness[[sub_index]]
            
            if idx in tracks:
                tracks[idx].append(subj)
            else:
                tracks[idx] = [subj]

    tracks = np.array(tracks, dtype=object)
    boxes_ = np.array(boxes_, dtype=object)

    return boxes_, tracks
