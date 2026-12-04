#!/usr/bin/env python3
"""Cut reference images of each episode's target creature for subject-ref training.

Writes <scene>/objects/protagonist_refs/{candidates.jsonl,track.json,ref_images/},
read by --dataset_type da3_video_subject_ref. The creature comes from
level_metadata.json (target_agent), its pixels from the HUDseg class. HUDseg
labels species, not individuals, so a frame is used only when the target is
visible and one blob dominates its class. The largest cutout per time bin is kept.

Usage:
    python tools/build_subject_refs.py --scenes data/seg10k_mg/unseen200/scenes \
        --seg-root data/HUDseg --workers 8
"""

import argparse
import json
import multiprocessing
import os
from pathlib import Path

import cv2
import numpy as np

from seg_to_dynamic_masks import frame_labels, seg_paths

NUM_BINS = 8
MIN_AREA = 300          # pixels of a 640x360 frame; smaller cutouts carry little identity
MAX_SECOND_BLOB = 0.15  # second-largest blob, as a share of the largest
CROP_MARGIN = 0.1


def read_visible(episode):
    with np.load(episode / "data_dynamic.npz", allow_pickle=True) as z:
        return np.asarray(z["dyn_target_visible"], dtype=bool)


def target_blob(mask):
    """Largest blob's mask, or None if another blob could be a second creature."""
    count, blobs, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count < 2:
        return None
    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1]
    if areas[order[0]] < MIN_AREA:
        return None
    if len(areas) > 1 and areas[order[1]] > MAX_SECOND_BLOB * areas[order[0]]:
        return None
    return blobs == int(order[0]) + 1


def pick_frames(video, palette, class_idx, visible):
    """{time bin: (area, frame index, blob mask)} with the largest blob per bin."""
    best = {}
    cap = cv2.VideoCapture(str(video))
    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx < len(visible) and visible[frame_idx]:
            labels, _ = frame_labels(frame, palette)
            blob = target_blob(labels == class_idx)
            if blob is not None:
                area = int(blob.sum())
                time_bin = frame_idx * NUM_BINS // len(visible)
                if time_bin not in best or area > best[time_bin][0]:
                    best[time_bin] = (area, frame_idx, blob)
        frame_idx += 1
    cap.release()
    return best


def read_frames(path, wanted):
    frames = {}
    cap = cv2.VideoCapture(str(path))
    frame_idx = 0
    last = max(wanted)
    while frame_idx <= last:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx in wanted:
            frames[frame_idx] = frame
        frame_idx += 1
    cap.release()
    return frames


def build_scene(job):
    scene_dir, seg_root, overwrite = job
    scene_dir = Path(scene_dir)
    out = scene_dir / "objects" / "protagonist_refs"
    if (out / "candidates.jsonl").exists() and not overwrite:
        return scene_dir.name, "skipped (exists)"
    episode = Path(os.path.realpath(scene_dir / "rgb" / "video.mp4"))
    video, classes_path = seg_paths(scene_dir, seg_root)
    with open(episode.parent / "level_metadata.json", encoding="utf-8") as f:
        name = (json.load(f).get("target_agent") or {}).get("name")
    with open(classes_path, encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    matches = [i for i, c in enumerate(classes) if c["name"] == name]
    if not matches:
        return scene_dir.name, f"NOREFS target {name} not in classes"
    class_idx = matches[0]
    palette = np.asarray([c["color"] for c in classes], dtype=np.int64)
    best = pick_frames(video, palette, class_idx, read_visible(episode.parent))
    if not best:
        return scene_dir.name, f"NOREFS no clean frames of {name}"

    picks = [best[b] + (b,) for b in sorted(best)]
    frames = read_frames(episode, {p[1] for p in picks})
    (out / "ref_images").mkdir(parents=True, exist_ok=True)
    rows = []
    for ref_id, (area, frame_idx, blob, time_bin) in enumerate(picks):
        ys, xs = np.nonzero(blob)
        x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        pad_x, pad_y = int((x2 - x1) * CROP_MARGIN), int((y2 - y1) * CROP_MARGIN)
        height, width = blob.shape
        crop = [max(0, x1 - pad_x), max(0, y1 - pad_y), min(width, x2 + pad_x), min(height, y2 + pad_y)]
        image_rel = f"ref_images/ref_{ref_id:02d}.png"
        mask_rel = f"ref_images/ref_{ref_id:02d}_mask.png"
        cv2.imwrite(str(out / image_rel), frames[frame_idx][crop[1]:crop[3], crop[0]:crop[2]])
        cv2.imwrite(str(out / mask_rel), blob[crop[1]:crop[3], crop[0]:crop[2]].astype(np.uint8) * 255)
        rows.append({
            "ref_id": ref_id,
            "frame_idx": frame_idx,
            "track_id": class_idx,
            "class_name": name,
            "conf": 1.0,
            "bbox_xyxy": [x1, y1, x2, y2],
            "crop_xyxy": crop,
            "box_area": float((x2 - x1) * (y2 - y1)),
            "mask_area": float(area),
            "temporal_bin_idx": time_bin,
            "image_path": image_rel,
            "mask_path": mask_rel,
        })
    with open(out / "candidates.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(out / "track.json", "w", encoding="utf-8") as f:
        json.dump({"track_id": class_idx, "selected_track_ids": [class_idx], "class_name": name}, f)
    return scene_dir.name, f"{len(rows)} refs of {name}, area {min(r['mask_area'] for r in rows):.0f}-{max(r['mask_area'] for r in rows):.0f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--scenes", required=True, help="<root>/scenes of converted episodes.")
    parser.add_argument("--seg-root", required=True, help="HUDseg folder.")
    parser.add_argument("--ids", default=None, help="Text file of scene ids, one per line.")
    parser.add_argument("--first", type=int, default=None, help="Keep the first N ids, sorted.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.scenes)
    if args.ids:
        with open(args.ids) as f:
            ids = sorted(line.strip() for line in f if line.strip())
    else:
        ids = sorted(p.name for p in root.iterdir())
    if args.first is not None:
        ids = ids[: args.first]
    jobs = [(str(root / i), args.seg_root, args.overwrite) for i in ids]
    missing = 0
    with multiprocessing.Pool(args.workers) as pool:
        for n, (scene, info) in enumerate(pool.imap_unordered(build_scene, jobs), 1):
            missing += info.startswith("NOREFS")
            print(f"[{n}/{len(jobs)}] {scene}: {info}", flush=True)
    print(f"Done: {len(jobs) - missing} with refs, {missing} without")


if __name__ == "__main__":
    main()
