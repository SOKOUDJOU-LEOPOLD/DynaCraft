#!/usr/bin/env python3
"""Turn HUDseg segmentation videos into <scene>/objects/dynamic_masks.jsonl.

Each scene's rgb/video.mp4 links to a raw seg10k episode; the same split and
seed in HUDseg give <seg-root>/<split>/<seed>/<seed>.mp4 and seg_classes.json.
A row is written per frame and per class of kind ``entity`` or ``overlay``
(hud, wielded_item), with the class index as track_id. --dynamic_object_mask_filter
excludes all of them from patch memory.

Usage:
    python tools/seg_to_dynamic_masks.py --scenes data/seg10k_mg/unseen200/scenes \
        --seg-root data/HUDseg --workers 8
    # only some scenes (a text file of ids; --first keeps the first N, sorted)
    python tools/seg_to_dynamic_masks.py --scenes data/seg10k_mg/train/scenes \
        --seg-root data/HUDseg --ids splits/seg10k_seen200_ids.txt
"""

import argparse
import json
import multiprocessing
import os
from pathlib import Path

import cv2
import numpy as np
from pycocotools import mask as mask_utils

MASK_KINDS = ("entity", "overlay")
# video compression can nudge a colour; further than this from every class is unmatched
MAX_COLOR_DIST = 24
FRAME_COUNT = 600


def seg_paths(scene_dir, seg_root):
    """HUDseg video and class list for a scene, from its linked raw episode."""
    episode = Path(os.path.realpath(scene_dir / "rgb" / "video.mp4")).parent
    seed = episode.name
    split = episode.parts[episode.parts.index("raw") - 1]
    level = Path(seg_root) / split / seed
    return level / f"{seed}.mp4", level / "seg_classes.json"


def frame_labels(frame_bgr, palette):
    """(H,W) class index per pixel, and how many pixels matched no class."""
    rgb = frame_bgr[..., ::-1].astype(np.int64)
    codes = (rgb[..., 0] << 16) | (rgb[..., 1] << 8) | rgb[..., 2]
    unique, inverse = np.unique(codes, return_inverse=True)
    unique_rgb = np.stack([unique >> 16, (unique >> 8) & 255, unique & 255], axis=1)
    dist = ((unique_rgb[:, None] - palette[None]) ** 2).sum(axis=2)
    nearest = dist.argmin(axis=1)
    bad = dist[np.arange(len(unique)), nearest] > MAX_COLOR_DIST ** 2
    inverse = inverse.reshape(codes.shape)
    return nearest[inverse], int(bad[inverse].sum())


def mask_row(mask, frame_idx, track_id, cls):
    encoded = mask_utils.encode(np.asfortranarray(mask.astype(np.uint8)))
    ys, xs = np.nonzero(mask)
    return {
        "frame_idx": frame_idx,
        "track_id": track_id,
        "label": cls["name"],
        "kind": cls["kind"],
        "conf": 1.0,
        "mask_area": int(mask.sum()),
        "x1": int(xs.min()),
        "y1": int(ys.min()),
        "x2": int(xs.max()) + 1,
        "y2": int(ys.max()) + 1,
        "mask_rle": {
            "size": [int(v) for v in encoded["size"]],
            "counts": encoded["counts"].decode("ascii"),
        },
    }


def convert_scene(job):
    scene_dir, seg_root, overwrite = job
    scene_dir = Path(scene_dir)
    out = scene_dir / "objects" / "dynamic_masks.jsonl"
    if out.exists() and not overwrite:
        return scene_dir.name, "skipped (exists)"
    video, classes_path = seg_paths(scene_dir, seg_root)
    if not video.is_file() or not classes_path.is_file():
        return scene_dir.name, f"ERROR missing {video.parent}"
    with open(classes_path, encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    palette = np.asarray([c["color"] for c in classes], dtype=np.int64)
    masked = [i for i, c in enumerate(classes) if c["kind"] in MASK_KINDS]

    rows, frame_idx, unmatched = [], 0, 0
    cap = cv2.VideoCapture(str(video))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        labels, bad = frame_labels(frame, palette)
        unmatched += bad
        for i in masked:
            mask = labels == i
            if mask.any():
                rows.append(mask_row(mask, frame_idx, i, classes[i]))
        frame_idx += 1
    cap.release()
    if frame_idx != FRAME_COUNT:
        return scene_dir.name, f"ERROR {frame_idx} frames"

    out.parent.mkdir(exist_ok=True)
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(tmp, out)
    return scene_dir.name, f"{len(rows)} rows, {100 * unmatched / (frame_idx * labels.size):.3f}% unmatched"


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
    failed = 0
    with multiprocessing.Pool(args.workers) as pool:
        for n, (scene, info) in enumerate(pool.imap_unordered(convert_scene, jobs), 1):
            failed += info.startswith("ERROR")
            print(f"[{n}/{len(jobs)}] {scene}: {info}", flush=True)
    print(f"Done: {len(jobs) - failed} ok, {failed} failed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
