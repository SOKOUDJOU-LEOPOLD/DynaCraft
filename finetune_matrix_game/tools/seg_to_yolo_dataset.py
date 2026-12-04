#!/usr/bin/env python3
"""Build a YOLO segmentation dataset from seg10k RGB frames and HUDseg labels.

Classes: 0 creature (HUDseg kind ``entity``), 1 wielded_item, 2 hud: the same
things dynamic_masks.jsonl removes from memory during training. Writes
<out>/images/<name>/ and <out>/labels/<name>/ for one split, so run it once for
train and once for val.

Usage:
    python tools/seg_to_yolo_dataset.py --raw data/seg10k/eval2/raw/OpenWorldCreative-v0 \
        --seg data/HUDseg/eval2 --out /tmp/seg10k_yolo --name val --episodes 60
"""

import argparse
import json
import multiprocessing
import os
import random
from pathlib import Path

import cv2
import numpy as np

from seg_to_dynamic_masks import frame_labels

MIN_BLOB_AREA = 30  # pixels of a 640x360 frame


def polygons(mask):
    """Normalised outlines of a boolean mask's blobs, skipping tiny ones."""
    height, width = mask.shape
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for contour in contours:
        if len(contour) >= 3 and cv2.contourArea(contour) >= MIN_BLOB_AREA:
            points = contour.reshape(-1, 2).astype(np.float32) / [width, height]
            out.append(points.reshape(-1).tolist())
    return out


def convert_episode(job):
    seed, raw, seg, out, name, every = job
    with open(Path(seg) / seed / "seg_classes.json", encoding="utf-8") as f:
        classes = json.load(f)["classes"]
    palette = np.asarray([c["color"] for c in classes], dtype=np.int64)
    entity = [i for i, c in enumerate(classes) if c["kind"] == "entity"]
    wielded = [i for i, c in enumerate(classes) if c["name"] == "wielded_item"]
    hud = [i for i, c in enumerate(classes) if c["name"] == "hud"]

    rgb = cv2.VideoCapture(str(Path(raw) / seed / "rgb.mp4"))
    labelled = cv2.VideoCapture(str(Path(seg) / seed / f"{seed}.mp4"))
    frame_idx, written = 0, 0
    while True:
        ok_rgb, image = rgb.read()
        ok_seg, seg_frame = labelled.read()
        if not ok_rgb or not ok_seg:
            break
        if frame_idx % every == 0:
            labels, _ = frame_labels(seg_frame, palette)
            lines = []
            for class_id, ids in enumerate((entity, wielded, hud)):
                for points in polygons(np.isin(labels, ids)):
                    lines.append(" ".join([str(class_id)] + [f"{v:.5f}" for v in points]))
            stem = f"{seed}_{frame_idx:03d}"
            cv2.imwrite(os.path.join(out, "images", name, f"{stem}.jpg"), image,
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
            with open(os.path.join(out, "labels", name, f"{stem}.txt"), "w") as f:
                f.write("\n".join(lines))
            written += 1
        frame_idx += 1
    rgb.release()
    labelled.release()
    return written


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--raw", required=True, help="Folder of raw seg10k episodes.")
    parser.add_argument("--seg", required=True, help="HUDseg folder of the same split.")
    parser.add_argument("--out", required=True)
    parser.add_argument("--name", required=True, help="train or val")
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--every", type=int, default=30, help="Keep one frame in this many.")
    parser.add_argument("--exclude-sha", default=None,
                        help="Text file of sha256 ids (for example seen200_ids.txt) to leave out.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    seeds = sorted(os.listdir(args.raw))
    if args.exclude_sha:
        with open(args.exclude_sha) as f:
            exclude = {line.strip() for line in f}
        seeds = [s for s in seeds
                 if open(Path(args.raw) / s / "sha256.txt").read().split()[0] not in exclude]
    random.Random(args.seed).shuffle(seeds)
    seeds = seeds[: args.episodes]
    os.makedirs(os.path.join(args.out, "images", args.name), exist_ok=True)
    os.makedirs(os.path.join(args.out, "labels", args.name), exist_ok=True)
    jobs = [(s, args.raw, args.seg, args.out, args.name, args.every) for s in seeds]
    with multiprocessing.Pool(args.workers) as pool:
        total = sum(pool.imap_unordered(convert_episode, jobs))
    print(f"[yolo] {args.name}: {total} images from {len(seeds)} episodes -> {args.out}")


if __name__ == "__main__":
    main()
