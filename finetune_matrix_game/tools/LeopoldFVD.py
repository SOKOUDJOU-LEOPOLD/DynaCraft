#!/usr/bin/env python3
"""FVD at 200/400/600 frames, replicating Leopold Sokoudjou's PERSIST scorer.

Reference: github.com/SOKOUDJOU-LEOPOLD/PERSIST, branch full29k-onthefly-training,
commit 91efc21 -- utils/fvd_metric.py and scripts/score_fvd_videos.py. Same protocol:

  * I3D: StyleGAN-V's Kinetics-400 TorchScript, checkpoints/fvd/i3d_torchscript.pt
    (51,235,320 bytes, sha256 bec6519f...0a5e2, from
    dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt); verified at load time.
  * Each generated video is paired with the ground truth of the same episode; both are
    cut to the first L frames (L = 200, 400, 600) and spliced into non-overlapping
    16-frame clips, leftovers dropped. Episodes with < max(L) frames in either video
    are skipped.
  * Preprocessing: RGB [0, 255] -> /255 -> shorter side resized to 224 (bilinear,
    align_corners=False, no antialias) -> center crop 224x224 -> [-1, 1]; called with
    rescale=False, resize=False, return_features=True (400-d pre-softmax logits).
  * FVD@L = Frechet distance between all real and all generated clips at that L.

Deviations, all numerically immaterial and forced by the cluster env (no PyAV, no scipy):
  * frames decoded with OpenCV (+BGR->RGB) instead of PyAV rgb24 -- both FFmpeg;
  * tr sqrt(S1 S2) via symmetric eigendecomposition instead of scipy.linalg.sqrtm;
  * clip features computed once per episode and sliced per L (a clip's feature does
    not depend on L, so this equals scoring each L separately) and cached on disk.

Additions: --episodes (score a subset), --exclude (drop listed episodes),
--self-test (Leopold's sanity check: GT-vs-GT noise floor and GT-vs-random-noise).

    python tools/LeopoldFVD.py --eval-inputs data/hudnav_eval_mg/eval_inputs \
        --rollout-dir outputs/fvd_rollouts/hudnav_eval/seg10k_final \
        --output-dir outputs/leopold_fvd/hudnav_eval/seg10k_final

Writes <output-dir>/fvd.json and per_episode.csv (as Leopold's scorer).
"""

import argparse
import csv
import hashlib
import json
import os
import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F

I3D_SHA256 = "bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2"
I3D_CLIP_LEN = 16
I3D_INPUT_SIZE = 224
I3D_FEATURE_DIM = 400
GEN_NAME = "result_600f_24fps_640x360.mp4"


def load_i3d_model(path, device):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    if h.hexdigest() != I3D_SHA256:
        raise SystemExit(f"{path} is not the StyleGAN-V I3D (sha256 {h.hexdigest()})")
    return torch.jit.load(path, map_location=device).eval()


def read_video_frames(path, max_frames):
    """Up to max_frames RGB frames as (T, C, H, W) float32 in [0, 255], or None."""
    cap = cv2.VideoCapture(path)
    frames = []
    while len(frames) < max_frames:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        return None
    return torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).float()


def clips_from_video(video, clip_len=I3D_CLIP_LEN):
    """(T, C, H, W) -> (T // clip_len, clip_len, C, H, W); leftover frames discarded."""
    n = video.shape[0] // clip_len
    if n == 0:
        raise ValueError(f"video has {video.shape[0]} frames, fewer than one {clip_len}-frame clip")
    video = video[: n * clip_len]
    return video.reshape(n, clip_len, *video.shape[1:])


def preprocess_clips_for_i3d(clips):
    """(B, T, C, H, W) in [0, 255] -> (B, C, T, 224, 224) in [-1, 1]."""
    clips = clips.float() / 255.0
    b, t, c, h, w = clips.shape
    frames = clips.reshape(b * t, c, h, w)
    scale = I3D_INPUT_SIZE / min(h, w)
    new_h, new_w = round(h * scale), round(w * scale)
    frames = F.interpolate(frames, size=(new_h, new_w), mode="bilinear", align_corners=False)
    top, left = (new_h - I3D_INPUT_SIZE) // 2, (new_w - I3D_INPUT_SIZE) // 2
    frames = frames[:, :, top:top + I3D_INPUT_SIZE, left:left + I3D_INPUT_SIZE]
    frames = (frames - 0.5) * 2.0
    clips = frames.reshape(b, t, c, I3D_INPUT_SIZE, I3D_INPUT_SIZE)
    return clips.permute(0, 2, 1, 3, 4).contiguous()


@torch.no_grad()
def extract_i3d_features(clips, i3d, device, batch_size=8):
    feats = []
    for i in range(0, clips.shape[0], batch_size):
        batch = preprocess_clips_for_i3d(clips[i:i + batch_size].to(device))
        f = i3d(batch, rescale=False, resize=False, return_features=True)
        feats.append(f.detach().cpu().numpy())
    return np.concatenate(feats, axis=0)


def compute_frechet_distance(feats_real, feats_gen):
    """||mu_r - mu_g||^2 + Tr(S_r + S_g - 2 (S_r S_g)^1/2), float64."""
    feats_real, feats_gen = feats_real.astype(np.float64), feats_gen.astype(np.float64)
    mu_r, mu_g = feats_real.mean(0), feats_gen.mean(0)
    s_r, s_g = np.cov(feats_real, rowvar=False), np.cov(feats_gen, rowvar=False)
    # Tr (S_r S_g)^1/2 = sum sqrt(eig(S_r^1/2 S_g S_r^1/2)); the argument is symmetric PSD
    w, v = np.linalg.eigh(s_r)
    r = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    m = r @ s_g @ r
    tr_covmean = np.sqrt(np.clip(np.linalg.eigvalsh(0.5 * (m + m.T)), 0, None)).sum()
    diff = mu_r - mu_g
    return float(diff @ diff + np.trace(s_r) + np.trace(s_g) - 2 * tr_covmean)


def read_list(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip() and not l.startswith("#")]


def episode_features(path, cache, i3d, device, max_frames, bs):
    """All 16-frame clip features of the first max_frames frames: (n_clips, 400), n_frames."""
    if cache and os.path.isfile(cache) and os.path.getmtime(cache) >= os.path.getmtime(path):
        d = np.load(cache)
        return d["feats"], int(d["n_frames"])
    video = read_video_frames(path, max_frames)
    if video is None:
        return None, 0
    feats = extract_i3d_features(clips_from_video(video), i3d, device, bs)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, feats=feats, n_frames=video.shape[0])
    return feats, video.shape[0]


def run_self_test(args, i3d, episodes):
    """Leopold's sanity check: FVD(GT half A, GT half B) = finite-sample noise floor;
    FVD(GT, i.i.d. noise video) must be > 10x that."""
    random.Random(0).shuffle(episodes)
    rng = np.random.RandomState(0)
    gt, noise = [], []
    for ep in episodes:
        video = read_video_frames(os.path.join(args.eval_inputs, ep, "gt.mp4"), args.self_test_frames)
        if video is None or video.shape[0] < args.self_test_frames:
            continue
        nv = torch.from_numpy(rng.randint(0, 256, size=tuple(video.shape), dtype=np.uint8)).float()
        gt.append(extract_i3d_features(clips_from_video(video), i3d, args.device, args.i3d_batch_size))
        noise.append(extract_i3d_features(clips_from_video(nv), i3d, args.device, args.i3d_batch_size))
    gt, noise = np.concatenate(gt), np.concatenate(noise)
    half = len(gt) // 2
    floor, vs_noise = compute_frechet_distance(gt[:half], gt[half:]), compute_frechet_distance(gt, noise)
    print(f"[self-test] {len(episodes)} episodes x {args.self_test_frames} frames, {len(gt)} clips")
    print(f"[self-test] FVD(GT half A, GT half B) = {floor:.2f}  (finite-sample noise floor)")
    print(f"[self-test] FVD(GT, random noise)     = {vs_noise:.2f}")
    if not vs_noise > 10 * floor:
        raise SystemExit("[self-test] FAILED")
    print("[self-test] passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-inputs", required=True, help="dir of <episode>/gt.mp4")
    ap.add_argument("--rollout-dir", help="dir of <episode>/" + GEN_NAME)
    ap.add_argument("--output-dir")
    ap.add_argument("--frame-lengths", nargs="+", type=int, default=[200, 400, 600])
    ap.add_argument("--episodes", help="file listing the episodes to score (default: all)")
    ap.add_argument("--exclude", help="file listing episodes to drop")
    ap.add_argument("--i3d-checkpoint", default="checkpoints/fvd/i3d_torchscript.pt")
    ap.add_argument("--i3d-batch-size", type=int, default=8)
    ap.add_argument("--cache-dir", default="outputs/leopold_fvd/_features",
                    help="per-episode clip features; '' disables")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--self-test-frames", type=int, default=160)
    args = ap.parse_args()

    episodes = sorted(os.listdir(args.eval_inputs))
    if args.episodes:
        keep = set(read_list(args.episodes))
        episodes = [e for e in episodes if e in keep]
    if args.exclude:
        drop = set(read_list(args.exclude))
        episodes = [e for e in episodes if e not in drop]

    i3d = load_i3d_model(args.i3d_checkpoint, args.device)
    if args.self_test:
        run_self_test(args, i3d, episodes)
        return
    if not args.rollout_dir or not args.output_dir:
        raise SystemExit("--rollout-dir and --output-dir are required unless --self-test")

    max_frames = max(args.frame_lengths)
    set_dir = os.path.basename(os.path.dirname(os.path.normpath(args.eval_inputs)))
    gen_dir = os.path.normpath(args.rollout_dir).replace(os.sep, "_")
    real_by_ep, gen_by_ep, rows = {}, {}, []
    for i, ep in enumerate(episodes):
        gen_path = os.path.join(args.rollout_dir, ep, GEN_NAME)
        gt_path = os.path.join(args.eval_inputs, ep, "gt.mp4")
        if not os.path.isfile(gen_path):
            continue  # Leopold scores the episodes that have a rollout
        cache = (lambda kind: os.path.join(args.cache_dir, kind, ep + ".npz") if args.cache_dir else None)
        if not os.path.isfile(gt_path):
            print(f"[fvd] no ground truth for {ep[:12]}; skipping")
            rows.append({"episode": ep, "frames_gen": 0, "frames_gt": 0})
            continue
        g, n_gen = episode_features(gen_path, cache(gen_dir), i3d, args.device, max_frames, args.i3d_batch_size)
        r, n_real = episode_features(gt_path, cache(f"gt_{set_dir}"), i3d, args.device, max_frames, args.i3d_batch_size)
        rows.append({"episode": ep, "frames_gen": n_gen, "frames_gt": n_real})
        if n_gen < max_frames or n_real < max_frames:
            print(f"[fvd] skipping {ep[:12]}: need >= {max_frames} frames, got gen={n_gen}, gt={n_real}")
            continue
        gen_by_ep[ep], real_by_ep[ep] = g, r
        if (i + 1) % 25 == 0:
            print(f"[fvd] {i + 1}/{len(episodes)} episodes", flush=True)

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "per_episode.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["episode", "frames_gen", "frames_gt"])
        w.writeheader()
        w.writerows(rows)

    fvd, n_clips = {}, {}
    for length in sorted(args.frame_lengths):
        k = length // I3D_CLIP_LEN
        g = np.concatenate([gen_by_ep[e][:k] for e in gen_by_ep])
        r = np.concatenate([real_by_ep[e][:k] for e in gen_by_ep])
        fvd[str(length)] = compute_frechet_distance(r, g)
        n_clips[str(length)] = int(len(g))
        print(f"[fvd] FVD @ {length} frames: {fvd[str(length)]:.2f} ({len(g)} clips from {len(gen_by_ep)} episodes)")

    result = {"set": set_dir, "mode": os.path.basename(os.path.normpath(args.rollout_dir)),
              "n_episodes": len(gen_by_ep), "fvd": fvd, "n_clips": n_clips,
              "protocol": "LeopoldFVD (SOKOUDJOU-LEOPOLD/PERSIST@91efc21 score_fvd_videos.py)"}
    with open(os.path.join(args.output_dir, "fvd.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[fvd] wrote {os.path.join(args.output_dir, 'fvd.json')}")


if __name__ == "__main__":
    main()
