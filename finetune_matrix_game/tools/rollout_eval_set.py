#!/usr/bin/env python3
"""Generate full-episode rollouts for many eval episodes with one model load.

Each episode in <eval-inputs>/<id>/ (input.png, camera.npz, prompt.txt, gt.mp4,
from tools/craftium_eval_inputs.py) becomes one scene of a single workspace, built
exactly as infer.py builds its one-scene workspace, and the pipeline's validation
rollout runs once over all of them. Episodes whose result already exists are
skipped, so a rerun resumes.

    python tools/rollout_eval_set.py --eval-inputs data/hudnav_eval_mg/eval_inputs \
        --out outputs/fvd_rollouts/hudnav_eval/static_hudnav --ckpt merged.safetensors \
        --chunk 0 --num-chunks 9 -- --height 352 --width 640

Writes <out>/<id>/result.mp4 (as infer.py) and result_600f_24fps*.mp4 trimmed to
the episode length (as tools/export_episode_video.py).
"""

import argparse
import glob
import os
import shutil
import subprocess
import sys

import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import infer  # noqa: E402

DONE = "result_600f_24fps.mp4"


def frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval-inputs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--num-blocks", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=0)
    ap.add_argument("--num-chunks", type=int, default=1)
    ap.add_argument("--work", default="", help="workspace dir (default: .cache/rollout_eval/<chunk>)")
    args, extra = ap.parse_known_args()
    extra = [a for a in extra if a != "--"]

    episodes = sorted(os.listdir(args.eval_inputs))[args.chunk::args.num_chunks]
    todo = [e for e in episodes if not os.path.exists(os.path.join(args.out, e, DONE))]
    print(f"[rollout] chunk {args.chunk}/{args.num_chunks}: {len(episodes)} episodes, "
          f"{len(todo)} to generate", flush=True)
    if not todo:
        return

    # named by set and model, so tasks of different sets never share a workspace
    out_parts = os.path.normpath(os.path.abspath(args.out)).split(os.sep)
    tmp_root = os.path.abspath(args.work or os.path.join(
        infer.REPO_DIR, ".cache", "rollout_eval",
        f"{out_parts[-2]}_{out_parts[-1]}_{args.chunk}"))
    shutil.rmtree(tmp_root, ignore_errors=True)

    # one infer.py workspace per episode, then gathered into a single workspace
    ws = os.path.join(tmp_root, "workspace")
    for ep in todo:
        src = os.path.join(args.eval_inputs, ep)
        ep_args = argparse.Namespace(
            image=os.path.join(src, "input.png"), camera=os.path.join(src, "camera.npz"),
            camera_convention="c2w", num_blocks=args.num_blocks, prompt="",
            prompt_file=os.path.join(src, "prompt.txt"), caption="", person="first", refs="")
        one = infer.build_input_workspace(ep_args, os.path.join(tmp_root, "one", ep))
        for sub in ("scenes", "caption"):
            os.makedirs(os.path.join(ws, sub), exist_ok=True)
            shutil.move(os.path.join(one, sub, "case"), os.path.join(ws, sub, ep))

    env = dict(os.environ)
    env["PYTHONPATH"] = infer.REPO_DIR + os.pathsep + env.get("PYTHONPATH", "")
    env["DA3_MODEL_PATH"] = infer.resolve_weight("da3", "")
    env.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    index_path = infer.build_index(ws, sys.executable, env)

    run_args = argparse.Namespace(
        person="first", ckpt=args.ckpt, wan_dir="", tokenizer_dir="",
        num_blocks=args.num_blocks, steps=0, cfg_scale=0.0, seed=None, refs="",
        extra=["--num_val_batches", str(len(todo))] + extra)
    val_dir = infer.run_generation(run_args, index_path, tmp_root, env)

    failed = []
    for ep in todo:
        hits = glob.glob(os.path.join(val_dir, f"epoch_*_{ep}_history.mp4"))
        if len(hits) != 1:
            failed.append(ep)
            continue
        ep_out = os.path.join(args.out, ep)
        os.makedirs(ep_out, exist_ok=True)
        result = os.path.join(ep_out, "result.mp4")
        shutil.copyfile(hits[0], result)
        n_gt = frame_count(os.path.join(args.eval_inputs, ep, "gt.mp4"))
        subprocess.run([sys.executable, os.path.join(infer.REPO_DIR, "tools/export_episode_video.py"),
                        "--src", result, "--frames", str(n_gt), "--size", "640x360"], check=True)
    if failed:
        sys.exit(f"[rollout] no result for {len(failed)} episodes: {failed[:5]} (see {tmp_root})")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[rollout] done: {len(todo)} episodes -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
