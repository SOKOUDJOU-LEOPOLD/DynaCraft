# Data: download and preparation

Two datasets are used for training, and up to four sets for evaluation:

| Name | What it is | Used for |
|---|---|---|
| **hudnav-20k** (MoTWorld) | ~20,000 first-person navigation episodes in Luanti/Minetest, HUD visible, no creatures. Splits: 19,545 train, 200 eval | Stage 1 training; its first 16 eval episodes for validation; all 200 eval episodes as a static test set |
| **DynaCraft** (`seg10k` on Hugging Face) | Our dataset: 10,000 episodes with 3 to 10 moving creatures. Splits: 9,600 train, 200 eval1 (new worlds, seen species), 200 eval2 (new worlds, unseen species) | Stage 2 training; 50 eval1 + 50 train episodes for validation; eval1 / eval2 as test sets |
| **PERSIST eval** | 256 evaluation levels of the PERSIST baseline, no creatures | static test set |

Every episode is 600 frames (25 s at 24 fps) of 640×360 video with its camera path. Disk space:
about 1.7 TB in total, most of it for depth maps.

## What preparation produces

The training code reads a "scene" per episode:

```
data/<dataset>_mg/<split>/
├── scenes/<episode id>/
│   ├── rgb/video.mp4           link to the recorded video
│   ├── pose/video.npz          camera-to-world pose of every frame (4x4 matrices)
│   ├── intrinsics/video.npz    focal lengths and image centre in pixels
│   ├── depth/video.npz         depth of every frame (added by step 3)
│   └── _DONE                   marks a scene whose depth is complete
├── captions/<episode id>/video.json   the text prompt
└── index.sqlite                list of valid scenes for the data loader (step 4)
```

Preparation has four steps:

1. **Download** the recordings.
2. **Convert** each episode (`tools/craftium_to_matrixgame.py`, CPU, minutes). The game records
   world-to-camera poses in its own axes (one block = one metre); they are inverted to the
   camera-to-world convention the model uses, and the camera intrinsics are converted from
   fractions of the image size to pixels. The video itself is linked, not copied.
3. **Estimate depth** (`tools/craftium_depth_da3.py`, GPU, the expensive step). The model's 3D
   memory needs the depth of every training frame. Depth Anything 3 estimates it, and because the
   true camera path is known, its depth is rescaled to agree with the camera's real movement.
   Depth is stored at 320×180. About 33 seconds per episode on an A100: ~180 GPU-hours for
   hudnav-20k and ~83 for DynaCraft. Generation does not need this step; it estimates depth
   while generating.
4. **Index** the scenes (`diffsynth.core.data.build_da3_video_index`, CPU, minutes).

All the steps skip work that is already done, so a stopped job can simply be submitted again.

Replace `<acct>` with your Slurm account. Scripts that take `NUM_SHARDS` split the work over a
Slurm job array; keep `--array=0-(N-1)` equal to `NUM_SHARDS=N`.

## hudnav-20k

Request access to the gated Hugging Face dataset `percool/luanti` and log in (`hf auth login`).

```bash
# 1. download (115 GB archive, SHA-256 checked) and the split list
sbatch --account=<acct> tools/slurm/download_hf_file.slurm datasets/percool/luanti \
    motworld-hudnav-20k.tar.zst data/hudnav-20k e8de6598189ac9d992f2360f6e406b229e82f63675afdc75292a7a9ebc01e0b7
sbatch --account=<acct> tools/slurm/download_hf_file.slurm datasets/percool/luanti \
    motworld-hudnav-20k.splits.json data/hudnav-20k

# unpack (225 GB) to data/hudnav-20k/OpenWorldCreativeHud-v0/<episode>/
sbatch --account=<acct> tools/slurm/extract_tar_zst.slurm data/hudnav-20k/motworld-hudnav-20k.tar.zst \
    data/hudnav-20k data/hudnav-20k/motworld-hudnav-20k.splits.json

# 2. convert: the training split (8 parallel jobs) and the first 16 eval episodes (validation)
NUM_SHARDS=8 sbatch --account=<acct> --array=0-7 tools/slurm/prep_split.slurm train data/hudnav20k_mg/train
sbatch --account=<acct> tools/slurm/prep_split.slurm eval data/hudnav20k_mg/val16 16

# 3. depth (16 GPUs in parallel, about 11 hours)
NUM_SHARDS=16 sbatch --account=<acct> --array=0-15 tools/slurm/depth_da3_array.slurm data/hudnav20k_mg/train/scenes
sbatch --account=<acct> tools/slurm/depth_da3_array.slurm data/hudnav20k_mg/val16/scenes

# 4. index (the Stage 1 training script also does this on its first run)
sbatch --account=<acct> tools/slurm/build_index.slurm data/hudnav20k_mg/train data/hudnav20k_mg/val16
```

## DynaCraft

The Hugging Face repository `Subarna2026/seg10k` also requires access approval: request it on
its page and log in (`hf auth login`).

```bash
# 1. download to data/seg10k/{train,eval1,eval2}/raw/OpenWorldCreative-v0/<episode>/
sbatch --account=<acct> tools/slurm/download_hf_repo.slurm Subarna2026/seg10k data/seg10k dataset

# 2. convert the training split, and eval1 (its validation and test episodes)
SRC=data/seg10k/train/raw/OpenWorldCreative-v0 SPLITS= NUM_SHARDS=8 \
  sbatch --account=<acct> --array=0-7 tools/slurm/prep_split.slurm train data/seg10k_mg/train
SRC=data/seg10k/eval1/raw/OpenWorldCreative-v0 SPLITS= \
  sbatch --account=<acct> tools/slurm/prep_split.slurm eval1 data/seg10k_mg/unseen200

# 3. depth (32 GPUs in parallel, about 3 hours)
NUM_SHARDS=32 sbatch --account=<acct> --array=0-31 tools/slurm/depth_da3_array.slurm data/seg10k_mg/train/scenes
sbatch --account=<acct> tools/slurm/depth_da3_array.slurm data/seg10k_mg/unseen200/scenes

# 4. index
sbatch --account=<acct> tools/slurm/build_index.slurm data/seg10k_mg/train data/seg10k_mg/unseen200
```

Then cut the two 50-episode validation lists from those indexes (no rescanning, seconds, any
Python 3):

```bash
# 50 training episodes (val_seen/loss): the first 50 of splits/seg10k_seen200_ids.txt
python3 tools/subset_index.py --src data/seg10k_mg/train/index.sqlite \
    --ids splits/seg10k_seen200_ids.txt --first 50 --out data/seg10k_mg/seen50/index.sqlite
# 50 eval1 episodes (val/loss): the first 50 by episode id
python3 tools/subset_index.py --src data/seg10k_mg/unseen200/index.sqlite \
    --first 50 --out data/seg10k_mg/unseen50/index.sqlite
```

`splits/seg10k_seen200_ids.txt` lists the 200 training episodes we set aside for checking the
fit on training data (the first 200 training episode ids in sorted order).

## Evaluation sets (inputs for generation)

Generation needs, per episode, only the first frame, the camera path, the prompt and the real
video for comparison. `tools/slurm/prep_eval_set.slurm` converts a folder of episodes and writes
these to `<out>/eval_inputs/<episode id>/{input.png, camera.npz, prompt.txt, gt.mp4}`. No depth
is needed.

```bash
# hudnav-20k eval split (200 episodes)
SPLITS=data/hudnav-20k/motworld-hudnav-20k.splits.json SPLIT=eval \
  sbatch --account=<acct> tools/slurm/prep_eval_set.slurm data/hudnav-20k/OpenWorldCreativeHud-v0 data/hudnav_eval_mg

# DynaCraft eval1 and eval2 (200 each)
sbatch --account=<acct> tools/slurm/prep_eval_set.slurm data/seg10k/eval1/raw/OpenWorldCreative-v0 data/dynacraft_eval1_mg
sbatch --account=<acct> tools/slurm/prep_eval_set.slurm data/seg10k/eval2/raw/OpenWorldCreative-v0 data/dynacraft_eval2_mg

# PERSIST eval: place its 256 levels as data/persist_eval/level_NNN/{rgb.mp4, data.npz}
sbatch --account=<acct> tools/slurm/prep_eval_set.slurm data/persist_eval data/persist_eval_mg
```

The evaluation scripts refer to a set by its short name: `hudnav_eval`, `dynacraft_eval1`,
`dynacraft_eval2`, `persist_eval` (folder `data/<name>_mg/`).

## Without Slurm

Each script is a thin wrapper around one Python command, run with the environment active:

```bash
python tools/craftium_to_matrixgame.py --src data/seg10k/train/raw/OpenWorldCreative-v0 --out data/seg10k_mg/train
DA3_MODEL_PATH=checkpoints/DA3NESTED-GIANT-LARGE-1.1 \
  python tools/craftium_depth_da3.py --scenes data/seg10k_mg/train/scenes --align-to-poses
python -m diffsynth.core.data.build_da3_video_index --camera_params_path data/seg10k_mg/train/scenes \
    --prompt_path data/seg10k_mg/train/captions --output_path data/seg10k_mg/train/index.sqlite \
    --min_frame_count 200 --workers 16
python tools/craftium_eval_inputs.py --root data/hudnav_eval_mg --out data/hudnav_eval_mg/eval_inputs
```

`craftium_to_matrixgame.py` and `craftium_depth_da3.py` accept `--num-shards N --shard-id I` to
split the work over several processes or GPUs.
