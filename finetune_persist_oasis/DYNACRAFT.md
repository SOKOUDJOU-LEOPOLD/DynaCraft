# PERSIST + Oasis on DynaCraft

This folder is a fork of the official [PERSIST](https://francelico.github.io/persist.github.io/)
codebase (see `README.md` for the upstream project and installation instructions). On top of it,
this project added:

- **Oasis fine-tuning**: a full from-scratch fine-tuning + rollout + evaluation pipeline for
  [Oasis](https://github.com/etched-ai/open-oasis) (vendored at `baselines/open-oasis/`), since
  upstream PERSIST only used Oasis as a zero-shot baseline.
- **PERSIST fine-tuning on DynaCraft**: LoRA fine-tuning of PERSIST's own voxel denoiser, pixel
  denoiser, and camera model on the DynaCraft (`seg10k`) dataset, using PERSIST's existing
  training scripts.
- **A shared DynaCraft evaluation pipeline**: rollout generation + FVD/FID/PSNR/SSIM/LPIPS +
  agent-tracking metrics that scores both models identically on the same held-out episodes.

The dataset itself (`seg10k`) is built by
[`dynamic-agent-dataset-generation`](https://github.com/subarna-maharjan/dynamic-agent-dataset-generation)
(see `../dataset_generation/` in this repo) and published as
[`Subarna2026/seg10k`](https://huggingface.co/datasets/Subarna2026/seg10k) on Hugging Face. It
ships three splits: `train`, `eval1`, `eval2` (held-out, unseen-creature combinations).

## 1. Download `seg10k`

`seg10k` is gated on Hugging Face -- request access to
[`Subarna2026/seg10k`](https://huggingface.co/datasets/Subarna2026/seg10k), then
`huggingface-cli login` (or set `HF_TOKEN`) before running:

```bash
bash dataset_toolkits/download_seg10k.sh   # -> datasets/seg10k/{train,eval1,eval2}, ~202 GB
```

## 2. Preprocessing `seg10k` for PERSIST

Oasis reads the dataset's raw per-episode files directly and needs no preprocessing. PERSIST's
inference/training pipeline, however, requires voxelized ground truth and a `metadata.csv`. For
any new split (`train`, `eval1`, `eval2`), run the stages from `dataset_toolkits/build_dataset.sh`
pointed at that split, **always passing `--default-classdict <train's mt_voxel_classdict.json>`**
so voxel class ids stay compatible with the pretrained voxel-VAE used by every PERSIST checkpoint:

```bash
bash dataset_toolkits/check_missing_data.sh <split_path> -d
python -m dataset_toolkits.build_metadata --from_file <split_path>
python -m dataset_toolkits.process_mt_data --default-classdict <train>/mt_voxel_classdict.json \
    --check_conditions_only <split_path>   # quality scoring
python -m dataset_toolkits.build_metadata <split_path>                  # merge quality scores
python -m dataset_toolkits.process_mt_data --default-classdict <train>/mt_voxel_classdict.json \
    <split_path>                            # voxelization -> voxel_classes/<sha256>.npz
python -m dataset_toolkits.build_metadata --from_file <split_path>       # finalize
```

`compute_latent_stats.py` / `encode_{voxel,pixel}_latents.py` are **training-only** — inference
(`scripts/run_inference.py`) never reads precomputed latents, so skip them when only evaluating.

## 3. Fine-tuning

**PERSIST** (LoRA on the voxel denoiser, pixel denoiser, and camera model, starting from each
component's best *static*-dataset LoRA checkpoint under `outputs/runs_full29k/inference_weights/`)
uses the existing upstream training scripts via a shared SLURM launcher
(`dataset_toolkits/manifests/full29k/train_full29k.slurm`, parameterized by env vars). The three
driver scripts below reproduce this project's actual runs exactly (args recovered from this
project's own wandb run metadata, since training clusters vary -- adjust `--partition`/`--gres`/
`module load` for your own SLURM cluster, or run `train_scripts/train_diffuser_voxel.py` etc.
directly with equivalent flags if you're not on SLURM):

```bash
bash dataset_toolkits/manifests/seg10k/voxel_lora_r32.sh    # voxel denoiser LoRA, r32, 40k steps
bash dataset_toolkits/manifests/seg10k/camera_lora_r32.sh   # camera model LoRA, r32, 20k steps
bash dataset_toolkits/manifests/seg10k/pixel_lora_r64.sh    # pixel denoiser LoRA, r64, 20k steps
```

Each produces a merged LoRA checkpoint under `outputs/runs_seg10k/inference_weights/`
(`voxel_seg10k_lora-r32_best.safetensors`, `camera_seg10k_lora-r32_best.safetensors`,
`pixel_seg10k_lora-r64_best.safetensors` in this project's run).

**Oasis** is fine-tuned with `baselines/finetune_oasis.py`, starting from the static
hudnav-1000ep checkpoint. It expects the **25-dim native-Oasis action layout**, not the raw
Craftium action layout — actions must be built with
`craftium_action_features.augment_actions_to_oasis_native_layout(...)` before being fed in (see
`baselines/compare_oasis_checkpoints_grid.py` for the reference implementation; the fine-tuning
script does this automatically via `--use-oasis-native-action-layout`, which this project's run
used). First build the train/val split, then launch fine-tuning (args recovered from this
project's own checkpoint, which records its exact training config):

```bash
python -m scripts.make_oasis_seg10k_split   # -> outputs/oasis_seg10k_split.json
bash dataset_toolkits/manifests/seg10k/finetune_oasis_seg10k.sh   # single GPU, 20k steps
```

This project's run produced `outputs/finetune_oasis_seg10k/best.pt`.

## 4. Rollout generation on a held-out split

Both models roll out 600 frames, conditioned only on the real action sequence (no autoregressive
action prediction) so generations can be compared frame-for-frame against ground truth:

- **PERSIST**: `bash dataset_toolkits/manifests/eval_fvd/rollouts_seg10k.sh <gpu0,gpu1,...> [batch]`
  — resumable (skips episodes already on disk), retries failed batches, isolates single episodes on
  repeated failure. Produces `XL_<sha256>.mp4`. Defaults to `datasets/seg10k/eval1` and
  `outputs/eval_seg10k/`; override with `DATASET=...` / `OUT_ROOT=...` env vars if your data lives
  elsewhere.
- **Oasis**: `dataset_toolkits/manifests/seg10k/rollout_oasis_seg10k.py --ckpt-path
  outputs/finetune_oasis_seg10k/best.pt --dataset-path <split_path> --output-dir <out>` — shards
  episodes across GPUs via `--shard-index`/`--num-shards` (independent single-GPU processes, no
  DDP needed). Produces `Oasis_<sha256>.mp4`.

Both use the same `<variant>_<sha256>.mp4` naming convention so every downstream scoring script
scores both models with **identical, unmodified code** — no per-model special-casing.

`rollouts_seg10k_static.sh` / `rollout_oasis_seg10k_static.sh` are the same drivers repointed at
each model's *static-dataset-only* checkpoint (PERSIST: `outputs/runs_full29k/inference_weights/`;
Oasis: `outputs/finetune_oasis_luanti_hudnav_1000ep/`) — used for the before/after ablation that
isolates what DynaCraft fine-tuning actually buys each model.

## 5. Evaluation

Run once per model's rollout directory, against the same split's ground truth:

```bash
python -m scripts.score_fvd_videos_bootstrap \
    --dataset-path <split_path> --rollout-dir <rollout_dir> \
    --frame-lengths 200 400 600 --output-dir <out>/fvd --set-name <split> --mode-name <model>

python -m scripts.score_fid_videos_bootstrap \
    --dataset-path <split_path> --rollout-dir <rollout_dir> \
    --frame-lengths 200 400 600 --output-dir <out>/fid --set-name <split> --mode-name <model>

python -m dataset_toolkits.manifests.seg10k.score_global_metrics \
    --dataset-path <split_path> --rollout-dir <rollout_dir> --output-dir <out>/global_metrics
```

- **FVD/FID** are reported with episode-level bootstrap 95% confidence intervals (1000 resamples),
  not bare point estimates — important at ~200-episode eval scale.
- **PSNR/SSIM/LPIPS** measure fidelity to the one *specific* continuation a model should reproduce,
  since both models are conditioned on the real action sequence (FVD/FID alone, being
  distributional, can't catch drift from that one correct trajectory).
- **Agent-tracking metrics** (`dataset_toolkits/manifests/seg10k/agent_tracking_metrics.py`,
  `build_segmenter_dataset.py`, `train_agent_segmenter.py`, `validate_agent_segmenter.py`): since
  neither model is conditioned on other agents' actions, plain pixel/distributional metrics can't
  tell "lost track of an agent" apart from "rendered a different but still plausible world". This
  pipeline trains a binary agent segmenter, runs it on generated rollouts, and reports presence
  recall, hallucination rate, pop-in/pop-out rate, teleport rate, identity consistency, and
  agent-count consistency against the dataset's own ground-truth agent masks (`seg.mp4` +
  `seg_classes.json` — free on real video, no segmenter needed there).

`dataset_toolkits/manifests/seg10k/build_eval_report.py` aggregates all of the above into one
side-by-side results table plus per-frame curve plots.

## Checkpoints

This project's own fine-tuned checkpoints are not in this repo (multi-GB each), but are hosted at
[`lsokoudj/DynaCraft-checkpoints`](https://huggingface.co/lsokoudj/DynaCraft-checkpoints) on
Hugging Face:

```bash
hf download lsokoudj/DynaCraft-checkpoints --local-dir outputs/dynacraft_checkpoints
# persist/voxel_seg10k_lora-r32_best.safetensors  -> outputs/runs_seg10k/inference_weights/
# persist/camera_seg10k_lora-r32_best.safetensors -> outputs/runs_seg10k/inference_weights/
# persist/pixel_seg10k_lora-r64_best.safetensors  -> outputs/runs_seg10k/inference_weights/
# oasis/oasis_seg10k_best.pt                      -> outputs/finetune_oasis_seg10k/best.pt
```

Base/pretrained checkpoints (PERSIST's official weights, Oasis's `oasis500m.safetensors` +
`vit-l-20.safetensors`) are downloaded separately; see `README.md`'s installation section and
`baselines/eval_oasis_zeroshot.py`'s docstring for exact sources.

## Out of scope

This fork also contains an earlier, unrelated baseline track (WorldMem: `baselines/*worldmem*`,
`train_scripts/` has no WorldMem equivalent since it's eval-only here) and an earlier dataset
lineage (`full29k`/`chzhang`, `percool/luanti`) used only to produce the *static* checkpoints this
project fine-tunes from. Neither is part of the DynaCraft pipeline above; they're left in place for
provenance but aren't needed to reproduce this project's results.
