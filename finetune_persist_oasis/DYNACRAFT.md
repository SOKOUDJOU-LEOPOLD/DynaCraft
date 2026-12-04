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

## 1. Preprocessing `seg10k` for PERSIST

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

## 2. Fine-tuning

**PERSIST** (LoRA on the voxel denoiser, pixel denoiser, and camera model, starting from the
pretrained base checkpoints) uses the existing upstream training scripts, unchanged:

```bash
python -m train_scripts.train_diffuser_voxel   ...  # voxel denoiser LoRA
python -m train_scripts.train_diffuser_pixel    ...  # pixel denoiser LoRA
python -m train_scripts.train_transformer_camera ... # camera model LoRA
```

Each produces a merged LoRA checkpoint under `outputs/runs_seg10k/inference_weights/`
(`voxel_seg10k_lora-r32_best.safetensors`, `camera_seg10k_lora-r32_best.safetensors`,
`pixel_seg10k_lora-r64_best.safetensors` in this project's run). See `docs/` for this project's
training-run notes and hyperparameters.

**Oasis** is fine-tuned with `baselines/finetune_oasis.py`. It expects the **25-dim native-Oasis
action layout**, not the raw Craftium action layout — actions must be built with
`craftium_action_features.augment_actions_to_oasis_native_layout(...)` before being fed in (see
`baselines/compare_oasis_checkpoints_grid.py` for the reference implementation). The DynaCraft
-fine-tuned checkpoint in this project's run is `outputs/finetune_oasis_seg10k/best.pt`.

`scripts/make_oasis_seg10k_split.py` builds the train/val split file used for this fine-tuning run.

## 3. Rollout generation on a held-out split

Both models roll out 600 frames, conditioned only on the real action sequence (no autoregressive
action prediction) so generations can be compared frame-for-frame against ground truth:

- **PERSIST**: `dataset_toolkits/manifests/eval_fvd/rollouts_seg10k.sh <gpu0,gpu1,...> [batch]` —
  resumable (skips episodes already on disk), retries failed batches, isolates single episodes on
  repeated failure. Produces `XL_<sha256>.mp4`.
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

## 4. Evaluation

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
