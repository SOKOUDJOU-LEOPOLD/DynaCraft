# Fine-tuning Matrix-Game 3.5 on DynaCraft

This repository holds the code we used to fine-tune the **Matrix-Game 3.5** world model for
our CSCE 689 (Advanced Computer Vision, Texas A&M, Fall 2026) project, *DynaCraft: a
Minecraft-style dataset for tracking dynamic agents in geometry-grounded world models*.

- **DynaCraft** is the dataset we built: 10,000 first-person episodes from the Luanti game
  engine, each with 3 to 10 moving creatures. It is on Hugging Face as
  [`Subarna2026/seg10k`](https://huggingface.co/datasets/Subarna2026/seg10k), and the code
  that generates it is at
  [`subarna-maharjan/dynamic-agent-dataset-generation`](https://github.com/subarna-maharjan/dynamic-agent-dataset-generation).
- **Matrix-Game 3.5** is the world model we fine-tune: given the first frame of a video and the
  camera path, it generates the rest of the video. This repository is built on the
  [official Matrix-Game 3.5 code](https://github.com/Riemann-Dynamics/Matrix-Game-3.5).

Team: Leopold Sokoudjou Gatsing, Subarna Maharjan, Yijie Li.

---

## The problem

World models for Minecraft-style games keep long videos consistent by assuming that nothing
moves except the camera. Matrix-Game 3.5, for example, keeps a 3D memory of what it has
already shown and reuses it when the camera looks back at the same place. That works for
blocks, which never move. It breaks for creatures: they walk, turn, leave the view and come
back, and a creature stored in memory can be redrawn where it no longer stands.

Our question: **given only the first frame and the camera path, can a world model generate 25
seconds (600 frames) of first-person video while keeping the creatures consistent?**

## What we did

1. **Built DynaCraft**, a dataset of first-person episodes with moving creatures and exact
   per-frame records of every creature (see the dataset repository above).
2. **Fine-tuned Matrix-Game 3.5 in two stages**, so the model first learns the look of the game
   and then learns the creatures:

   | Stage | Data | Starts from | Updates | Purpose |
   |---|---|---|---|---|
   | 1 | MoTWorld **hudnav-20k**: 19,545 navigation episodes in the same engine, no creatures | the released base model | 31,637 | learn the Minetest look, the on-screen hotbar (HUD) and the held block |
   | 2 | **DynaCraft** train split: 9,600 episodes with creatures | Stage 1 at update 29,637 | 20,000 | learn moving creatures |

3. **Evaluated** both stages by generating full 25-second videos from the first frame of
   held-out episodes and comparing them with the real recordings, using FVD (a standard
   measure of video realism, lower is better) and per-frame measures such as PSNR.

We fine-tune with **LoRA**: the 5-billion-parameter model stays frozen, and we train small
added weight matrices (rank 64, about 645 MB) inside each of its layers. Training ran on
NVIDIA A100 40 GB GPUs on the TAMU HPRC Grace cluster: about 67 hours for Stage 1 and 34 hours
for Stage 2.

## Results

**DynaCraft eval1** (200 new worlds, creature species seen in training), all models fine-tuned
on DynaCraft. FVD and FID are computed on the first 200, 400 and 600 frames.

| Model | FVD 200 ↓ | FVD 400 ↓ | FVD 600 ↓ | FID 200 ↓ | FID 600 ↓ | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|---|---|---|---|---|---|---|---|---|
| **Matrix-Game 3.5 (ours, Stage 2)** | **107.8** | **118.7** | **133.3** | **29.0** | **29.3** | **13.66** | **0.514** | **0.516** |
| PERSIST | 212.6 | 266.3 | 309.9 | 34.8 | 44.6 | 13.58 | 0.497 | 0.577 |
| Oasis | 531.6 | 763.8 | 872.8 | 87.4 | 136.0 | 11.76 | 0.450 | 0.687 |

Matrix-Game 3.5 is best on every measure and its quality drops the least over the 25 seconds
(FVD +24% from 200 to 600 frames, against +46% for PERSIST and +64% for Oasis). The PERSIST and
Oasis rows come from our teammates' code, which is not in this repository.

**Static benchmarks** (no creatures), FVD at 200 / 400 / 600 frames, computed with
`tools/LeopoldFVD.py`:

| Model | hudnav-20k eval (184 episodes) | PERSIST eval (256 episodes) |
|---|---|---|
| Stage 1, static model (update 31,637) | 128.7 / 163.1 / 184.5 | 131.7 / 151.9 / 178.2 |
| Stage 2, DynaCraft model (update 20,000) | **114.7 / 135.0 / 155.5** | **114.9 / 125.2 / 142.4** |

Training on DynaCraft did not make the model worse on worlds without creatures; it scored
better on both static benchmarks. The hudnav-20k score leaves out the 16 evaluation episodes
we used to watch Stage 1 training.

**What the videos show:** fine-tuning on DynaCraft gives the model a partial sense of moving
creatures, but it does not keep their shapes over long videos. Creatures fade out, and extra
creatures sometimes appear. The full discussion is in our project report.

## Repository map

Everything from the original Matrix-Game 3.5 release is kept as it was (`diffsynth/`,
`examples/`, `frustum/`, `third_party/`, `infer_distilled.py`, `samples/`, `tests/`). What we
added or changed:

| Path | What it does |
|---|---|
| [`finetune.py`](finetune.py) | LoRA fine-tuning: exact resume, learning-rate schedules, validation, multi-node training |
| [`infer.py`](infer.py) | Generate a video from a first frame and a camera path (original, plus LoRA support through `--ckpt`) |
| [`configs/finetune_craftium_first_person.yaml`](configs/finetune_craftium_first_person.yaml) | Training settings shared by every run |
| `tools/craftium_to_matrixgame.py` | Convert recorded game episodes into the model's training format |
| `tools/craftium_depth_da3.py` | Precompute per-frame depth with Depth Anything 3 |
| `tools/craftium_eval_inputs.py` | Write the inputs for generation (first frame, camera path, prompt, real video) |
| `tools/subset_index.py` | Cut a smaller training or validation list from an existing one |
| `tools/merge_lora.py` | Merge trained LoRA weights into the base model |
| `tools/rollout_eval_set.py` | Generate videos for a whole evaluation set with one model load |
| `tools/LeopoldFVD.py` | FVD at 200/400/600 frames, same protocol as the PERSIST baseline |
| `tools/export_episode_video.py`, `tools/log_eval_videos.py`, `tools/make_grid_video.py` | Re-time videos to 24 fps, score PSNR, build side-by-side comparison videos |
| `tools/seg_to_dynamic_masks.py`, `tools/build_subject_refs.py`, `tools/seg_to_yolo_dataset.py` | Our small exploratory trial on separating creatures from the scenery ([docs/DYNAMIC_OBJECTS.md](docs/DYNAMIC_OBJECTS.md)) |
| `tools/build_env.sh` | Build the exact Python environment we used |
| `tools/slurm/` | One Slurm job script per step (written for TAMU HPRC Grace) |
| `splits/` | The episode lists we used for validation |

## How to reproduce the work

Each step has its own guide. Follow them in order:

| Step | Guide | Time (A100 40 GB) |
|---|---|---|
| 1. Environment and model weights | [docs/SETUP.md](docs/SETUP.md) | about 1 hour |
| 2. Download and prepare the datasets | [docs/DATA.md](docs/DATA.md) | about 275 GPU-hours of depth estimation for both datasets |
| 3. Stage 1 and Stage 2 fine-tuning | [FINETUNE.md](FINETUNE.md) | about 142 + 140 GPU-hours |
| 4. Generate videos and compute FVD | [docs/EVALUATION.md](docs/EVALUATION.md) | about 9 minutes per 25-second video |

The commands are Slurm job scripts for the TAMU HPRC Grace cluster (2 × A100 40 GB per node).
On another Slurm cluster, change the `#SBATCH` lines (partition and GPU type) at the top of each
script. On a single machine, each guide also gives the plain Python command a script runs.

**Quick check without training:** after step 1, generate a short video with the released base
model from a bundled sample ([docs/SETUP.md](docs/SETUP.md#4-check-that-it-works)). The original
Matrix-Game 3.5 instructions are kept in
[docs/ORIGINAL_MATRIX_GAME_3.5_README.md](docs/ORIGINAL_MATRIX_GAME_3.5_README.md).

**Trained weights.** Our two LoRA files (static model and DynaCraft model, 645 MB each) are too
large for this repository. Download: *link to be added*. With them, you can skip training and go
straight to step 4.

## Hardware and software

- NVIDIA GPU with at least 40 GB of memory (A100 40 GB used throughout). Training uses one
  video clip per GPU; generation fits in 40 GB.
- Linux, Python 3.10, PyTorch 2.10 with CUDA 12.8 (exact versions in
  [`requirements-lock.txt`](requirements-lock.txt)).
- Disk: about 1.7 TB for both datasets and their depth maps, plus 50 GB of model weights.

## Acknowledgments

Built on [Matrix-Game 3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5) (Apache 2.0
license, kept in [`LICENSE`](LICENSE)), which in turn uses Wan2.2, DiffSynth-Studio and
Depth Anything 3. Static training data: MoTWorld hudnav-20k. Computing resources: Texas A&M
High Performance Research Computing.
