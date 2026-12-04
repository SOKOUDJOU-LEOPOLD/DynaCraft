# Fine-tuning guide

This guide trains the two models described in the [README](README.md): a **static model**
(Stage 1, on hudnav-20k) and a **DynaCraft model** (Stage 2, on DynaCraft, starting from the
static model). Before starting, finish [docs/SETUP.md](docs/SETUP.md) (environment and model
weights) and [docs/DATA.md](docs/DATA.md) (datasets converted, depth computed, indexes built).

Replace `<acct>` in every command with your Slurm account.

## How training works

**What is trained.** The released Matrix-Game 3.5 base model (first-person) stays frozen. We
add LoRA weights, small low-rank matrices of rank 64, to the attention (query, key, value,
output) and feed-forward layers of every transformer block, and train only those. They are
kept in 32-bit floats while the model itself runs in 16-bit (bfloat16) to save memory.

**One training example.** The data loader picks an episode and a random starting point in it,
and takes one clean frame plus the next 84 frames. The 84 frames are compressed by the model's
video encoder into 21 latent frames, noise is added at a random level, and the model learns to
remove it. This is the same flow-matching objective the model was originally trained with. In
9 of every 10 examples the model also receives its 3D memory: patches of earlier frames,
placed in 3D using the precomputed depth and the camera poses, and projected into the current
view. In the remaining examples memory is turned off, so the model also learns to work without
it. Every episode uses the same short text prompt describing a first-person Minetest scene.

**Batch size.** Each GPU processes one clip per step, because every clip comes with a
different amount of memory and clips cannot be stacked. A larger batch comes from more GPUs,
or from gradient accumulation (adding up several steps before each update).

**Validation.** Every hour (or 90 minutes), training pauses to compute the same loss on
held-out episodes with fixed random choices, so the number is comparable over time. It is
only comparable between runs on the **same number of GPUs**: the fixed choices depend on how
episodes are split across GPUs.

**Checkpoints and resuming.** Every 30 minutes a full checkpoint is written to
`outputs/finetune/<run>/checkpoints/step-NNNNNNN/`: the LoRA weights, the optimizer state, the
learning-rate schedule, the random number generator states and the position in the data. A
job that is stopped (for example by the cluster's time limit) resumes exactly where it was, and
the curves continue in the same Weights & Biases run. Each checkpoint is about 1.9 GB;
`weights.safetensors` inside it (645 MB) is the LoRA you use for generation.

**Training settings** shared by every run are in
[`configs/finetune_craftium_first_person.yaml`](configs/finetune_craftium_first_person.yaml):
640×352 resolution, AdamW with weight decay 0.01, gradient checkpointing, bfloat16.

## Stage 1: static model (hudnav-20k)

Stage 1 teaches the model the look of the game: Minetest textures and lighting, the hotbar at
the bottom of the screen, and the block held in the lower-right corner. It trains on the
19,545 hudnav-20k training episodes and validates on the first 16 hudnav-20k evaluation
episodes (`val16`), two draws each. It runs on one node with two A100 GPUs.

We ran it in four phases. To reproduce our static model exactly, run all four in order; each
continues from the last.

### Phase 1a: updates 0 to 20,000, constant learning rate

```bash
RUN_NAME=hudnav20k_352p_lora sbatch --account=<acct> tools/slurm/train_hudnav20k.slurm
```

The learning rate warms up over 200 updates and then stays at 1e-4. 2 clips per update (one
per GPU). About 30 hours. The validation loss falls from 0.2505 to 0.2164 in the first 1,000
updates, then slowly to about 0.2029 at 20,000, with little change after 13,000.

The default time limit is 2 days. If the job stops early, resume it the same way as in
Phase 1b with `MAX_STEPS=20000`.

### Phase 1b: updates 20,000 to 25,637, same learning rate

```bash
MAX_STEPS=25637 RESUME_CKPT=outputs/finetune/hudnav20k_352p_lora \
  sbatch --account=<acct> tools/slurm/train_hudnav20k.slurm
```

`RESUME_CKPT` can be a run folder (the newest complete checkpoint is used) or one checkpoint
folder. The validation loss stays near 0.2025: the model has stopped improving at this
learning rate. (We originally asked for 40,000 updates and stopped the job at 25,637.)

### Phase 1c: updates 25,637 to 29,637, learning rate decay

```bash
MAX_STEPS=29637 RESUME_CKPT=outputs/finetune/hudnav20k_352p_lora \
EXTRA="--lr_schedule cosine --lr_decay_start 25637 --lr_decay_steps 4000 --lr_min 1e-5 --gradient_accumulation_steps 4" \
  sbatch --account=<acct> tools/slurm/train_hudnav20k.slurm
```

The learning rate now falls smoothly (a cosine curve) from 1e-4 to 1e-5 over 4,000 updates, and
each update adds up 4 steps (8 clips), which makes the updates less noisy. About 24 hours. The
validation loss drops to 0.2011. **The checkpoint at update 29,637 is where Stage 2 starts.**

### Phase 1d: 2,000 more updates, weights in 32-bit

```bash
DATA_ROOT=data/hudnav20k_mg VAL_INDEX=data/hudnav20k_mg/val16/index.sqlite VAL_EXTRA= VAL_DRAWS=2 \
MAX_STEPS=2000 LR_WARMUP=100 RUN_NAME=hudnav20k_352p_lora_decay_from29637 \
INIT_LORA=outputs/finetune/hudnav20k_352p_lora/checkpoints/step-0029637/weights.safetensors \
EXTRA="--learning_rate 5e-5" \
  sbatch --account=<acct> --time=05:00:00 tools/slurm/train_seg10k.slurm
```

This uses the two-node script (4 GPUs, 4 clips per update) on hudnav-20k data: a fresh
optimizer, 100 warm-up updates to 5e-5, then cosine decay to 1e-5. About 3.5 hours.

Why this phase exists: during Phases 1a to 1c, the LoRA weights themselves were stored in
16-bit floats (bfloat16). A bfloat16 number keeps only about 2 to 3 significant digits, so an
update smaller than about 1/500 of a weight's size is rounded away, and at low learning rates
most weights stopped changing. We fixed `finetune.py` to keep trainable weights in 32-bit (the code you have
already includes the fix) and ran this phase to see what was lost. The validation loss moved
only from 0.1934 to 0.1931, so very little. (The loss is lower than in Phase 1c only because
this run used 4 GPUs instead of 2; see "Validation" above.)

**Result:** `outputs/finetune/hudnav20k_352p_lora_decay_from29637/checkpoints/step-0002000/weights.safetensors`
is the final static model (update 31,637 in total).

**Shortcut:** if you only need a static model and not our exact one, Phase 1a alone gives most
of the gain, and Phase 1c adds the rest.

## Stage 2: DynaCraft model

Stage 2 continues from the Stage 1 LoRA at update 29,637 and trains on the 9,600 DynaCraft
training episodes, which contain moving creatures. It runs on two nodes with two A100 GPUs each
(4 clips per update) for 20,000 updates: 200 warm-up updates, then cosine decay from 1e-4 to
1e-5. Every hour it validates on 50 DynaCraft eval1 episodes (`val/loss`, new worlds) and on 50
training episodes (`val_seen/loss`). About 34 hours.

```bash
RUN_NAME=seg10k_352p_lora sbatch --account=<acct> tools/slurm/train_seg10k.slurm
```

The defaults of `train_seg10k.slurm` are exactly the settings we used. It needs these indexes
from [docs/DATA.md](docs/DATA.md): `data/seg10k_mg/train/index.sqlite`,
`data/seg10k_mg/unseen50/index.sqlite` and `data/seg10k_mg/seen50/index.sqlite` (`seg10k` is
DynaCraft's name on Hugging Face). To resume after a stop:

```bash
RESUME_CKPT=outputs/finetune/seg10k_352p_lora sbatch --account=<acct> tools/slurm/train_seg10k.slurm
```

Resume on the same number of nodes and GPUs, so that the data order and validation stay the
same.

**What to expect:** `val/loss` falls steadily from 0.1818 to 0.1692 and `val_seen/loss` from
0.2003 to 0.1884. Unlike Stage 1 there is no large early drop: the model already knows the game's
look from Stage 1 and spends this stage on the creatures. The loss is still falling slowly at
20,000, so a longer run may help.

**Result:** `outputs/finetune/seg10k_352p_lora/checkpoints/step-0020000/weights.safetensors` is
the DynaCraft model used in our results.

### Options of the two-node script

All are environment variables set in front of `sbatch`:

| Variable | Default | Meaning |
|---|---|---|
| `MAX_STEPS` | 20000 | total updates |
| `LR_WARMUP` | 200 | warm-up updates |
| `LR_DECAY_STEPS` | `MAX_STEPS - LR_WARMUP` | length of the cosine decay (to 1e-5) |
| `GRAD_ACCUM` | 1 | steps added up per update (clips per update = GPUs × this) |
| `CKPT_MIN` / `VAL_MIN` | 30 / 60 | minutes between checkpoints / validations |
| `VAL_DRAWS` | 1 | validation draws per episode |
| `DATA_ROOT` | `data/seg10k_mg` | dataset folder |
| `TRAIN_INDEX` | `$DATA_ROOT/train/index.sqlite` | training episodes |
| `VAL_INDEX` | `$DATA_ROOT/unseen50/index.sqlite` | validation episodes (`val/loss`) |
| `VAL_EXTRA` | `seen=$DATA_ROOT/seen50/index.sqlite` | a second validation set; empty to disable |
| `INIT_LORA` | Stage 1 at 29,637 | LoRA weights to start from |
| `RUN_NAME` | from the job ID | output folder name and W&B run name |
| `RESUME_CKPT` | none | run folder or checkpoint to resume exactly |
| `EXTRA` | none | more `finetune.py` options, e.g. `--learning_rate 5e-5` |

## Training without Slurm

On one machine with GPUs, activate the environment (see [docs/SETUP.md](docs/SETUP.md)) and
run `finetune.py` through `accelerate`. Stage 2 on 4 GPUs, for example:

```bash
python -m accelerate.commands.launch --num_processes 4 --mixed_precision bf16 finetune.py \
    --config configs/finetune_craftium_first_person.yaml \
    --dataset_index_path data/seg10k_mg/train/index.sqlite \
    --val_index data/seg10k_mg/unseen50/index.sqlite --extra_val seen=data/seg10k_mg/seen50/index.sqlite \
    --lora_checkpoint outputs/finetune/hudnav20k_352p_lora/checkpoints/step-0029637/weights.safetensors \
    --height 352 --width 640 --log_dir_name seg10k_352p_lora --wandb_run_name seg10k_352p_lora \
    --steps_per_epoch 9600 --num_epochs 1000 --save_steps 0 --no_epoch_weights \
    --max_train_steps 20000 --lr_warmup_steps 200 \
    --lr_schedule cosine --lr_decay_start 200 --lr_decay_steps 19800 --lr_min 1e-5 \
    --ckpt_every_minutes 30 --val_every_minutes 60 --val_draws_per_episode 1 --log_every 10
```

`--steps_per_epoch` is the number of training episodes. The training-specific options are
described at the top of [`finetune.py`](finetune.py); every other option is a model or dataset
setting from the config file.

## Monitoring

Losses go to [Weights & Biases](https://wandb.ai) when the job can reach the internet (on TAMU
HPRC through the `WebProxy` module, which the scripts load) and you are logged in
(`wandb login`). Otherwise they are saved offline under `outputs/finetune/<run>/wandb/`
(upload later with `wandb sync`). They are also written to
`outputs/finetune/<run>/train_log.jsonl`. Logged values:

- `train/loss`: loss of each update. It jumps around a lot because every clip has a different
  noise level; watch `train/loss_avg100` instead.
- `val/loss`, `val_seen/loss`: validation losses, the numbers to compare.
- `train/lr`: the learning rate.
- `train/skipped_updates`: updates skipped because the loss was not a finite number (should stay 0).

## Practical notes

- **Memory.** An A100 40 GB is enough. The text encoder (11 GB) stays on the CPU and its
  outputs are cached.
- **Speed.** About 5.5 seconds per update on 2 GPUs and 6.2 seconds on 4 GPUs (2 nodes), plus
  a pause of about 2 minutes when data-loading workers start.
- **Weights for generation.** Use `checkpoints/step-NNNNNNN/weights.safetensors` with
  [docs/EVALUATION.md](docs/EVALUATION.md); the LoRA is merged into the base model automatically.
- **Sanity check on one episode.** `tools/slurm/overfit_one_episode.slurm` trains on a single
  episode and generates it again. It is a quick way to see that everything runs before a long
  job; this is how we checked the pipeline at the start.
