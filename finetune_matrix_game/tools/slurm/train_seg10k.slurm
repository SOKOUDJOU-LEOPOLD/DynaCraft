#!/bin/bash
# LoRA fine-tune of the Matrix-Game-3.5 base first-person model on seg10k, on
# 2 nodes x 2 A100 (4 clips per update), starting from the hudnav-20k LoRA.
# Validates on 50 unseen (val/) and 50 seen (val_seen/) episodes; build those
# indexes first with tools/subset_index.py.
#
#   sbatch --account=<acct> tools/slurm/train_seg10k.slurm
#   # resume exactly, on the same number of GPUs (same W&B run continues):
#   RESUME_CKPT=outputs/finetune/<run> sbatch --account=<acct> tools/slurm/train_seg10k.slurm
#
# Env overrides: MAX_STEPS (20000), LR_WARMUP (200), LR_DECAY_STEPS (MAX_STEPS -
# LR_WARMUP), GRAD_ACCUM (1; clips per update = GPUs x GRAD_ACCUM), CKPT_MIN (30),
# VAL_MIN (60), VAL_DRAWS (1), HEIGHT/WIDTH (352/640), DATA_ROOT, VAL_INDEX,
# VAL_EXTRA (NAME=PATH, empty for none), TRAIN_INDEX, INIT_LORA, RUN_NAME, RESUME_CKPT, EXTRA.
#
# hudnav-20k decay-only continuation from the finished LoRA:
#   DATA_ROOT=data/hudnav20k_mg VAL_INDEX=data/hudnav20k_mg/val16/index.sqlite \
#   VAL_EXTRA= VAL_DRAWS=2 MAX_STEPS=2000 LR_WARMUP=100 RUN_NAME=<run> \
#   EXTRA="--learning_rate 5e-5" sbatch --account=<acct> --time=05:00:00 ...
#SBATCH --job-name=mg35-seg10k
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:2
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=180G
#SBATCH --time=4-00:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"

MAX_STEPS=${MAX_STEPS:-20000}
LR_WARMUP=${LR_WARMUP:-200}
LR_DECAY_STEPS=${LR_DECAY_STEPS:-$((MAX_STEPS - LR_WARMUP))}
GRAD_ACCUM=${GRAD_ACCUM:-1}
HEIGHT=${HEIGHT:-352}
WIDTH=${WIDTH:-640}
DATA_ROOT=${DATA_ROOT:-data/seg10k_mg}
VAL_INDEX=${VAL_INDEX:-$DATA_ROOT/unseen50/index.sqlite}
VAL_EXTRA=${VAL_EXTRA-seen=$DATA_ROOT/seen50/index.sqlite}
INIT_LORA=${INIT_LORA:-outputs/finetune/hudnav20k_352p_lora/checkpoints/step-0029637/weights.safetensors}
TRAIN_INDEX=${TRAIN_INDEX:-$DATA_ROOT/train/index.sqlite}
read -r -a EXTRA_ARR <<< "${EXTRA:-}"
EXTRA_VAL_ARG=()
if [ -n "$VAL_EXTRA" ]; then EXTRA_VAL_ARG=(--extra_val "$VAL_EXTRA"); fi

# compute nodes reach W&B only through HPRC's proxy
WANDB_MODE_ARG=()
if module load WebProxy 2>/dev/null; then WANDB_MODE_ARG=(--wandb_mode online); fi

# one epoch = every indexed training episode once (summed over GPUs)
N_TRAIN=$(python3 -c "import sqlite3,sys; c=sqlite3.connect(sys.argv[1]); \
print(c.execute('select count(*) from records where scan_error is null').fetchone()[0])" "$TRAIN_INDEX")
echo "[train] $N_TRAIN training episodes indexed, $SLURM_JOB_NUM_NODES nodes"

# ---- run directory / resume -------------------------------------------------
START_ARGS=(--lora_checkpoint "$INIT_LORA")
if [ -n "${RESUME_CKPT:-}" ] && [ -d "$RESUME_CKPT/checkpoints" ]; then
  # a run directory: resume from its newest complete checkpoint
  RESUME_CKPT=$(ls -d "$RESUME_CKPT"/checkpoints/step-[0-9]* 2>/dev/null | grep -v '\.tmp$' | sort | tail -1)
  [ -n "$RESUME_CKPT" ] || { echo "[train] no complete checkpoint to resume"; exit 1; }
fi
if [ -n "${RESUME_CKPT:-}" ]; then
  RUN_NAME=$(basename "$(dirname "$(dirname "$(realpath "$RESUME_CKPT")")")")
  START_ARGS=(--resume_ckpt "$RESUME_CKPT")
  echo "[train] resuming $RUN_NAME from $RESUME_CKPT"
else
  RUN_NAME=${RUN_NAME:-seg10k_${HEIGHT}p_lora_init-hudnav20k-step29637_${SLURM_JOB_ID}}
fi

export MG35_MAIN_IP MG35_MAIN_PORT
MG35_MAIN_IP=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MG35_MAIN_PORT=$((29500 + SLURM_JOB_ID % 1000))

srun --kill-on-bad-exit=1 bash tools/slurm/train_seg10k_node.sh \
    --config configs/finetune_craftium_first_person.yaml \
    --dataset_index_path "$TRAIN_INDEX" \
    --val_index "$VAL_INDEX" "${EXTRA_VAL_ARG[@]}" \
    --height "$HEIGHT" --width "$WIDTH" \
    --log_dir_name "$RUN_NAME" --wandb_run_name "$RUN_NAME" "${WANDB_MODE_ARG[@]}" \
    --steps_per_epoch "$N_TRAIN" --num_epochs 1000 --save_steps 0 \
    --gradient_accumulation_steps "$GRAD_ACCUM" \
    --max_train_steps "$MAX_STEPS" --lr_warmup_steps "$LR_WARMUP" \
    --lr_schedule cosine --lr_decay_start "$LR_WARMUP" --lr_decay_steps "$LR_DECAY_STEPS" --lr_min 1e-5 \
    --ckpt_every_minutes "${CKPT_MIN:-30}" --val_every_minutes "${VAL_MIN:-60}" \
    --val_draws_per_episode "${VAL_DRAWS:-1}" --log_every 10 --dataset_num_workers 4 \
    --no_epoch_weights "${START_ARGS[@]}" "${EXTRA_ARR[@]}"
echo "[train] done -> outputs/finetune/$RUN_NAME"
