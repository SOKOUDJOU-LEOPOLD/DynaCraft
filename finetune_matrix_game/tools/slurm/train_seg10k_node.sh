#!/bin/bash
# One node's share of a multi-node finetune.py run; train_seg10k.slurm starts
# this once per node with srun. Arguments are passed on to finetune.py.
set -euo pipefail
source tools/slurm/lib_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | sed "s/^/[$(hostname -s)] /"
NGPU=$(nvidia-smi -L | wc -l)

"$PY" -m accelerate.commands.launch \
    --num_processes $((NGPU * SLURM_JOB_NUM_NODES)) \
    --num_machines "$SLURM_JOB_NUM_NODES" --machine_rank "$SLURM_NODEID" \
    --main_process_ip "$MG35_MAIN_IP" --main_process_port "$MG35_MAIN_PORT" \
    --mixed_precision bf16 \
    finetune.py "$@"
