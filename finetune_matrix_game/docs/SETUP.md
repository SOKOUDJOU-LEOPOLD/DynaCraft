# Setup: environment and model weights

All commands run from the repository root.

## 1. Python environment

Every script uses one Python 3.10 environment with fixed package versions
([`requirements-lock.txt`](../requirements-lock.txt), PyTorch 2.10 for CUDA 12.8).
`tools/build_env.sh` builds it with [uv](https://docs.astral.sh/uv/) (installed automatically if
missing) at `/tmp/mg35_env`, then packs it into `.cache/env/mg35_env.tar`:

```bash
# on a Slurm cluster (TAMU HPRC: runs on a CPU node, ~10-30 minutes)
sbatch --account=<acct> tools/slurm/build_env.slurm

# or directly on a machine with internet access
bash tools/build_env.sh
```

**Why a packed file?** The environment has about 42,000 files, more than a typical cluster
scratch quota allows. Each Slurm job therefore unpacks the tar to the compute node's local
`/tmp` at start-up (`tools/slurm/lib_env.sh`, about 1 minute) and removes it when the last job
on that node ends. The environment's internal paths are absolute, so it always lives at
`/tmp/mg35_env`.

**On a single machine**, skip the tar and use the environment in place:

```bash
source /tmp/mg35_env/venv/bin/activate     # after bash tools/build_env.sh
```

(If you prefer conda: create a Python 3.10 environment, then
`pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128`
and `pip install -r requirements-lock.txt`.)

## 2. Model weights

Download into `checkpoints/` (about 50 GB). With the environment active:

```bash
# Matrix-Game 3.5 base model (the model we fine-tune)
hf download RiemannDynamics/Matrix-Game-3.5-Base --local-dir checkpoints/Matrix-Game-3.5-Base
ln -s Matrix-Game-3.5-Base/first-person.safetensors checkpoints/first-person.safetensors

# Wan2.2-TI2V-5B: text encoder, video encoder/decoder (VAE) and tokenizer the model builds on
hf download Wan-AI/Wan2.2-TI2V-5B --exclude "assets/*" "examples/*" --local-dir checkpoints/Wan2.2-TI2V-5B

# Depth Anything 3: depth estimation for the 3D memory
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 --local-dir checkpoints/DA3NESTED-GIANT-LARGE-1.1

# Optional: the released real-time (distilled) model, only for the baseline comparison
hf download RiemannDynamics/Matrix-Game-3.5-Distilled --local-dir checkpoints/Matrix-Game-3.5-Distilled
ln -s Matrix-Game-3.5-Distilled/first-person.safetensors checkpoints/distilled-first-person.safetensors
```

For FVD (evaluation only), the I3D video network used by StyleGAN-V and by the PERSIST baseline:

```bash
mkdir -p checkpoints/fvd
curl -L -o checkpoints/fvd/i3d_torchscript.pt "https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1"
sha256sum checkpoints/fvd/i3d_torchscript.pt   # bec6519f66ea534e953026b4ae2c65553c17bf105611c746d904657e5860a5e2
```

Expected layout:

```
checkpoints/
├── first-person.safetensors          -> Matrix-Game-3.5-Base/first-person.safetensors
├── Matrix-Game-3.5-Base/
├── Wan2.2-TI2V-5B/
├── DA3NESTED-GIANT-LARGE-1.1/
└── fvd/i3d_torchscript.pt
```

## 3. Hugging Face and Weights & Biases logins

- The hudnav-20k (`percool/luanti`) and DynaCraft (`Subarna2026/seg10k`) datasets require
  access approval: request it on each Hugging Face page, then
  `hf auth login` (the download scripts read the saved token and never print it).
- Training curves go to Weights & Biases if you run `wandb login`; without it they are kept
  offline (see [FINETUNE.md](../FINETUNE.md#monitoring)).

## 4. Check that it works

Generate 1 block (84 frames) from one of the bundled samples with the released base model, on a
GPU node (about 3 minutes):

```bash
python infer.py --person first --num-blocks 1 \
    --image samples/first_person/case_0/input.png \
    --camera samples/first_person/case_0/camera.npz \
    --prompt-file samples/first_person/case_0/prompt.txt \
    --output outputs/setup_check --name base
# -> outputs/setup_check/first_person/base/result.mp4
```

## Running on another cluster

The job scripts in `tools/slurm/` were written for TAMU HPRC Grace (nodes with 2 × A100 40 GB,
partitions `gpu` and `medium`). On another Slurm cluster, edit the `#SBATCH` lines at the top
of each script: the partition names, the GPU request (`--gres=gpu:a100:N`) and memory. Lines such
as `module load WebProxy` and `showquota` are specific to TAMU and are skipped automatically
elsewhere.
