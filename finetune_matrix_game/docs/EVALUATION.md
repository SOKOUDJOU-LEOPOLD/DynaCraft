# Evaluation: generating videos and scoring them

We evaluate a model by giving it **only the first frame** of a held-out episode, the episode's
recorded camera path and the text prompt, letting it generate the whole 25-second video, and
comparing the result with the real recording.

Before starting: model weights from [SETUP.md](SETUP.md), evaluation inputs from
[DATA.md](DATA.md#evaluation-sets-inputs-for-generation), and trained LoRA weights from
[FINETUNE.md](../FINETUNE.md):

| Name used below | Weights |
|---|---|
| `static` | `outputs/finetune/hudnav20k_352p_lora_decay_from29637/checkpoints/step-0002000/weights.safetensors` (Stage 1, update 31,637) |
| `dynacraft` | `outputs/finetune/seg10k_352p_lora/checkpoints/step-0020000/weights.safetensors` (Stage 2, update 20,000) |

## How a video is generated

1. The LoRA weights are added into the base model's weights (`tools/merge_lora.py`), giving a
   single model file. This happens automatically in every script.
2. The model generates the video in **8 blocks of 84 frames** (672 frames), each block
   conditioned on the frames before it and on the camera pose of every frame. After each block,
   its frames are given depth by Depth Anything 3 and added to the 3D memory used by later blocks.
   Each block takes 25 denoising steps with a guidance scale of 5.0, at 640×352.
3. The first 600 frames, which line up frame by frame with the real recording, are saved at 24
   fps, both at 640×352 and resized to the recording's 640×360
   (`result_600f_24fps.mp4`, `result_600f_24fps_640x360.mp4`).

One video takes about 9 minutes on an A100 40 GB (plus about 3 minutes of start-up per job).

## One episode

```bash
E=data/dynacraft_eval1_mg/eval_inputs/<episode id>
python infer.py --person first --num-blocks 8 --height 352 --width 640 \
    --image $E/input.png --camera $E/camera.npz --prompt-file $E/prompt.txt \
    --ckpt <merged model> --output outputs/one_episode --name dynacraft
python tools/export_episode_video.py --src outputs/one_episode/first_person/dynacraft/result.mp4 \
    --frames 600 --size 640x360
```

`--ckpt` takes a full model file; make one with
`python tools/merge_lora.py --base checkpoints/first-person.safetensors --lora <weights.safetensors> --out <merged model>`
(about 10 GB). On Slurm, `tools/slurm/generate_full_episode.slurm` does all of this, plus a
side-by-side video with the real recording and its PSNR:

```bash
DATA=<converted root with one scene> OUT=outputs/one_episode \
  sbatch --account=<acct> tools/slurm/generate_full_episode.slurm dynacraft <weights.safetensors> --height 352 --width 640
```

## A whole evaluation set

`tools/slurm/rollout_eval_set.slurm` loads the model once per job and generates a share of the
episodes in a row. With `NUM_CHUNKS=13`, each of 13 jobs does about 16 episodes (about 2.5 hours):

```bash
SET=dynacraft_eval1 MODEL=dynacraft \
LORA=outputs/finetune/seg10k_352p_lora/checkpoints/step-0020000/weights.safetensors \
NUM_CHUNKS=13 sbatch --account=<acct> --array=0-12 tools/slurm/rollout_eval_set.slurm
```

- Input: `data/<SET>_mg/eval_inputs/`. Output: `outputs/fvd_rollouts/<SET>/<MODEL>/<episode id>/`.
- Finished episodes are skipped, so a failed or stopped job can be submitted again.
- Never run two jobs with the same `SET`, `MODEL` and chunk at the same time: they share a work
  folder.
- To list or fill in episodes that are still missing, one GPU job per episode:
  ```bash
  SET=dynacraft_eval1 MODEL=dynacraft LORA=<weights.safetensors> DRY_RUN=1 bash tools/slurm/rollout_missing.sh
  SET=dynacraft_eval1 MODEL=dynacraft LORA=<weights.safetensors> bash tools/slurm/rollout_missing.sh --account=<acct>
  ```
- The same for the released models without fine-tuning (base and real-time distilled), for
  comparison:
  ```bash
  SET=dynacraft_eval1 sbatch --account=<acct> --time=1-00:00:00 tools/slurm/rollout_base_distilled.slurm
  ```

Without Slurm, run the Python program directly; it takes `--chunk I --num-chunks N` to split a set
over several GPUs:

```bash
python tools/rollout_eval_set.py --eval-inputs data/dynacraft_eval1_mg/eval_inputs \
    --out outputs/fvd_rollouts/dynacraft_eval1/dynacraft --ckpt <merged model> -- --height 352 --width 640
```

## FVD

FVD (Fréchet Video Distance) compares the statistics of generated and real video clips, as
described by a video-classification network (I3D). Lower is better. We use exactly the protocol
of our PERSIST baseline, so the numbers can be compared across models:

- The I3D network is StyleGAN-V's `i3d_torchscript.pt` (its checksum is verified at load time).
- For a horizon of L frames (200, 400 and 600), the first L frames of each generated video and
  of its real recording are cut into non-overlapping 16-frame clips.
- Frames are resized so the short side is 224 pixels, then center-cropped to 224×224.
- FVD@L is the distance between all real clips and all generated clips. For a 200-episode set:
  2,400 clips at 200 frames, 7,400 at 600.

```bash
SET=dynacraft_eval1 MODELS="static dynacraft" sbatch --account=<acct> tools/slurm/LeopoldFVD.slurm
# -> outputs/leopold_fvd/dynacraft_eval1/all/<model>/fvd.json and per_episode.csv
```

Options: `EXCLUDE=<file>` drops the episodes listed in a file, `EPISODES=<file>` scores only
those listed, `TAG=<name>` names the output subfolder, and `SELF_TEST=1` first checks the scorer:
it scores one half of the real videos against the other half, which gives the noise floor of
the measurement for that many clips (about 124 for 200 episodes × 160 frames), and real videos
against random noise, which must give a very large value. The I3D features of every video are
cached, so a rerun takes a few minutes per model.

**hudnav-20k eval:** 16 of its 200 episodes were used to validate Stage 1 training. Leave them
out to score only unseen episodes:

```bash
ls data/hudnav20k_mg/val16/scenes > data/hudnav_eval_mg/val16_overlap.txt
SET=hudnav_eval MODELS="static dynacraft" EXCLUDE=data/hudnav_eval_mg/val16_overlap.txt TAG=no_val16 \
  sbatch --account=<acct> tools/slurm/LeopoldFVD.slurm
```

## PSNR and side-by-side videos

`tools/log_eval_videos.py` puts the real recording and any number of generated videos side by
side (or in a grid), each labelled, and prints the PSNR of each against the real recording
(frame 0, the input frame itself, is not counted):

```bash
G=outputs/fvd_rollouts/dynacraft_eval1; E=<episode id>
python tools/log_eval_videos.py --run-dir outputs/compare/$E --gt data/dynacraft_eval1_mg/eval_inputs/$E/gt.mp4 \
    --video static=$G/static/$E/result.mp4 --video dynacraft=$G/dynacraft/$E/result.mp4 --cols 3 --tag compare
# -> outputs/compare/<E>/compare_side_by_side.mp4 and compare_scores.json
```

PSNR on a single episode varies by about ±0.2 dB between random seeds, so compare models on many
episodes. The FID, SSIM and LPIPS numbers in our report were computed with our teammates'
evaluation scripts, which are not part of this repository.
