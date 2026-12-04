# Exploratory trial: keeping creatures out of the memory

This is a small side experiment, not part of our main results. We report it because it did not
work and the reasons are useful.

## Idea

Matrix-Game 3.5 keeps a 3D memory of earlier frames and treats everything in it as static
scenery. Creatures are not static: if a creature is stored in memory, the model can redraw it
later where it no longer stands. The same happens to the screen overlays (the hotbar and the
held block), which move with the camera rather than with the world.

The released code already contains two mechanisms for this, made for its third-person mode:

- **Memory filtering:** pixels covered by a moving object are left out when frames are written
  into memory (`--dynamic_object_mask_filter` during training, `--validation_dynamic_object_filter`
  during generation).
- **Reference tokens:** a few cut-out pictures of the main character are given to the model as
  extra inputs so it can keep the character's appearance (`--dataset_type da3_video_subject_ref`).

We tried both on first-person DynaCraft, at small scale: 100 training episodes, 2,000 updates.

## Steps

```bash
# 1. HUDseg: segmentation videos of DynaCraft that also label the hotbar (hud) and the held block
sbatch --account=<acct> tools/slurm/download_hf_repo.slurm Subarna2026/HUDseg data/HUDseg dataset

# 2. per-frame masks of creatures, hotbar and held block -> scenes/<id>/objects/dynamic_masks.jsonl
sbatch --account=<acct> tools/slurm/build_dynamic_masks.slurm data/seg10k_mg/unseen200/scenes
sbatch --account=<acct> tools/slurm/build_dynamic_masks.slurm data/seg10k_mg/train/scenes --ids splits/seg10k_seen200_ids.txt

# 3. up to 8 cut-out pictures of each episode's target creature -> scenes/<id>/objects/protagonist_refs/
sbatch --account=<acct> tools/slurm/build_subject_refs.slurm data/seg10k_mg/unseen200/scenes
sbatch --account=<acct> tools/slurm/build_subject_refs.slurm data/seg10k_mg/train/scenes --ids splits/seg10k_seen200_ids.txt

# 4. a 100-episode training list
python3 tools/subset_index.py --src data/seg10k_mg/train/index.sqlite \
    --ids splits/seg10k_seen200_ids.txt --first 100 --out data/seg10k_mg/train100/index.sqlite

# 5. a YOLO segmentation model that finds the same three classes in *generated* frames,
#    where no ground-truth masks exist (trained on 300 training episodes, checked on 100 eval2)
sbatch --account=<acct> tools/slurm/build_yolo_addon.slurm     # installs ultralytics into a small add-on
sbatch --account=<acct> tools/slurm/train_yolo_seg.slurm       # -> outputs/yolo_seg/seg10k/weights/best.pt

# 6. fine-tune 2,000 updates from the Stage 2 model, with memory filtering and reference tokens
MAX_STEPS=2000 LR_WARMUP=100 RUN_NAME=dynacraft_objects_train100 \
INIT_LORA=outputs/finetune/seg10k_352p_lora/checkpoints/step-0020000/weights.safetensors \
TRAIN_INDEX=data/seg10k_mg/train100/index.sqlite \
EXTRA="--learning_rate 5e-5 --steps_per_epoch 8000 --dataset_type da3_video_subject_ref \
--dynamic_object_mask_filter --dynamic_object_mask_dilate_latent 1 --train_prompt_dropout_prob 0.1 \
--mosaic_train_schedule interval3:0,interval1:8,nomosaic:2" \
  sbatch --account=<acct> --time=06:00:00 tools/slurm/train_seg10k.slurm

# 7. generate with the YOLO memory filter (works with any model, including the Stage 2 model)
SET=dynacraft_eval1 MODEL=dynacraft_yolo LORA=<weights.safetensors> NUM_CHUNKS=13 YOLO_ADDON=1 \
GEN_EXTRA="--validation_dynamic_object_filter --validation_dynamic_object_yolo_model outputs/yolo_seg/seg10k/weights/best.pt --validation_dynamic_object_classes creature,wielded_item,hud" \
  sbatch --account=<acct> --array=0-12 tools/slurm/rollout_eval_set.slurm
```

`--steps_per_epoch 8000` stops the data loader from restarting its workers every 100 samples,
which costs about 2 minutes each time.

How the masks are made: HUDseg colours each pixel by class. Every pixel is assigned to the
nearest class colour, and each creature or overlay class becomes one mask per frame, stored in
compressed (run-length) form. In context frames only creatures are erased; the hotbar and the
held block stay visible because they are always on screen (a one-line change in
`examples/wanvideo/pipeline/mosaic/module_materialize.py`).

## Results

- The YOLO model finds the held block and the hotbar reliably (mask mAP50-95 of 0.98 and 0.76 on
  eval2) and creatures less reliably (0.50).
- After 2,000 updates the validation loss moved only from 0.1745 to 0.1732 on 50 eval1 episodes.
- On one eval1 episode, the PSNR of a 25-second video was 14.81 for the Stage 2 model with no
  aids, 15.22 for the same model with reference pictures and the YOLO filter, and 14.02 for the
  model after this trial with the same aids.

## Why we did not use it

- **The reference pictures break our protocol.** They are cut from the real video of the whole
  episode, so they show the model what the creature looks like later on. Our evaluation gives
  the model only the first frame.
- **Too small to tell.** 100 episodes is too few, and only one creature per episode gets
  reference pictures.
- **The YOLO memory filter is still a fair idea.** It uses only frames the model generated
  itself. Testing it on a full evaluation set (step 7, with and without the filter, then FVD) is
  the natural next experiment.
