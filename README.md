# DynaCraft: A Minecraft-Style Dataset for Tracking Dynamic Agents in Geometry-Grounded World Models

CSCE 689 (Advanced Computer Vision) — Texas A&M University, Fall 2026
Leopold Sokoudjou, Subarna Maharjan, Yijie Li

Most Minecraft-style world models are trained and evaluated on worlds with no other moving
agents in them. DynaCraft asks a different question: if a world model is given a player's
action sequence but is never told what the *other* creatures in the scene are going to do, can
it still render them believably — keep them present, keep their identity consistent, avoid
teleporting or popping them in and out of existence? We built a 10,000-episode dataset with 3-10
autonomous creatures per level to let world models be trained and scored on exactly this
problem, and fine-tuned three existing world models (PERSIST, Oasis, Matrix-Game 3.5) on it to
show that fine-tuning alone narrows but does not close the gap — architectural changes are
needed to track agents a model does not control.

Project page: https://dynacraft-webpage.leopoldgatsing.workers.dev/
Dataset: [`Subarna2026/seg10k`](https://huggingface.co/datasets/Subarna2026/seg10k) on Hugging Face
Fine-tuned checkpoints (PERSIST + Oasis): [`lsokoudj/DynaCraft-checkpoints`](https://huggingface.co/lsokoudj/DynaCraft-checkpoints)
on Hugging Face. Matrix-Game 3.5's fine-tuned checkpoint is not yet hosted here — see
[`finetune_matrix_game/README.md`](finetune_matrix_game/README.md) for its own checkpoint sources.

## Dataset preview

Raw ego-camera footage with autonomous creatures DynaCraft adds to world-model training:

<table>
<tr>
<td><a href="assets/gt_samples/gt_485897991.mp4"><img src="assets/gt_samples/gt_485897991.gif" width="220"></a><br><sub>cave_spider, dog, stray, zombie_horse</sub></td>
<td><a href="assets/gt_samples/gt_21444910.mp4"><img src="assets/gt_samples/gt_21444910.gif" width="220"></a><br><sub>baby_husk, llama, sheep, stray</sub></td>
<td><a href="assets/gt_samples/gt_256222253.mp4"><img src="assets/gt_samples/gt_256222253.gif" width="220"></a><br><sub>baby_husk, piglin_brute, silverfish, stray, zombie_horse</sub></td>
</tr>
<tr>
<td><a href="assets/gt_samples/gt_689292032.mp4"><img src="assets/gt_samples/gt_689292032.gif" width="220"></a><br><sub>baby_husk, iron_golem, llama, piglin_brute, stray, villager_zombie, zoglin, zombie_horse</sub></td>
<td><a href="assets/gt_samples/gt_976953962.mp4"><img src="assets/gt_samples/gt_976953962.gif" width="220"></a><br><sub>cat, cave_spider, ominous_banner, rabbit, spider, vindicator</sub></td>
<td><a href="assets/gt_samples/gt_368416950.mp4"><img src="assets/gt_samples/gt_368416950.gif" width="220"></a><br><sub>iron_golem, witherskeleton, donkey, rabbit</sub></td>
</tr>
<tr>
<td><a href="assets/gt_samples/gt_525422213.mp4"><img src="assets/gt_samples/gt_525422213.gif" width="220"></a><br><sub>zoglin, villager_zombie, chicken, witherskeleton, cave_spider, endermite</sub></td>
<td><a href="assets/gt_samples/gt_1333273224.mp4"><img src="assets/gt_samples/gt_1333273224.gif" width="220"></a><br><sub>sheep, witherskeleton, zombified_piglin, spider, ocelot, piglin_brute</sub></td>
<td><a href="assets/gt_samples/gt_1285867233.mp4"><img src="assets/gt_samples/gt_1285867233.gif" width="220"></a><br><sub>zoglin, llama</sub></td>
</tr>
</table>

More qualitative results (ground truth vs. PERSIST/Oasis/Matrix-Game rollouts) are on the
[project page](https://dynacraft-webpage.leopoldgatsing.workers.dev/).

## Repository layout

This repo assembles the three pieces of the project, each of which was developed and version
-controlled separately during the project, into one place:

| Folder | What it is | Upstream |
|---|---|---|
| [`dataset_generation/`](dataset_generation/) | Headless Craftium/Luanti pipeline that generates DynaCraft: a navigating player agent plus 3-10 autonomous creatures per level, with full per-frame ground truth (RGB, segmentation, agent pose/velocity/collision boxes). This is what produced `seg10k`. | [`subarna-maharjan/dynamic-agent-dataset-generation`](https://github.com/subarna-maharjan/dynamic-agent-dataset-generation) |
| [`finetune_matrix_game/`](finetune_matrix_game/) | Fine-tunes [Matrix-Game 3.5](https://github.com/Riemann-Dynamics/Matrix-Game-3.5) on DynaCraft (LoRA, two stages: static hudnav-20k, then DynaCraft). | [`subarna-maharjan/matrix-game-3.5-dynacraft`](https://github.com/subarna-maharjan/matrix-game-3.5-dynacraft) |
| [`finetune_persist_oasis/`](finetune_persist_oasis/) | Fork of the official [PERSIST](https://francelico.github.io/persist.github.io/) codebase, extended with (a) PERSIST's own LoRA fine-tuning on DynaCraft and (b) a from-scratch Oasis fine-tuning + rollout + evaluation pipeline (`baselines/finetune_oasis*.py`), both trained and scored on the same DynaCraft splits. | [`SOKOUDJOU-LEOPOLD/PERSIST`](https://github.com/SOKOUDJOU-LEOPOLD/PERSIST) |

Each folder keeps its own README/docs describing setup, data format, and how to run that
component standalone. See [`finetune_persist_oasis/DYNACRAFT.md`](finetune_persist_oasis/DYNACRAFT.md)
specifically for the PERSIST/Oasis DynaCraft workflow (preprocessing, fine-tuning, rollout
generation, and the FVD/FID/PSNR/SSIM/LPIPS evaluation pipeline) — the rest of that folder is the
inherited upstream PERSIST codebase (model code, pipelines, the original paper's README.md).

## Results summary

All three models fine-tuned on the same DynaCraft training split, evaluated on the same held-out
`eval1` split (episodes with creatures neither model was conditioned on). Full tables and
qualitative rollouts are on the [project page](https://dynacraft-webpage.leopoldgatsing.workers.dev/).

| Metric (600 frames) | Matrix-Game 3.5 | PERSIST | Oasis |
|---|---|---|---|
| FVD ↓ | **133.3** | 309.9 | 872.8 |
| FID ↓ | **29.3** | 44.6 | 136.0 |
| PSNR (dB) ↑ | **13.66** | 13.58 | 11.76 |
| SSIM ↑ | **0.514** | 0.497 | 0.450 |
| LPIPS ↓ | **0.516** | 0.577 | 0.687 |

Matrix-Game 3.5 leads on every metric, but all three models still lose track of agents they
don't control well before 600 frames — motivating the case for new architectures, not just more
fine-tuning, in future work.
