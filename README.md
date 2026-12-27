# BasisFlow

**BasisFlow: Accelerating Flow Matching Model via Global Temporal-Basis Distillation**

Yunxiang Liu<sup>1</sup>, Shuai Fu<sup>1</sup>, Zicheng Duan<sup>1</sup>, Yiping Ji<sup>1</sup>, Chang Dong<sup>1</sup>, Lishan Yang<sup>1</sup>, Lin Xiu<sup>2</sup>, Johan Verjans<sup>1</sup>, Zhibin Liao<sup>1</sup>

<sup>1</sup>Australian Institute for Machine Learning (AIML), Adelaide University &nbsp;·&nbsp; <sup>2</sup>Shanghai Jiao Tong University

Official implementation · [arXiv:2612.12152](https://arxiv.org/abs/2612.12152) · [Weights 🤗](https://huggingface.co/a1233646/BasisFlow) · [Project page](https://iclaude1998.github.io/Basis-Flow/)

<p align="center">
  <img src="assets/overview.png" width="100%" alt="BasisFlow overview">
</p>

**(a)** Prior few-step distillation methods. **(b)** Along a teacher sampling trajectory the velocity is
well described by its initial value plus a few *global* time functions shared by all prompts and noises:
`v(t) ≈ v0 + Σ_k a_k φ_k(t)`. Only the coefficient fields `a_k` are specific to a sample; integrating the
expansion reconstructs the teacher's states. **(c)** BasisFlow distils these coefficients: at each sampling
anchor the student predicts `(v0, a1..a4)` in one forward pass and the frozen basis integrates the velocity
analytically to the next anchor.
([vector version](assets/overview.pdf))

## Overview

- **Global temporal basis.** The basis is the uncentred, time-weighted temporal PCA of the velocity
  residual `v(t) − v0` over teacher trajectories. For SANA-1.6B, four basis functions capture 98.5 % of
  the residual energy of the 5,000 fit trajectories.
- **Student.** The frozen pretrained backbone with LoRA adapters and a small trajectory head predicts
  `q = (v0, a1, a2, a3, a4)`. The state at any later time follows in closed form,
  `x_r = x_t − (t − r) · B(t, r) q`, so a 4-NFE sampler evaluates the student at four anchors and a 1-NFE
  sampler once. No classifier-free guidance is used at inference.
- **Training.** A multi-interval equation loss (`L_multi`) compares the prediction with the teacher's mean
  velocity over several intervals of the trajectory and, for the 4-NFE student, an endpoint loss corrects
  the endpoint read from every sampling anchor; an image-space adversarial loss (`L_GAN`) with a frozen
  vision-foundation-model discriminator is added in the last stage.

## Results

4-NFE students distilled from SANA-1.6B (Table 1 of the paper; BasisFlow is the `sana_4step` task of this
repository). Metrics ending in `-T` use the teacher's outputs as the reference; LPIPS-T pairs outputs by
prompt and initial noise; FID on COCO uses real images; KID-T is scaled by 10³. Rank is the mean of a
method's metric ranks within the dataset. Speed is milliseconds per image on one RTX 5090. Baseline scores
are re-evaluated where available; bold marks the best value in each column.

**LAION-Aesthetic held-out (5K prompts)**

| Method | NFE | Speed (ms) ↓ | FID-T ↓ | KID-T ↓ | CMMD-T ↓ | LPIPS-T ↓ | Rank ↓ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| SDXL-Lightning | 4 | 475 | 25.39 | 7.396 | 0.1682 | 0.563 | 7.00 |
| LADD | 4 | 471 | 21.37 | 3.928 | 0.1266 | 0.667 | 6.50 |
| AYF (FastGen) | 4 | 473 | 14.87 | 1.950 | 0.0538 | 0.475 | 4.00 |
| MFD | 4 | 464 | 23.19 | 6.205 | 0.2206 | 0.528 | 6.50 |
| SenseFlow | 4 | 474 | 14.88 | 2.376 | 0.0413 | 0.643 | 5.00 |
| DMD2 | 4 | 473 | 12.96 | 1.164 | 0.0323 | 0.647 | 4.00 |
| π-Flow | 4 | 547 | **10.91** | 0.966 | 0.0228 | **0.380** | **1.50** |
| **BasisFlow (ours)** | 4 | **460** | 11.27 | **0.740** | **0.0135** | 0.402 | **1.50** |

**COCO 2014 (30K prompts)**

| Method | FID-T ↓ | FID ↓ | KID-T ↓ | CMMD-T ↓ | LPIPS-T ↓ | Rank ↓ |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| SDXL-Lightning | 13.58 | 20.00 | 4.436 | 0.1536 | 0.566 | 5.40 |
| LADD | 9.00 | 23.41 | 1.909 | 0.0574 | 0.656 | 6.00 |
| AYF (FastGen) | 15.36 | 19.03 | 5.435 | 0.1388 | 0.498 | 5.00 |
| MFD | 23.46 | 24.88 | 10.571 | 0.4615 | 0.577 | 7.40 |
| SenseFlow | 6.11 | 20.61 | 1.151 | 0.0509 | 0.643 | 4.80 |
| DMD2 | 4.16 | 21.19 | **0.444** | 0.0193 | 0.641 | 3.80 |
| π-Flow | **3.18** | 19.58 | 0.464 | **0.0165** | **0.415** | **1.80** |
| **BasisFlow (ours)** | 4.05 | **18.60** | 0.451 | 0.0181 | 0.437 | **1.80** |

Ablations of the loss terms, the supervised intervals and the number of basis functions are in the paper.

## What this repository contains

| | |
|---|---|
| ✅ | SANA-1.6B (1024 px) distillation, 4-NFE and 1-NFE students |
| ✅ | Sampling from a distilled student |
| ✅ | The full preparation pipeline: basis extraction, interval design, teacher targets (precomputed corpus or computed online) |
| ✅ | A backbone interface for applying the method to other flow-matching models |
| ✅ | The evaluation of the paper: distances to the teacher (Table 1) and image scores (Table 5) |
| ⬜ | SD3.5 / FLUX.2 backbones — not included yet |

## Installation

Python 3.10, CUDA 12.8 wheels. Training uses two GPUs.

```bash
conda create -n basisflow python=3.10 -y && conda activate basisflow
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
```

## Assets

Two environment variables tell the code where things live (both can also be passed on the command line
as `paths.asset_root=...` and `paths.run_root=...`):

```bash
export BASISFLOW_ASSET_ROOT=/path/to/assets     # models and frozen artifacts, layout below
export BASISFLOW_RUN_ROOT=/path/to/runs         # one folder per training run
```

| Under `$BASISFLOW_ASSET_ROOT` | What | Source |
|---|---|---|
| `Sana_1600M_1024px_BF16_diffusers/` | pretrained SANA-1.6B, teacher and student trunk | Hugging Face `Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers` |
| `dinov2_vitl14/model.safetensors` | discriminator feature network | Hugging Face `timm/vit_large_patch14_dinov2.lvd142m` |
| `clip-vit-large-patch14/` | text embedding of the discriminator | Hugging Face `openai/clip-vit-large-patch14` |
| `pca_basis.npz` | the frozen temporal basis | Hugging Face [`a1233646/BasisFlow`](https://huggingface.co/a1233646/BasisFlow), or `basis_extraction.py` |
| `oracle_coeff_corpus_v1/` | training samples and their teacher targets | not released (537 GB): `teacher_corpus.py step=manifest` and train with `corpus.mode=online`, or collect it with `teacher_corpus.py` |

Shipped in [`assets/`](assets): the interval design of the equation loss, the fixed evaluation sets, the
list of excluded training samples and the caption rows reserved for the basis fit.

The preparation scripts additionally read the training caption table, expected at
`dataset/labels_cleaned.tsv` (one record per line: `<image name> <TAB> <caption> <TAB> <aesthetic score> <TAB> <url>`;
see [`configs/prompts/`](configs/prompts) for other formats). It is not needed for sampling.

`python main.py task=sana_4step mode=check` lists anything that is missing.

## Sampling

With the released weights ([Hugging Face `a1233646/BasisFlow`](https://huggingface.co/a1233646/BasisFlow):
the EMA weights of the LoRA adapters and the trajectory head of the 12k-update 4-NFE and 1-NFE students,
547 MB each; SANA-1.6B itself comes from its own repository):

```bash
hf download a1233646/BasisFlow pca_basis.npz --local-dir $BASISFLOW_ASSET_ROOT
hf download a1233646/BasisFlow basisflow_sana_4step.safetensors basisflow_sana_1step.safetensors --local-dir weights
python evaluation.py task=sana_4step inference.checkpoint=weights/basisflow_sana_4step.safetensors \
    inference.prompt="a red fox in the snow"
python evaluation.py task=sana_1step inference.checkpoint=weights/basisflow_sana_1step.safetensors \
    inference.prompts_file=prompts.txt inference.seed=42
```

The released 4-NFE weights were trained with an earlier recipe and are not the model evaluated in the paper; see
the note under [Training](#training).

`inference.checkpoint` also takes a training checkpoint folder (`<run folder>/checkpoints/checkpoint-s012000-d018000`);
without it the latest checkpoint of the task's run folder is used. EMA weights are the default
(`inference.weights=raw` for the raw ones of a training checkpoint). Image `i` starts from the noise of seed
`inference.seed + i`; PNGs and a `samples.json` are written to `<run folder>/samples`
(`inference.out_dir` to change it). `inference.export=<file>.safetensors` writes the EMA weights of a
training checkpoint in the released format instead of sampling.

## Evaluation

[`benchmark.py`](benchmark.py) evaluates a distilled student against its 50-step teacher the way the paper
does: both draw the same 5,000 LAION-Aesthetic held-out and 30,000 COCO 2014 prompts from the same start
noises, and two rounds of metrics compare the images.

| | Metrics | Paper |
|---|---|---|
| Round 1 | FID-T, KID-T, CMMD-T and LPIPS-T to the teacher's images, FID to the real COCO photographs, milliseconds per image | Table 1 |
| Round 2 | Aesthetic Score, PickScore, HPSv2, ImageReward, UnifiedReward, CLIPScore, VQAScore, TerraVis | Table 5 (appendix) |

The metrics need other package versions than training. They run in two environments of their own, which
`benchmark.py` starts by itself:

```bash
conda create -n basisflow-metrics python=3.10 -y && conda activate basisflow-metrics
pip install -r metrics/requirements/metrics.txt && pip install --no-deps image-reward==1.5
export BASISFLOW_METRICS_PYTHON=$(which python)

conda create -n basisflow-judges python=3.13 -y && conda activate basisflow-judges      # vLLM: UnifiedReward, TerraVis
pip install -r metrics/requirements/judges.txt
pip install --no-deps "terravis @ git+https://github.com/ShyFoo/TerraVis.git@25ea5797e11b05206e10e4ba5a421905abf19699"
export BASISFLOW_JUDGES_PYTHON=$(which python)
```

Then, in the main environment, with a checkpoint trained by this code (the released 4-NFE weights run as well,
but they are not the model of the paper's tables, see the note under [Training](#training)):

```bash
python benchmark.py step=prepare                                  # metric models, about 110 GB, all pinned
CKPT=$BASISFLOW_RUN_ROOT/sana_4step_12kg18kd/checkpoints/checkpoint-s012000-d018000    # or exported weights
python benchmark.py task=sana_4step inference.checkpoint=$CKPT limit=8          # smoke test, about 20 minutes
python benchmark.py task=sana_4step inference.checkpoint=$CKPT 'gpus=[0,1]'     # the full evaluation
```

- **Data.** The prompts are in [`assets/benchmark/`](assets/benchmark); the noise seed of an image is a hash of
  its number and prompt. Prompts and seeds are the ones of the paper's BasisFlow row, and the images are made
  one at a time, as they were for it. The photographs for FID are expected in `$BASISFLOW_ASSET_ROOT/coco`
  (`paths.coco_images`): either `val2014/` of COCO 2014, or `train2017/` and `val2017/` of COCO 2017, which
  hold the same files.
- **Output.** `$BASISFLOW_RUN_ROOT/benchmark/<name>/table1.md`, `table5.md` and `results.json` (unrounded).
  The tables repeat the rows printed in the paper and add the evaluated student, ranked in the place of the
  paper's BasisFlow row. Use a different `name=...` for every checkpoint; the teacher's images and scores are
  shared by all of them.
- **Parts.** `step=images|speed|round1|round2|tables` runs one step, `datasets=heldout` one dataset, and
  `skip=terravis` or `'skip=[terravis,unifiedreward]'` leaves metrics out.
- **Resuming.** Start the same command again: finished images and results are never recomputed.
- **Cost.** Seconds per image on one RTX PRO 6000 (300 W): teacher 3.2, 4-NFE student 0.7, TerraVis 2.5 to 3
  (it asks its judge more than 20 questions per image), UnifiedReward 0.4, VQAScore 0.13, the five other scores
  together 0.13. Both datasets take about 100 GPU hours for the first student and about 40 for every further
  one, because the teacher's part is kept; more than half of that is TerraVis. The images of one model fill
  67 GB. The judge of TerraVis, Gemma 4 31B, needs a GPU with about 80 GB (tested on 96 GB); VQAScore needs
  45 GB of main memory per GPU while it loads.

## Training

```bash
python main.py task=sana_4step mode=preview     # print the schedule; loads nothing
python main.py task=sana_4step                  # 4-NFE student
python main.py task=sana_1step                  # 1-NFE student
```

Both tasks make 12,000 student and 18,000 discriminator optimizer updates:

| Student updates | 4-NFE (`sana_4step`) | 1-NFE (`sana_1step`) |
|---|---|---|
| 0 → 8,500 | four-anchor supervision from the first update: 0.375 · `L_multi` (E2–E5) + 0.375 · endpoint loss | equation loss (E1–E5) |
| at 4,000 | new optimizer, new EMA and a new learning-rate warm-up; the weights go on | – |
| at 8,500 | 500 discriminator-only warm-up updates | 500 discriminator-only warm-up updates |
| 8,500 → 12,000 | four-anchor supervision + adversarial loss | equation loss + adversarial loss |

The adversarial weight ramps from 0 to 2 over 1,000 updates, with 5 discriminator updates per student
update. A 4-NFE update uses 24 paired teacher trajectories, 6 per sampling anchor; a 1-NFE update uses 32.
Both run on 2 GPUs with 4 gradient micro-batches each; the backbone is frozen in bf16, LoRA and head are
trained in fp32.

`sana_4step` is the recipe of the BasisFlow model in the paper's tables. The code counts time from `t = 1` at the
noise to `t = 0` at the data, the paper in the opposite direction:

$$t_{\mathrm{paper}} = 1 - t_{\mathrm{code}}$$

The adversarial term of a sampling anchor is weighted by

$$\alpha = (1 - t_{\mathrm{code}})^2 = t_{\mathrm{paper}}^2$$

which gives 0, 1/16, 1/4 and 9/16 from the first anchor (the noise) to the last. Two details of this recipe
differ from the text of the paper: the paper prints the weight as `(t_m − 1)²`, the opposite order, and it does
not mention that optimizer, EMA and learning rates restart at update 4,000.

> **Released weights.** The 4-NFE checkpoint on Hugging Face was trained with an earlier version of this
> recipe and is not the model evaluated in the paper, so its results need not match the paper's tables. Its
> first 4,000 updates trained the one-step prediction only (equation loss E1–E5); the updates after them used
> E1–E5 instead of E2–E5 and added an intra-segment guidance loss on 8 extra samples. The 1-NFE recipe has
> not changed.

All hyper-parameters are in
[`configs/config.yaml`](configs/config.yaml) and [`configs/task/`](configs/task); any value can be
overridden on the command line (Hydra).

**Run folder.** `$BASISFLOW_RUN_ROOT/<run_name>/` holds the frozen configuration (`config.yaml`),
checkpoints (`checkpoints/checkpoint-s<student>-d<discriminator>/`, every 1,000 updates), per-update
logs (`logs/trace.jsonl`), fixed-set evaluations (`eval/`) and side-by-side previews against the teacher
(`previews/`).

**Resuming.** Run the same command again: training continues from the latest checkpoint with identical
parameters, optimizer state, random streams and data order. `SIGUSR1` / `SIGTERM` (or a file named `STOP`
in the run folder) makes the trainer checkpoint at the next update and exit with code 75. A run folder is
bound to its recipe and refuses a different one.

**Logging.** Weights & Biases is configured through `WANDB_MODE`, `WANDB_ENTITY`, `WANDB_PROJECT` and
`WANDB_NAME`; `train.wandb=false` turns it off.

## Teacher targets: offline or online

Every training sample is a caption with its own start noise; the student is supervised with a summary of
the teacher's 50-step trajectory from that noise. `corpus.mode` chooses where the summary comes from:

| | `corpus.mode=offline` (default) | `corpus.mode=online` |
|---|---|---|
| Teacher targets | read from the precomputed corpus | computed by the frozen teacher when a sample is drawn |
| Preparation | `python teacher_corpus.py` (one trajectory per caption row; about 1.2 MB per sample; the 537 GB corpus of the paper is not released) | `python teacher_corpus.py step=manifest` (CPU, seconds) |
| Training cost | none extra | one teacher trajectory per paired sample |

```bash
python main.py task=sana_4step corpus.mode=online
python main.py task=sana_4step corpus.mode=online corpus.compile_teacher=max-autotune-no-cudagraphs
```

Both modes share the sample manifest and the same code path for the targets, the training loop is
identical, and a run may switch mode when it resumes. Online mode is meant for getting started on a new
model without building a corpus first; for a full-length run it costs about as much teacher compute as
the corpus itself (a trajectory takes about 3 s on an RTX PRO 6000, and a 12k-update run draws about
150k–200k of them per GPU). `corpus.compile_teacher` compiles the teacher with `torch.compile` and makes a
trajectory about 1.5× faster after a few minutes of compilation.

## Applying BasisFlow to another model

Everything model specific lives behind one interface. To add a model:

1. Implement [`models/backbones/<name>.py`](models/backbones) — how the network, text encoder and latent
   decoder are loaded and called, and the teacher's reference sampler (time grid, guidance, update rule).
   [`sana.py`](models/backbones/sana.py) is the reference; [`base.py`](models/backbones/base.py) documents
   the interface.
2. Describe it in `configs/backbone/<name>.yaml` (see [`sana.yaml`](configs/backbone/sana.yaml)) and add
   a task file that selects it.
3. Build its frozen artifacts and train:

```bash
python basis_extraction.py backbone=<name>     # prompts -> teacher trajectories -> temporal basis
python interval_design.py  backbone=<name>     # interval ends of the equation loss (CPU, about a minute)
python teacher_corpus.py   backbone=<name> step=manifest      # + step=collect for offline mode
python main.py task=<name>_4step corpus.mode=online
```

Trajectory collection is resumable (finished shards are never recomputed) and can be split over GPUs:

```bash
python basis_extraction.py step=collect collect.num_workers=2 collect.worker=0 collect.device=cuda:0
python basis_extraction.py step=collect collect.num_workers=2 collect.worker=1 collect.device=cuda:1
python basis_extraction.py step=fit
```

The basis is the root of a model's artifacts: the interval design and the teacher targets are computed
from it, and the trainer refuses a corpus that was built on a different basis (`basis_sha256`).

## Repository layout

```
main.py               select a task, freeze its configuration, launch / resume training
train.py              the distillation loop (one process per GPU)
evaluation.py         sampling from a distilled student
benchmark.py          the paper's evaluation of a student: images, speed, both rounds of metrics, tables
basis_extraction.py   global temporal basis: manifest -> teacher trajectories -> weighted temporal PCA
interval_design.py    interval ends and read-out matrix of the equation loss
teacher_corpus.py     training samples and their teacher targets (offline corpus / online manifest)
configs/              Hydra configuration: config.yaml (method), backbone/ (model), task/ (schedule), prompts/
models/               backbones/ (model interface + SANA), student, trajectory head, teacher, discriminator
loss/                 multi_interval.py (L_multi), trajectory.py (endpoint), adversarial.py (L_GAN)
metrics/              the metrics behind benchmark.py, one module each, and requirements/ of their environments
utils/                temporal basis and analytic integration, schedule, data, checkpoints, logging
assets/               interval design, evaluation sets, exclusion lists, benchmark prompts, figures
third_party/SenseFlow the discriminator implementation (Apache-2.0)
```

## Notes on conventions and reproducibility

- **Time direction.** In the code time runs from `t = 1` (noise) to `t = 0` (data); the 4-NFE anchors are
  `1 → 0.75 → 0.5 → 0.25 → 0`. The figure plots sampling progress in the opposite direction, from noise
  at 0 to data at 1.
- **Precision.** The teacher runs entirely in bf16, including its time grid and Euler updates, and its
  trajectories define the targets. bf16 results are not bitwise portable across GPU models, and 50
  sampling steps amplify the difference, so targets recomputed on other hardware (or with a compiled
  teacher) are not bitwise those of the corpus the released students were trained on — per-sample
  coefficients move by around 10 %.
- **Regenerating artifacts.** The preparation scripts reproduce the released sample manifests exactly on
  any machine. The basis file and the interval design are reproduced exactly from the same teacher
  trajectories; on hardware where the trajectories differ, regenerate basis, interval design and corpus
  together and set `basis_sha256` to the new basis.
- **Determinism.** Data assignment is a pure function of the update index and checkpoints store every random
  stream, so a resumed run continues with the same samples and noise. The 1-NFE task runs with
  `torch.use_deterministic_algorithms(True)`. The 4-NFE task runs without it, as the model of the paper did;
  the backward pass of PyTorch's fused attention kernels is then not deterministic, and two runs can differ
  by rounding.

## Acknowledgements

This code builds on [SANA](https://github.com/NVlabs/Sana) (teacher and student backbone),
[SenseFlow](third_party/SenseFlow) (discriminator, vendored under its Apache-2.0 license),
DINOv2 and CLIP (frozen feature networks), and the diffusers, PEFT and Hydra libraries. The evaluation runs
the code or weights of [pytorch-fid](https://github.com/mseitzer/pytorch-fid),
[CMMD](https://github.com/google-research/google-research/tree/master/cmmd),
[LPIPS](https://github.com/richzhang/PerceptualSimilarity),
[the LAION aesthetic predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor),
[PickScore](https://github.com/yuvalkirstain/PickScore), [HPSv2](https://github.com/tgxs002/HPSv2),
[ImageReward](https://github.com/zai-org/ImageReward),
[UnifiedReward](https://github.com/CodeGoat24/UnifiedReward),
[VQAScore](https://github.com/linzhiqiu/t2v_metrics) and [TerraVis](https://github.com/ShyFoo/TerraVis); its
COCO prompt list is the one of [GigaGAN](https://github.com/mingukkang/GigaGAN) and
[DMD2](https://github.com/tianweiy/DMD2). Model weights and the caption data remain under their own licenses.

## License

The code is released under the [MIT License](LICENSE); [`third_party/SenseFlow`](third_party/SenseFlow)
keeps its Apache-2.0 license. The released weights are MIT-licensed as well. They are adapters on top of
SANA-1.6B (Apache-2.0), whose text encoder Gemma-2 is distributed under the Gemma Terms of Use; using the
weights requires both.

## Citation

```bibtex
@article{liu2026basisflow,
  title   = {BasisFlow: Accelerating Flow Matching Model via Global Temporal-Basis Distillation},
  author  = {Liu, Yunxiang and Fu, Shuai and Duan, Zicheng and Ji, Yiping and Dong, Chang and
             Yang, Lishan and Xiu, Lin and Verjans, Johan and Liao, Zhibin},
  journal = {arXiv preprint arXiv:2612.12152},
  year    = {2026}
}
```
