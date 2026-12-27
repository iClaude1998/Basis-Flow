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
are re-evaluated where available; bold marks the best value in each column. The BasisFlow rows belong to a checkpoint that
is not among the released weights, see [Available Checkpoints](#available-checkpoints).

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
| ✅ | The evaluation of the paper: FID-T against published teacher statistics, all of Table 1 (distances to the teacher) and Table 5 (image scores) |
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
| `Sana_1600M_1024px_BF16_diffusers/` | pretrained SANA-1.6B, teacher and student trunk | Hugging Face `Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers`, revision `e2b3c0cb`; the [Quick Start](#quick-start-reproducing-fid-t) has the command |
| `dinov2_vitl14/model.safetensors` | discriminator feature network | Hugging Face `timm/vit_large_patch14_dinov2.lvd142m` |
| `clip-vit-large-patch14/` | text embedding of the discriminator | Hugging Face `openai/clip-vit-large-patch14` |
| `pca_basis.npz` | the frozen temporal basis | Hugging Face [`a1233646/BasisFlow`](https://huggingface.co/a1233646/BasisFlow), or `basis_extraction.py` |
| `oracle_coeff_corpus_v1/` | training samples and their teacher targets | not released (537 GB): `teacher_corpus.py step=manifest` and train with `corpus.mode=online`, or collect it with `teacher_corpus.py` |

Shipped in [`assets/`](assets): the interval design of the equation loss, the list of excluded training samples and
the caption rows that were used to fit and check the basis.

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
[Available Checkpoints](#available-checkpoints).

`inference.checkpoint` also takes a training checkpoint folder (`<run folder>/checkpoints/checkpoint-s012000-d018000`);
without it the latest checkpoint of the task's run folder is used. EMA weights are the default
(`inference.weights=raw` for the raw ones of a training checkpoint). Image `i` starts from the noise of seed
`inference.seed + i`; the images are written to `<run folder>/samples` as PNG files and listed in `samples.jsonl` there
(`inference.out_dir` to change the folder). `inference.export=<file>.safetensors` writes the EMA weights of a
training checkpoint in the released format instead of sampling.

## Evaluation

[`benchmark.py`](benchmark.py) evaluates a distilled student the way the paper does. The student and its teacher,
50-step SANA-1.6B, draw the same images: the same prompts, each from the same initial noise. The metrics then compare
the two sets. A preset selects what is measured, and with it what you have to install and download:

| `preset=` | Measures | Environments | Downloads |
|---|---|---|---|
| `smoke` | FID-T of 8 images per dataset. A functional test, not a result | main | 0.1 GB |
| `fid_t` | FID-T | main | 0.2 GB |
| `table1` | FID-T, KID-T, CMMD-T, LPIPS-T, FID on COCO, time per image | main, `metrics` | 2 GB, and the COCO photographs |
| `table5` | eight image scores of student and teacher | `metrics`, `judges` | 113 GB |
| `all` | both tables (default) | all three | all of the above |

Every preset also needs the base model (12.9 GB) and a student checkpoint. To check FID-T, one environment and one GPU
are enough; start with the [Quick Start](#quick-start-reproducing-fid-t).

### Available Checkpoints

| Checkpoint | Where | LAION FID-T | COCO FID-T | COCO FID |
|---|---|---:|---:|---:|
| Paper 4-NFE EMA (Tables 1 and 5) | not released | 11.27 | 4.05 | 18.60 |
| Released 4-NFE EMA, `basisflow_sana_4step.safetensors` | [Hugging Face](https://huggingface.co/a1233646/BasisFlow) | not measured | not measured | not measured |
| Released 1-NFE EMA, `basisflow_sana_1step.safetensors` | [Hugging Face](https://huggingface.co/a1233646/BasisFlow) | 13.90 | 11.29 | 19.52 |

**The released 4-NFE weights are not the checkpoint of the paper.** They were trained with an earlier configuration (see
[Training](#training)), so do not expect them to give the numbers in the first row. We have no measurement for them that
follows the protocol below. To aim for the paper's numbers, train `task=sana_4step`, which is the recipe of the paper's
checkpoint, and evaluate the result.

The 1-NFE row is our own evaluation of exactly the released file, with the prompts, noise and teacher statistics
described below. The paper reports no 1-NFE results.

SHA-256 of the released files, which every result file repeats: `442d746254f4f4fc35be3229cc49798bc1eb9ca3eb49a9928bd1adf6e801b8a8`
(4-NFE) and `fb5ee3d4dea7ec1842cf418b0cb3b2259a851d4f8b6bf75538adadda6af6232b` (1-NFE).

### Quick Start: Reproducing FID-T

Everything runs in the main environment.

```bash
# 1. Environment (the one of "Installation")
conda create -n basisflow python=3.10 -y && conda activate basisflow
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt

# 2. Where models and results are kept
export BASISFLOW_ASSET_ROOT=/path/to/assets
export BASISFLOW_RUN_ROOT=/path/to/runs

# 3. SANA-1.6B at the revision of our experiments, the released students and the temporal basis
hf download Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers \
    --revision e2b3c0cbffebcd09d83805e88b9f5f106afc74ac --exclude "*.bf16*" --exclude "*.int4*" \
    --local-dir $BASISFLOW_ASSET_ROOT/Sana_1600M_1024px_BF16_diffusers
hf download a1233646/BasisFlow pca_basis.npz --local-dir $BASISFLOW_ASSET_ROOT
hf download a1233646/BasisFlow basisflow_sana_4step.safetensors basisflow_sana_1step.safetensors --local-dir weights

# 4. Inception weights and the teacher's statistics, verified by SHA-256
python benchmark.py preset=fid_t step=prepare

# 5. Smoke test: 8 images per dataset by student and teacher, about 3 minutes
python benchmark.py preset=smoke task=sana_4step inference.checkpoint=weights/basisflow_sana_4step.safetensors
```

Then measure FID-T:

```bash
# LAION-Aesthetic held-out 5K: 5,000 images, about 1 hour on one GPU
python benchmark.py preset=fid_t task=sana_4step datasets=heldout \
    inference.checkpoint=weights/basisflow_sana_4step.safetensors name=released_4step

# COCO 2014 30K: 30,000 images, about 6 hours on one GPU
python benchmark.py preset=fid_t task=sana_4step datasets=coco \
    inference.checkpoint=weights/basisflow_sana_4step.safetensors name=released_4step
```

For the 1-NFE student use `task=sana_1step` and its weights. For a checkpoint of your own, `inference.checkpoint` takes
the folder of a training checkpoint, such as `$BASISFLOW_RUN_ROOT/<run>/checkpoints/checkpoint-s012000-d018000`. Give
every checkpoint its own `name`.

The table is printed and saved as `$BASISFLOW_RUN_ROOT/benchmark/<name>/fid_t.md`. `results_fid_t.json` next to it holds
the unrounded values, the complete configuration, and the SHA-256 of the checkpoint and of the teacher statistics.

### Evaluation Datasets and Initial Noise

| Dataset | Images | Ordered prompts and seeds | Seed of image 0 |
|---|---:|---|---|
| LAION-Aesthetic held-out 5K (`heldout`) | 5,000 | [`laion_5k/prompts_and_seeds.jsonl`](assets/benchmark/laion_5k/prompts_and_seeds.jsonl) | `3366810204509700677` |
| COCO 2014 30K (`coco`) | 30,000 | [`coco_30k/prompts_and_seeds.jsonl`](assets/benchmark/coco_30k/prompts_and_seeds.jsonl) | `278945729244029771` |

These are the prompts and seeds of the paper's BasisFlow row. The lists let you reproduce the evaluation with your own
code. Every line describes one image:

```json
{"rank": 0, "uid": "laion65_00000", "prompt": "Cadas di tepian by Dany Fachry - Landscapes Beaches (  )", "seed": "3366810204509700677"}
```

Seeds are strings because many JSON readers turn integers of this size into doubles and round them. Use the prompts as
they are, including repeated spaces and tabs. The seed fixes the initial noise of an image:

```python
generator = torch.Generator("cpu").manual_seed(int(record["seed"]))
noise = torch.randn((1, 32, 32, 32), generator=generator, dtype=torch.float32).to(torch.bfloat16)
```

### Precomputed Teacher Statistics

FID-T sees the teacher only through the mean and the covariance of its Inception features. We publish both, so nobody has
to generate the teacher's 35,000 images again:

| Statistics | SHA-256 |
|---|---|
| [`laion_5k_teacher_inception_stats.npz`](https://github.com/iClaude1998/Basis-Flow/releases/download/evaluation-references-v1/laion_5k_teacher_inception_stats.npz) | `06da21649c22748c4931d31ca36947b220e5a003b76a82977be18ffd1b82e27b` |
| [`coco_30k_teacher_inception_stats.npz`](https://github.com/iClaude1998/Basis-Flow/releases/download/evaluation-references-v1/coco_30k_teacher_inception_stats.npz) | `2b4400945f78e8ef7cd9c461689e33d8b3005dad69fc2d525f83484e08fa282d` |

`preset=fid_t` downloads them to `$BASISFLOW_ASSET_ROOT/benchmark/{laion_5k,coco_30k}/teacher_inception_stats.npz` and
verifies the SHA-256 at every start. To download and verify them by hand:

```bash
RELEASE=https://github.com/iClaude1998/Basis-Flow/releases/download/evaluation-references-v1
curl -LO $RELEASE/laion_5k_teacher_inception_stats.npz && curl -LO $RELEASE/coco_30k_teacher_inception_stats.npz
curl -LO $RELEASE/SHA256SUMS && sha256sum --check --ignore-missing SHA256SUMS
```

The files hold `mu` (2048) and `sigma` (2048 × 2048, divided by N − 1) in float64, the format of
[pytorch-fid](https://github.com/mseitzer/pytorch-fid). Other code can therefore use them directly:

```bash
python -m pytorch_fid <folder with the 5,000 student images as PNG files> laion_5k_teacher_inception_stats.npz
```

Expect a slightly different number (by 0.02 in our test). The distance is computed alike, but this command leaves PyTorch's
reduced-precision TF32 convolutions on, which `benchmark.py` turns off, as the paper's evaluation did.

`metadata.json` beside each prompt list ([LAION](assets/benchmark/laion_5k/metadata.json),
[COCO](assets/benchmark/coco_30k/metadata.json)) records what the statistics describe: prompts and seeds, teacher and
sampler, feature extractor, origin, and what has and has not been verified.

The statistics are valid for the full dataset and for FID-T only. `benchmark.py` compares them with your run and stops if
the prompts, the seeds, the number of images, the base model, the sampler or the feature extractor differ. A `limit`, for
example, always makes the teacher generate its own images. KID-T needs the features of every single image, CMMD-T needs CLIP
features, and LPIPS-T needs the images themselves.

### Generating Teacher References

To build the reference from scratch, let the teacher draw its images:

```bash
python benchmark.py preset=fid_t task=sana_4step datasets=heldout teacher_reference=generate \
    inference.checkpoint=weights/basisflow_sana_4step.safetensors name=released_4step
```

This takes about 4.5 hours for LAION 5K and 27 hours for COCO 30K on one GPU, and it is done once: all students share the
teacher's images. Its statistics are saved as `teacher_inception_stats.npz`, in the format above, below
`$BASISFLOW_RUN_ROOT/benchmark/teacher_sana/<dataset>/metrics/inception/`. The presets `table1`, `table5` and `all` always
work this way.

### Reproducing Table 1

The other metrics of Table 1 need older library versions and have an environment of their own. `benchmark.py` is always
started in the main environment and calls this one by itself.

```bash
conda create -n basisflow-metrics python=3.10 -y && conda activate basisflow-metrics
pip install -r metrics/requirements/metrics.txt && pip install --no-deps image-reward==1.5
export BASISFLOW_METRICS_PYTHON=$(which python)
conda activate basisflow

# COCO photographs, for the FID on COCO only (6.6 GB)
curl -LO http://images.cocodataset.org/zips/val2014.zip && unzip -q val2014.zip -d $BASISFLOW_ASSET_ROOT/coco

CKPT=weights/basisflow_sana_4step.safetensors          # or your own checkpoint
python benchmark.py preset=table1 step=prepare
python benchmark.py preset=table1 task=sana_4step inference.checkpoint=$CKPT name=released_4step limit=8   # functional test
python benchmark.py preset=table1 task=sana_4step inference.checkpoint=$CKPT name=released_4step
```

The photographs may also be those of COCO 2017 (`train2017/` and `val2017/`), which are the same files, or lie elsewhere
(`paths.coco_images=...`). With `datasets=heldout` they are not needed. `table1.md` repeats the rows of the paper and adds
yours.

### Reproducing Table 5

Six of the eight scores run in the `metrics` environment. UnifiedReward and TerraVis are vision-language models behind a
local vLLM server, which `benchmark.py` starts and stops:

```bash
conda create -n basisflow-judges python=3.13 -y && conda activate basisflow-judges
pip install -r metrics/requirements/judges.txt
pip install --no-deps "terravis @ git+https://github.com/ShyFoo/TerraVis.git@25ea5797e11b05206e10e4ba5a421905abf19699"
export BASISFLOW_JUDGES_PYTHON=$(which python)
conda activate basisflow

python benchmark.py preset=table5 step=prepare
python benchmark.py preset=table5 task=sana_4step inference.checkpoint=$CKPT name=released_4step limit=8   # functional test
python benchmark.py preset=table5 task=sana_4step inference.checkpoint=$CKPT name=released_4step
```

The judge of TerraVis, Gemma 4 31B, needs a GPU with about 80 GB; `skip=terravis` leaves it out. `python benchmark.py
task=sana_4step inference.checkpoint=$CKPT name=released_4step` without a preset produces both tables.

**Ranks.** Your run takes the place of the paper's BasisFlow row among the seven other methods. The paper ranked unrounded
scores, of which only the printed, rounded values are available. Where a printed value equals yours, the order of the two is
unknown; the table then gives an approximate rank with its possible range, such as `≈2.25 [1.50–3.00]`. The ranks of the
gaps to the teacher are computed from printed values, in the paper as well, and are exact.

### Choosing Steps, Metrics and Datasets

The preset decides what is measured. The other options narrow it down and never add to it:

| Option | Effect |
|---|---|
| `datasets=heldout`, `coco` or `'[heldout,coco]'` | only these datasets |
| `step=prepare` | check the environments and download what the preset needs; nothing is computed |
| `step=images`, `speed`, `round1`, `round2` or `tables` | only this step. `round1` are the distances of Table 1, `round2` the scores of Table 5. The step must belong to the preset |
| `skip=lpips` or `'skip=[terravis,vqascore]'` | leave metrics out: `inception` (FID, KID), `clip` (CMMD), `lpips`, `scores` (Aesthetic, PickScore, HPSv2, ImageReward, CLIPScore), `vqascore`, `unifiedreward`, `terravis` |
| `limit=8` | a functional test on the first 8 images (at least 2) of every dataset. Results go to `smoke8/`, are marked as a test, and are not compared with the paper |
| `teacher_reference=precomputed` or `generate` | for `fid_t`: published statistics (default), or the teacher's own images |

### Multi-GPU Evaluation

```bash
python benchmark.py preset=fid_t task=sana_4step inference.checkpoint=$CKPT name=released_4step 'gpus=[0,1,2,3]'
```

Every stage runs one process per listed GPU. The numbers count within `CUDA_VISIBLE_DEVICES` if it is set. The images do
not depend on how many GPUs share the work.

### Resuming Evaluation

Start the same command again. Finished images and results are kept and only the rest is computed. Three kinds of work are
stored, each with a record of everything it depends on:

| Stored | Depends on |
|---|---|
| images | prompts and seeds, base model, resolution, text encoding, batch sizes; for the student also the contents of the checkpoint, the temporal basis and the sampling times; for the teacher also guidance and number of steps |
| features and scores of an image | settings, package versions and weights of the metric |
| distances | definition of the distance, the features, and the reference (the teacher's images or the published statistics) |

So a new version of one metric recomputes that metric and no image. Images of another checkpoint or protocol are never
mixed with or replaced by new ones: the command stops and names the difference. Choose another `name=...` for another
student, or another `paths.benchmark=...` for other teacher settings. Existing files are never deleted.

Every value in the tables and in `results_<preset>.json` has a status: `computed` by this command, `cached` from an earlier
one, `skipped`, `failed` or `missing`. A skipped metric is shown without a value, even if an earlier result exists.

### Evaluation Protocol and Reproducibility

| | |
|---|---|
| Base model | `Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers`, revision `e2b3c0cbffebcd09d83805e88b9f5f106afc74ac` |
| Teacher | 50 Euler steps on a uniform time grid, classifier-free guidance 4.5, bfloat16 |
| Student | EMA weights; four anchors for 4 NFE, one evaluation for 1 NFE; no guidance; bfloat16 backbone |
| Images | 1024 × 1024, generated and decoded one at a time |
| FID-T, FID | 2048-d InceptionV3 features of pytorch-fid 0.3.0, batches of 16, TF32 off; mean and covariance (N − 1) in float64 |
| KID-T | the same features, cubic polynomial kernel, 100 subsets of 1,000 images |
| CMMD-T | CLIP ViT-L/14 at 336 px, Gaussian kernel with σ = 10 |
| LPIPS-T | AlexNet, version 0.1, on images of the same prompt and noise |
| Table 5 | weights and code pinned in [`metrics/assets.py`](metrics/assets.py) and [`metrics/requirements/`](metrics/requirements) |

**Verified**

- *FID-T code.* From the stored features of the 1-NFE student's first evaluation, this code and the published statistics give
  13.898202603935 (LAION) and 11.288595833192 (COCO). The values recorded then were 13.898202603937 and 11.288595833191.
- *Prompts and noise.* All 35,000 prompts, identifiers and seeds equal the lists of the paper's evaluation.
- *Images.* With the same 4-NFE weights, this repository and the sampling code of the paper's evaluation give identical
  pixels (8 prompts per dataset). It also reproduces the first 32 teacher images behind each statistics file, pixel for
  pixel, on the same GPU model.

**Not verified**

- *The paper's 11.27, 4.05 and 18.60.* We have not measured them again with this repository, because it takes the paper's
  checkpoint, and we have not repeated the full training with the released code.
- *The teacher behind them.* The published statistics follow the paper's protocol, but their teacher images were generated on
  another machine than those of the paper's BasisFlow row. We could not compare the two sets, so a small difference in FID-T
  is possible even with the paper's checkpoint.

Sampling in bfloat16 is not bitwise identical across GPU models. On another GPU the images, and with them FID-T, will differ
slightly from ours.

**Time and space.** Seconds per image on one RTX PRO 6000 (300 W): teacher 3.2, 4-NFE student 0.7, TerraVis 2.5 to 3,
UnifiedReward 0.4, VQAScore 0.13, the five other scores together 0.13. `preset=all` takes about 100 GPU hours for the first
student and about 40 for every further one, more than half of it TerraVis. The images of one model fill 67 GB. VQAScore
needs 45 GB of main memory per GPU while it loads.

**Tests.** `python -m unittest discover tests` checks prompts, seeds, presets, statistics, caching and ranks without a GPU, in
about a minute.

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
Both run on 2 GPUs with 4 gradient micro-batches each and take about 40 GB of memory per GPU in the adversarial
stage; the backbone is frozen in bf16, LoRA and head are trained in fp32.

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

**Resuming.** Run the same command again: training goes on from the latest checkpoint with the updates it would have made
without the interruption, on the same samples and noise. `SIGUSR1` / `SIGTERM` (or a file named `STOP` in the run folder)
makes the trainer write a checkpoint after the current update and exit with code 75. A run folder is bound to its recipe
and refuses a different one.

**Logging.** Weights & Biases reads its usual variables, such as `WANDB_MODE`, `WANDB_ENTITY`, `WANDB_PROJECT` and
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

Everything model specific lives behind one interface. SANA is the only model trained with it so far; the steps
below also run with a small, randomly initialized SD3 transformer, whose latents, 2 × 2 patches, text features
and time grid differ from SANA's. To add a model:

1. Implement [`models/backbones/<name>.py`](models/backbones) — how the network, text encoder and latent
   decoder are loaded and called, and the teacher's sampler (noise, time grid, guidance, update rule) — and enter
   the class in [`models/backbones/__init__.py`](models/backbones/__init__.py).
   [`base.py`](models/backbones/base.py) documents the interface; [`sana.py`](models/backbones/sana.py) is the example.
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
benchmark.py          the paper's evaluation of a student: FID-T, Table 1, Table 5
basis_extraction.py   global temporal basis: manifest -> teacher trajectories -> weighted temporal PCA
interval_design.py    interval ends and read-out matrix of the equation loss
teacher_corpus.py     training samples and their teacher targets (offline corpus / online manifest)
configs/              Hydra configuration: config.yaml (method), backbone/ (model), task/ (schedule), prompts/
models/               backbones/ (model interface + SANA), student, trajectory head, teacher, discriminator
loss/                 multi_interval.py (L_multi), trajectory.py (endpoint), adversarial.py (L_GAN)
metrics/              the metrics behind benchmark.py, one module each, and requirements/ of their environments
tests/                checks of the evaluation that need no GPU: python -m unittest discover tests
utils/                temporal basis and analytic integration, schedule, data, checkpoints, logging
assets/               interval design, excluded samples, figures; benchmark/: prompts, seeds, metadata
third_party/          licenses of the code that models/discriminator.py is adapted from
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
- **Regenerating artifacts.** The preparation scripts reproduce the sample manifests of our runs exactly on
  any machine. The basis file and the interval design are reproduced exactly from the same teacher
  trajectories; on hardware where the trajectories differ, regenerate basis, interval design and corpus
  together and set `basis_sha256` to the new basis.
- **Determinism.** Samples, noise, sampling anchors and augmentation are functions of the update index, so a
  resumed run continues with the same ones. The 1-NFE task runs with
  `torch.use_deterministic_algorithms(True)`. The 4-NFE task runs without it, as the model of the paper did;
  the backward pass of PyTorch's fused attention kernels is then not deterministic, and two runs can differ
  by rounding.

## Acknowledgements

This code builds on [SANA](https://github.com/NVlabs/Sana) (teacher and student backbone),
[SenseFlow](https://github.com/XingtongGe/SenseFlow) (the discriminator is adapted from it, and through it from
[DPT](https://github.com/isl-org/DPT) and [DiffAugment](https://github.com/mit-han-lab/data-efficient-gans)),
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

The code is released under the [MIT License](LICENSE). The discriminator is adapted from code under the Apache-2.0, MIT
and BSD-2-Clause licenses, whose texts are in [`third_party/`](third_party). The released weights are MIT-licensed as
well. They are adapters on top of SANA-1.6B (Apache-2.0), whose text encoder Gemma-2 is distributed under the Gemma
Terms of Use; using the weights requires both.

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
