# BasisFlow

**BasisFlow: Accelerating Flow Matching Model via Global Temporal-Basis Distillation**

Yunxiang Liu<sup>1</sup>, Shuai Fu<sup>1</sup>, Zicheng Duan<sup>1</sup>, Yiping Ji<sup>1</sup>, Chang Dong<sup>1</sup>, Lishan Yang<sup>1</sup>, Lin Xiu<sup>2</sup>, Johan Verjans<sup>1</sup>, Zhibin Liao<sup>1</sup>

<sup>1</sup>Australian Institute for Machine Learning (AIML), Adelaide University &nbsp;·&nbsp; <sup>2</sup>Shanghai Jiao Tong University

Official implementation · [Paper](https://arxiv.org/abs/2612.12152) · [Project page](https://iclaude1998.github.io/Basis-Flow/) · [Weights 🤗](https://huggingface.co/a1233646/BasisFlow)

<p align="center">
  <img src="assets/overview.png" width="100%" alt="BasisFlow overview">
</p>

BasisFlow distils a 50-step flow-matching teacher into a student with four sampling steps or one. Along a teacher
trajectory, the velocity is its initial value plus a few functions of time that all samples share:
`v(t) ≈ v0 + Σ_k a_k φ_k(t)`. The student predicts `(v0, a1..a4)` in one forward pass, and the frozen basis `φ`
integrates the velocity in closed form to the next step.

## Results

4-NFE students of SANA-1.6B at 1024 × 1024 (Table 1 of the paper). `-T` marks distances to the teacher's images, KID-T
is scaled by 10³, speed is per image on one RTX 5090, and Rank is the mean rank over the metrics of a dataset.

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

## Installation

Python 3.10, CUDA 12.8.

```bash
git clone https://github.com/iClaude1998/Basis-Flow.git && cd Basis-Flow
conda create -n basisflow python=3.10 -y && conda activate basisflow
pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt

export BASISFLOW_ASSET_ROOT=/path/to/assets     # models
export BASISFLOW_RUN_ROOT=/path/to/runs         # results

# SANA-1.6B (12.9 GB), the temporal basis and our 1-NFE student
hf download Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers \
    --revision e2b3c0cbffebcd09d83805e88b9f5f106afc74ac --exclude "*.bf16*" --exclude "*.int4*" \
    --local-dir $BASISFLOW_ASSET_ROOT/Sana_1600M_1024px_BF16_diffusers
hf download a1233646/BasisFlow pca_basis.npz --local-dir $BASISFLOW_ASSET_ROOT
hf download a1233646/BasisFlow basisflow_sana_1step.safetensors --local-dir weights
```

The 4-NFE checkpoint of the paper is not released; `task=sana_4step` trains this student, see [Training](#training).

## Sampling

```bash
python evaluation.py task=sana_1step inference.checkpoint=weights/basisflow_sana_1step.safetensors \
    inference.prompt="a red fox in the snow"
```

`inference.prompts_file=prompts.txt` takes one prompt per line instead.

## Evaluation

### FID-T

One GPU is enough. The student's images are compared with our statistics of the teacher's images, which are downloaded
automatically.

```bash
CKPT=weights/basisflow_sana_1step.safetensors

# does it run? 8 images per dataset, a few minutes
python benchmark.py preset=smoke task=sana_1step inference.checkpoint=$CKPT

# LAION-Aesthetic held-out 5K, about 50 minutes on one GPU: FID-T 13.90
python benchmark.py preset=fid_t task=sana_1step inference.checkpoint=$CKPT datasets=heldout

# COCO 2014 30K, about 5 hours: FID-T 11.29
python benchmark.py preset=fid_t task=sana_1step inference.checkpoint=$CKPT datasets=coco
```

The values differ slightly between GPU models. For a student that you trained, set `CKPT` to its checkpoint folder and
choose its task and a new `name=...`.

### Table 1

```bash
conda create -n basisflow-metrics python=3.10 -y && conda activate basisflow-metrics
pip install -r metrics/requirements/metrics.txt && pip install --no-deps image-reward==1.5
export BASISFLOW_METRICS_PYTHON=$(which python)
conda activate basisflow

# COCO photographs, for the FID on COCO (6.6 GB)
curl -LO http://images.cocodataset.org/zips/val2014.zip && unzip -q val2014.zip -d $BASISFLOW_ASSET_ROOT/coco

python benchmark.py preset=table1 step=prepare      # downloads the metric models, 2 GB
python benchmark.py preset=table1 task=sana_1step inference.checkpoint=$CKPT
```

### Table 5

Needs the `basisflow-metrics` environment too, and a GPU with 80 GB for TerraVis (`skip=terravis` leaves it out).

```bash
conda create -n basisflow-judges python=3.13 -y && conda activate basisflow-judges
pip install -r metrics/requirements/judges.txt
pip install --no-deps "terravis @ git+https://github.com/ShyFoo/TerraVis.git@25ea5797e11b05206e10e4ba5a421905abf19699"
export BASISFLOW_JUDGES_PYTHON=$(which python)
conda activate basisflow

python benchmark.py preset=table5 step=prepare      # downloads the metric models, 113 GB
python benchmark.py preset=table5 task=sana_1step inference.checkpoint=$CKPT
```

For both tables the teacher generates the same 35,000 images as the student. Together the tables take about 100 GPU
hours on an RTX PRO 6000 and 134 GB of disk space for images.

### Options

- The same command resumes an interrupted evaluation.
- `'gpus=[0,1,2,3]'` uses several GPUs.
- `limit=8` tests any preset on 8 images per dataset.
- `teacher_reference=generate` compares FID-T with images that the teacher generates on your machine.

[`configs/benchmark.yaml`](configs/benchmark.yaml) describes all options. The tables and the unrounded values are saved
in `$BASISFLOW_RUN_ROOT/benchmark/<name>/`.

### Using your own evaluation code

- Prompts and seeds: [LAION 5K](assets/benchmark/laion_5k/prompts_and_seeds.jsonl),
  [COCO 30K](assets/benchmark/coco_30k/prompts_and_seeds.jsonl). The initial noise of an image is
  `torch.randn((1, 32, 32, 32), generator=torch.Generator("cpu").manual_seed(int(seed))).to(torch.bfloat16)`.
- Teacher statistics, `mu` and `sigma` in the format of pytorch-fid:
  [release `evaluation-references-v1`](https://github.com/iClaude1998/Basis-Flow/releases/tag/evaluation-references-v1).
  They are valid for FID-T on the complete datasets only.
- Teacher: 50 Euler steps, guidance 4.5. All images are 1024 × 1024 and generated one at a time in bf16.
- Inception features: pytorch-fid 0.3.0, batches of 16, TF32 off.

## Training

Training needs two GPUs with 48 GB or more, two frozen networks for the discriminator, and captions.

```bash
hf download timm/vit_large_patch14_dinov2.lvd142m model.safetensors --local-dir $BASISFLOW_ASSET_ROOT/dinov2_vitl14
hf download openai/clip-vit-large-patch14 --exclude "*.bin" --exclude "*.h5" --exclude "*.msgpack" \
    --local-dir $BASISFLOW_ASSET_ROOT/clip-vit-large-patch14
```

The captions go to `dataset/labels_cleaned.tsv`, one per line:
`<image name> <TAB> <caption> <TAB> <aesthetic score> <TAB> <url>` (other formats:
[`configs/prompts/`](configs/prompts)). We used 479,410 captions of LAION-Aesthetic, which are not included.

```bash
python teacher_corpus.py step=manifest paths.reserved_rows=null                    # lists the training samples
python main.py task=sana_4step corpus.mode=online paths.excluded_uids=null         # 4-NFE student
python main.py task=sana_1step corpus.mode=online paths.excluded_uids=null         # 1-NFE student
```

The two `null` options switch off lists that refer to rows of our own caption table.

- `corpus.mode=online` runs the teacher during training, which adds 6 to 7 days on two RTX PRO 6000. To run it once
  beforehand, call `python teacher_corpus.py paths.reserved_rows=null` (537 GB for our captions) and leave
  `corpus.mode=online` out.
- The same command resumes a run. Checkpoints are saved in `$BASISFLOW_RUN_ROOT/<run_name>/checkpoints/`.
- The recipes are in [`configs/task/`](configs/task); `mode=preview` prints the schedule. `train.wandb=false` turns off
  Weights & Biases.

## Other models

1. Implement the interface of [`models/backbones/base.py`](models/backbones/base.py) for the model, as
   [`sana.py`](models/backbones/sana.py) does, and enter the class in
   [`__init__.py`](models/backbones/__init__.py).
2. Add `configs/backbone/<name>.yaml` and a task file in `configs/task/` that selects it.
3. Compute the temporal basis, the intervals of the loss and the training samples, then train:

```bash
python basis_extraction.py backbone=<name>          # prints the path and SHA-256 of the basis for the configuration
python interval_design.py backbone=<name>
python teacher_corpus.py backbone=<name> step=manifest
python main.py task=<name>_4step corpus.mode=online
```

SANA's basis was computed by the same scripts.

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

## License

The code is released under the [MIT License](LICENSE); the licenses of the code that the discriminator is adapted from
are in [`third_party/`](third_party). The weights are MIT-licensed too. They run on top of SANA-1.6B (Apache-2.0), whose
text encoder Gemma-2 is under the Gemma Terms of Use.

## Acknowledgements

This code builds on [SANA](https://github.com/NVlabs/Sana), [SenseFlow](https://github.com/XingtongGe/SenseFlow),
[DPT](https://github.com/isl-org/DPT), [DiffAugment](https://github.com/mit-han-lab/data-efficient-gans), DINOv2, CLIP,
diffusers, PEFT and Hydra. The evaluation uses [pytorch-fid](https://github.com/mseitzer/pytorch-fid),
[CMMD](https://github.com/google-research/google-research/tree/master/cmmd),
[LPIPS](https://github.com/richzhang/PerceptualSimilarity),
[the LAION aesthetic predictor](https://github.com/christophschuhmann/improved-aesthetic-predictor),
[PickScore](https://github.com/yuvalkirstain/PickScore), [HPSv2](https://github.com/tgxs002/HPSv2),
[ImageReward](https://github.com/zai-org/ImageReward), [UnifiedReward](https://github.com/CodeGoat24/UnifiedReward),
[VQAScore](https://github.com/linzhiqiu/t2v_metrics), [TerraVis](https://github.com/ShyFoo/TerraVis), and the COCO
prompts of [GigaGAN](https://github.com/mingukkang/GigaGAN) and [DMD2](https://github.com/tianweiy/DMD2).
