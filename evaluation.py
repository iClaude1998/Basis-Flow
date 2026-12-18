"""BasisFlow inference — sample images from a distilled student.

    python evaluation.py task=sana_4step inference.prompt="a red fox in the snow"
    python evaluation.py task=sana_1step inference.prompts_file=prompts.txt inference.seed=42 \
        inference.checkpoint=/runs/sana_1step_12kg18kd/checkpoints/checkpoint-s012000-d018000
    python evaluation.py task=sana_4step inference.prompt="a red fox in the snow" \
        inference.checkpoint=/downloads/basisflow_sana_4step.safetensors          # released weights
    python evaluation.py task=sana_4step inference.checkpoint=<checkpoint folder> \
        inference.export=basisflow_sana_4step.safetensors                         # write such a file

The sampler makes exactly ``nfe`` evaluations of the student.  Each evaluation predicts the trajectory
parameters ``q = (v0, a1..a4)`` at the current state; the frozen temporal basis then integrates the
velocity analytically to the next anchor:

    4-NFE   t: 1 -> 0.75 -> 0.5 -> 0.25 -> 0
    1-NFE   t: 1 -> 0

There is no classifier-free guidance at inference and no teacher query.  EMA weights are the default.
Image ``i`` starts from the noise of seed ``inference.seed + i``, generated with the same rule the
teacher trajectories were collected with (CPU generator, fp32 normal, cast to bf16).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import hydra
import torch
from omegaconf import DictConfig

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from models.backbones import build_backbone
from models.student import build_student, load_weights
from utils.basis import BasisIntegrator
from utils.checkpoint import export_inference_weights, latest_checkpoint, load_inference_state
from utils.config import freeze, register_resolvers, validate
from utils.io import sha_file
from utils.rng import configure_precision
from utils.schedule import ANCHORS

register_resolvers()


class BasisFlowSampler:
    """Student + frozen basis integrator + text encoder + VAE decoder, ready to sample."""

    def __init__(self, cfg, checkpoint, weights="ema", device="cuda:0"):
        dev = torch.device(device)
        configure_precision()
        state = load_inference_state(checkpoint)
        if state.get("released") and weights != "ema":
            raise ValueError("a released weights file holds the EMA weights only (inference.weights=ema)")
        self.nfe = int(cfg.schedule.nfe)
        if state["curriculum"]["nfe"] != self.nfe:
            raise ValueError(f"checkpoint was trained with nfe={state['curriculum']['nfe']}, config says {self.nfe}")
        if sha_file(cfg.paths.basis) != state["input_hashes"]["basis"]:
            raise ValueError("the temporal basis differs from the one this checkpoint was trained with")
        self.backbone = build_backbone(cfg)
        self.student = build_student(self.backbone, cfg.student, dev, grad_ckpt=False)
        load_weights(self.student, state, weights)
        self.clocks = dict(student_step=state["student_step"], d_step=state["d_step"])
        del state
        self.student.requires_grad_(False).eval()
        self.student.transformer.eval()
        self.text = self.backbone.load_text_encoder(dev, per_sample=True)
        self.decoder = self.backbone.load_decoder(dev)
        self.integrator = BasisIntegrator(cfg.paths.basis, dev, dtype=torch.float32)
        self.times = list(ANCHORS) if self.nfe == 4 else [1.0, 0.0]
        self.dev = dev

    @torch.no_grad()
    def sample_latents(self, prompts, seeds):
        """-> endpoint latents [n, *latent] fp32."""
        cond = self.text.encode(prompts)
        x = torch.stack([self.backbone.noise(s) for s in seeds]).to(self.dev)
        for t, r in zip(self.times[:-1], self.times[1:]):
            xb = x.to(torch.bfloat16)
            q = self.student(xb, self.backbone.timestep(t, self.dev, len(xb)), *cond).float()
            x = self.integrator.advance(xb, q, t, r)
        return x

    @torch.no_grad()
    def __call__(self, prompts, seeds):
        """-> images [n,3,H,W] in [0,1] on CPU."""
        return self.decoder.decode01_cpu(self.sample_latents(prompts, seeds))


def read_prompts(inf):
    if inf.prompt is not None and inf.prompts_file is not None:
        raise SystemExit("give inference.prompt or inference.prompts_file, not both")
    if inf.prompt is not None:
        return [str(inf.prompt)]
    if inf.prompts_file is not None:
        lines = Path(inf.prompts_file).read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]
    raise SystemExit("no prompt: pass inference.prompt=\"...\" or inference.prompts_file=<file>")


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig) -> None:
    from PIL import Image
    cfg = freeze(cfg)
    validate(cfg)
    inf = cfg.inference
    checkpoint = Path(inf.checkpoint) if inf.checkpoint else latest_checkpoint(cfg.paths.run_dir)
    if checkpoint is None:
        raise SystemExit(f"no checkpoint under {cfg.paths.run_dir}/checkpoints; pass inference.checkpoint=<folder>")
    if inf.export:
        if str(inf.weights) != "ema":
            raise SystemExit("only the EMA weights are exported (inference.weights=ema)")
        out = export_inference_weights(checkpoint, inf.export)
        print(f"wrote {out} ({out.stat().st_size / 2**20:.0f} MiB) from {checkpoint}", flush=True)
        return
    prompts = read_prompts(inf)
    sampler = BasisFlowSampler(cfg, checkpoint, weights=str(inf.weights), device=str(inf.device))
    out_dir = Path(inf.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, prompt in enumerate(prompts):
        seed = int(inf.seed) + i
        # one image per call: batching changes bf16 kernel reductions, hence the pixels
        image = sampler([prompt], [seed])[0]
        array = image.permute(1, 2, 0).mul(255).round().byte().numpy()
        name = f"{i:06d}_seed{seed}.png"
        Image.fromarray(array).save(out_dir / name)
        records.append({"file": name, "prompt": prompt, "seed": seed})
        print(f"[{i + 1}/{len(prompts)}] {out_dir / name}", flush=True)
    (out_dir / "samples.json").write_text(json.dumps({
        "checkpoint": str(checkpoint), "weights": str(inf.weights), "nfe": sampler.nfe,
        "clocks": sampler.clocks, "images": records}, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
