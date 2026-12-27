"""Sample images from a distilled student.

    python evaluation.py task=sana_4step inference.prompt="a red fox in the snow" \
        inference.checkpoint=weights/basisflow_sana_4step.safetensors
    python evaluation.py task=sana_1step inference.prompts_file=prompts.txt inference.seed=42 \
        inference.checkpoint=<run_dir>/checkpoints/checkpoint-s012000-d018000
    python evaluation.py task=sana_4step inference.checkpoint=<checkpoint folder> inference.export=student.safetensors

Every evaluation of the student predicts q = (v0, a1..a4) at the current state, and the temporal basis integrates the
velocity analytically to the next sampling time.  There is no classifier-free guidance.  Image i starts from the noise
of seed ``inference.seed + i``.  The last command writes the EMA weights of a training checkpoint to one file.
"""
from pathlib import Path

import hydra
import torch

from models.backbones import build_backbone
from models.student import build_student, load_weights
from utils.basis import BasisIntegrator
from utils.checkpoint import export_weights, latest_checkpoint, load_inference_state
from utils.config import freeze
from utils.images import save_png
from utils.io import append_jsonl, sha_file
from utils.rng import configure_precision
from utils.schedule import TIMES


class BasisFlowSampler:
    """A student with everything it needs to turn prompts into images."""

    def __init__(self, cfg, checkpoint, weights="ema", device="cuda:0"):
        configure_precision()
        state = load_inference_state(checkpoint)
        if state["curriculum"]["nfe"] != cfg.schedule.nfe:
            raise ValueError(f"this is a {state['curriculum']['nfe']}-NFE student; choose the task accordingly")
        if state["input_hashes"]["basis"] != sha_file(cfg.paths.basis):
            raise ValueError("the student was trained with another temporal basis than paths.basis")
        self.device, self.times = torch.device(device), TIMES[cfg.schedule.nfe]
        self.backbone = build_backbone(cfg)
        self.student = build_student(self.backbone, cfg.student, self.device, checkpointing=False)
        load_weights(self.student, state, weights)
        self.text = self.backbone.load_text_encoder(self.device)
        self.decoder = self.backbone.load_decoder(self.device)
        self.integrator = BasisIntegrator(cfg.paths.basis, self.device)

    @torch.no_grad()
    def sample_latents(self, prompts, seeds):
        noise = torch.stack([self.backbone.noise(s) for s in seeds]).to(self.device)
        return self.integrator.rollout(self.student, noise, self.text.encode(prompts), self.times)

    @torch.no_grad()
    def __call__(self, prompt, seed):
        """One image [3, H, W] in about [-1, 1].  In a batch, bf16 would round differently and change the pixels."""
        return self.decoder(self.sample_latents([prompt], [seed]))[0]


def read_prompts(options):
    if (options.prompt is None) == (options.prompts_file is None):
        raise SystemExit('pass either inference.prompt="..." or inference.prompts_file=<file with one prompt per line>')
    if options.prompt is not None:
        return [str(options.prompt)]
    lines = Path(options.prompts_file).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip()]


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg):
    cfg = freeze(cfg)
    options = cfg.inference
    checkpoint = options.checkpoint or latest_checkpoint(cfg.paths.run_dir)
    if checkpoint is None:
        raise SystemExit(f"no checkpoint in {cfg.paths.run_dir}; pass inference.checkpoint=<checkpoint>")
    if options.export:
        export_weights(checkpoint, options.export)
        print(f"wrote the EMA weights to {options.export}")
        return
    prompts, out_dir = read_prompts(options), Path(options.out_dir)
    sampler = BasisFlowSampler(cfg, checkpoint, options.weights, options.device)
    for i, prompt in enumerate(prompts):
        seed = options.seed + i
        path = out_dir / f"{i:06d}_seed{seed}.png"
        save_png(sampler(prompt, seed), path)
        append_jsonl(out_dir / "samples.jsonl", {"file": path.name, "prompt": prompt, "seed": seed,
                                                 "weights": options.weights, "checkpoint": str(checkpoint)})
        print(f"[{i + 1}/{len(prompts)}] {path}", flush=True)


if __name__ == "__main__":
    main()
