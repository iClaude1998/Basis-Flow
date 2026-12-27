"""The images of the benchmark and the speed of the student (training environment).

    python -m metrics.generate --config <frozen config> --model student|teacher <image set> ...
    python -m metrics.generate --config <frozen config> --speed <result file> <image set>

Batch k of an image set always holds images k*B ... (k+1)*B - 1: bf16 rounding depends on what shares a batch, so
a fixed composition makes the images independent of interruptions and of the number of GPUs.  It also depends on the
GPU model: ``made_on.jsonl`` lists the GPUs and library versions that contributed to a set.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
from omegaconf import OmegaConf

from metrics.common import ImageSet
from utils.io import append_jsonl, atomic_write_json
from utils.rng import configure_precision

SPEED = {"images": 40, "warmup": 8}      # the first ones are drawn but not counted


def load(cfg, kind, device):
    """-> (function (prompts, noise seeds) -> endpoint latents, latent decoder)"""
    if kind == "student":
        from evaluation import BasisFlowSampler
        student = BasisFlowSampler(cfg, cfg.inference.checkpoint, str(cfg.inference.weights), device)
        return student.sample_latents, student.decoder
    from models.backbones import build_backbone
    from models.teacher import Teacher
    configure_precision()
    backbone = build_backbone(cfg)
    teacher, text = Teacher(backbone, device), backbone.load_text_encoder(device, per_sample=True)

    def sample(prompts, seeds):
        noise = torch.stack([backbone.noise(s) for s in seeds]).to(device)
        return teacher.sample(noise, text.encode(prompts), text.uncond)
    return sample, backbone.load_decoder(device)


def made_on(device):
    import diffusers
    import transformers
    return {"gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "diffusers": diffusers.__version__,
            "transformers": transformers.__version__}


def save_png(image, path):
    from PIL import Image
    array = ((image / 2 + 0.5).clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    Image.fromarray(array).save(tmp, format="PNG", compress_level=1)
    os.replace(tmp, path)


@torch.no_grad()
def generate(cfg, kind, folders, num_workers, worker, device):
    size, decode_size = int(cfg.images[f"{kind}_batch"]), int(cfg.images.decode_batch)
    sample = None
    for images in map(ImageSet, folders):
        chunks = [images.records[i:i + size] for i in range(0, len(images.records), size)]
        todo = [c for c in chunks[worker::num_workers] if not all(images.path(r).is_file() for r in c)]
        if todo and sample is None:
            sample, decoder = load(cfg, kind, device)
        if todo:
            append_jsonl(images.folder / "made_on.jsonl", made_on(device))
        start = time.time()
        for n, chunk in enumerate(todo, 1):
            latents = sample([r["prompt"] for r in chunk], [r["seed"] for r in chunk])
            pixels = [x for z in latents.split(decode_size) for x in decoder.decode_raw(z)]
            for r, x in zip(chunk, pixels, strict=True):
                save_png(x, images.path(r))
            if n % 25 == 0 or n == len(todo):
                left = (time.time() - start) / n * (len(todo) - n) / 3600
                print(f"[images] {images.folder}: batch {n}/{len(todo)}, about {left:.1f} h left", flush=True)


@torch.no_grad()
def measure_speed(cfg, records, device):
    """Median time from a prompt to its decoded image on the GPU, one image at a time."""
    sample, decoder = load(cfg, "student", device)
    seconds = []
    for r in records[:SPEED["images"]]:
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        decoder.decode_raw(sample([r["prompt"]], [r["seed"]]))
        torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - start)
    measured = seconds[min(SPEED["warmup"], len(seconds) // 2):]
    return {"ms_per_image": 1000 * statistics.median(measured), "gpu": torch.cuda.get_device_name(device),
            "images": len(measured)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("images", nargs="+")
    p.add_argument("--config", required=True)
    p.add_argument("--model", choices=["student", "teacher"], default="student")
    p.add_argument("--speed")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    args = p.parse_args()
    cfg, device = OmegaConf.load(args.config), torch.device("cuda:0")
    if args.speed:
        result = measure_speed(cfg, ImageSet(args.images[0]).records, device)
        atomic_write_json(args.speed, result)
        print(f"[speed] {json.dumps(result)}", flush=True)
    else:
        generate(cfg, args.model, args.images, args.num_workers, args.worker, device)


if __name__ == "__main__":
    main()
