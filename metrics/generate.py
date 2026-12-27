"""The images of the benchmark and the speed of the student (training environment).

    python -m metrics.generate --config <frozen config> --model student|teacher <image set> ...
    python -m metrics.generate --config <frozen config> --speed <result file> <image set>

Batch k of an image set always holds images k*B ... (k+1)*B - 1: bf16 rounding depends on what shares a batch, so
a fixed composition makes the images independent of interruptions and of the number of GPUs.  It also depends on the
GPU model: ``made_on.jsonl`` lists the GPUs and library versions that contributed to a set.
"""
import argparse
import statistics
import time

import diffusers
import torch
import transformers
from omegaconf import OmegaConf

from evaluation import BasisFlowSampler
from metrics.common import ImageSet
from metrics.identity import SPEED
from models.backbones import build_backbone
from models.teacher import Teacher
from utils.images import save_png
from utils.io import append_jsonl, write_json
from utils.rng import configure_precision


def load(cfg, kind, device):
    """-> (function (prompts, noise seeds) -> endpoint latents, function latents -> images)"""
    if kind == "student":
        student = BasisFlowSampler(cfg, cfg.inference.checkpoint, cfg.inference.weights, device)
        return student.sample_latents, student.decoder
    configure_precision()
    backbone = build_backbone(cfg)
    teacher, text = Teacher(backbone, device), backbone.load_text_encoder(device)

    def sample(prompts, seeds):
        noise = torch.stack([backbone.noise(s) for s in seeds]).to(device)
        return teacher.trajectory(noise, text.encode(prompts), text.uncond)[1][-1]
    return sample, backbone.load_decoder(device)


@torch.no_grad()
def generate(cfg, kind, image_sets, num_workers, worker, device):
    size, sample = cfg.images[f"{kind}_batch"], None
    for images in image_sets:
        batches = [images.records[i:i + size] for i in range(0, len(images.records), size)]
        todo = [b for b in batches[worker::num_workers] if not all(images.path(r).is_file() for r in b)]
        if not todo:
            continue
        if sample is None:
            sample, decode = load(cfg, kind, device)
        append_jsonl(images.folder / "made_on.jsonl", {
            "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__, "diffusers": diffusers.__version__,
            "transformers": transformers.__version__})
        start = time.monotonic()
        for n, batch in enumerate(todo, 1):
            latents = sample([r["prompt"] for r in batch], [r["seed"] for r in batch])
            pixels = [x for z in latents.split(cfg.images.decode_batch) for x in decode(z)]
            for r, x in zip(batch, pixels, strict=True):
                save_png(x, images.path(r))
            if n % 25 == 0 or n == len(todo):
                left = (time.monotonic() - start) / n * (len(todo) - n) / 3600
                print(f"[images] {images.folder}: batch {n}/{len(todo)}, about {left:.1f} h left", flush=True)


@torch.no_grad()
def measure_speed(cfg, records, device):
    """Median time in milliseconds from a prompt to its decoded image on the GPU, one image at a time."""
    sample, decode = load(cfg, "student", device)
    seconds = []
    for r in records[:SPEED["images"]]:
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        decode(sample([r["prompt"]], [r["seed"]]))
        torch.cuda.synchronize(device)
        seconds.append(time.perf_counter() - start)
    measured = seconds[min(SPEED["warmup"], len(seconds) // 2):]
    return {"value": 1000 * statistics.median(measured), "gpu": torch.cuda.get_device_name(device),
            "images": len(measured)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("images", nargs="+")
    p.add_argument("--config", required=True)
    p.add_argument("--model", choices=["student", "teacher"], default="student")
    p.add_argument("--speed")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--worker", type=int, default=0)
    args = p.parse_args()
    cfg, device, image_sets = OmegaConf.load(args.config), torch.device("cuda:0"), list(map(ImageSet, args.images))
    if args.speed:
        write_json(args.speed, measure_speed(cfg, image_sets[0].records, device))
    else:
        generate(cfg, args.model, image_sets, args.num_workers, args.worker, device)


if __name__ == "__main__":
    main()
