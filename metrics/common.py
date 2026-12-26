"""What all metrics share: image sets, result files, image loading, pinned models.

The metrics need other package versions than the training code and run in Python environments of their own
(``metrics/requirements``), each as ``python -m metrics.<name> <image set> ...``; ``benchmark.py`` starts
them.  This file therefore uses the standard library, NumPy and Pillow only.

An image set is a folder:

    images.jsonl                    one line per image: uid, file, and for generated images prompt and seed
    images/000/<uid>.png            the images (``file`` may also be an absolute path: real photographs)
    metrics/<metric>/00000.json     results, one file per SHARD images (.npy for features)

A result file is written when its shard is finished and never recomputed, so every metric can be stopped
and started again, and several processes can share an image set (``--num-workers``, ``--worker``).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SHARD = 400                  # images per result file; a multiple of every metric's batch size


# ---------------------------------------------------------------------- image sets and their results
class ImageSet:
    def __init__(self, folder):
        self.folder = Path(folder)
        with open(self.folder / "images.jsonl", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f]

    def path(self, record) -> Path:
        return self.folder / record["file"]              # an absolute ``file`` replaces the folder

    def image(self, record):
        from PIL import Image
        with Image.open(self.path(record)) as im:
            return im.convert("RGB")

    def complete(self) -> bool:
        return all(self.path(r).is_file() for r in self.records)

    @property
    def shards(self):
        return range(-(-len(self.records) // SHARD))

    def shard(self, index):
        return self.records[index * SHARD:(index + 1) * SHARD]

    def result_file(self, metric, index) -> Path:
        suffix = ".npy" if metric in ("inception", "clip") else ".json"
        return self.folder / "metrics" / metric / f"{index:05d}{suffix}"

    def unfinished(self, metric):
        return [i for i in self.shards if not self.result_file(metric, i).is_file()]

    def save(self, metric, index, results):
        """``results``: an array [n, d] of features, or one dictionary of scores per image."""
        path = self.result_file(metric, index)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + f".tmp{os.getpid()}")
        with open(tmp, "wb") as f:
            if isinstance(results, np.ndarray):
                np.save(f, results)
            else:
                named = {r["uid"]: x for r, x in zip(self.shard(index), results, strict=True)}
                f.write((json.dumps(named, ensure_ascii=False, indent=0, allow_nan=False) + "\n").encode())
        os.replace(tmp, path)

    def features(self, metric):
        return np.concatenate([np.load(self.result_file(metric, i)) for i in self.shards])

    def scores(self, metric):
        """Per-image dictionaries in the order of the set, or None while shards are missing."""
        if self.unfinished(metric):
            return None
        named = {}
        for i in self.shards:
            named.update(json.loads(self.result_file(metric, i).read_text(encoding="utf-8")))
        return [named[r["uid"]] for r in self.records]


def check_paired(student, teacher):
    if [(r["uid"], r["seed"]) for r in student.records] != [(r["uid"], r["seed"]) for r in teacher.records]:
        raise SystemExit(f"{student.folder} and {teacher.folder} do not hold the same prompts and noise")


def run(metric, description, load_model, *extra_arguments):
    """The command line of a metric.  ``load_model(args) -> score(images, records) -> results`` of one shard;
    the model is loaded only if a shard is unfinished."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("images", nargs="+", help="image set folders")
    p.add_argument("--assets", help="folder of `benchmark.py step=prepare`")
    p.add_argument("--logs", help="folder for the logs of the vLLM servers")
    p.add_argument("--memory-fraction", type=float, default=0.9, help="GPU memory of a vLLM server")
    p.add_argument("--num-workers", type=int, default=1, help="split the shards over this many processes ...")
    p.add_argument("--worker", type=int, default=0, help="... this one takes index %% num_workers == worker")
    for name, options in extra_arguments:
        p.add_argument(name, **options)
    args = p.parse_args()
    if args.assets:
        os.environ["TORCH_HOME"] = args.assets            # Inception and AlexNet weights
    score = None
    for folder in args.images:
        images = ImageSet(folder)
        for i in images.unfinished(metric):
            if i % args.num_workers != args.worker:
                continue
            score = score or load_model(args)
            images.save(metric, i, score(images, images.shard(i)))
            done = min((i + 1) * SHARD, len(images.records))
            print(f"[{metric}] {images.folder}: {done}/{len(images.records)}", flush=True)


def batches(records, load, size, threads=8, ahead=4):
    """[(records, loaded images)] batch by batch, in order; images are decoded ahead in threads."""
    with ThreadPoolExecutor(threads) as pool:
        pending = deque()
        for start in range(0, len(records), size):
            chunk = records[start:start + size]
            pending.append((chunk, [pool.submit(load, r) for r in chunk]))
            if len(pending) > ahead:
                chunk, futures = pending.popleft()
                yield chunk, [f.result() for f in futures]
        for chunk, futures in pending:
            yield chunk, [f.result() for f in futures]


# ---------------------------------------------------------------------- pinned models
MODELS = {                   # Hugging Face repository: (revision, files that are used, metrics that use it)
    "openai/clip-vit-large-patch14-336": (
        "ce19dc912ca5cd21c8a653c79e251e808ccabcd1", ["*.json", "*.txt", "pytorch_model.bin"], "clip vqascore"),
    "openai/clip-vit-large-patch14": (
        "32bd64288804d66eefd0ccbe215aa642df71cc41", ["*.json", "*.txt", "model.safetensors"], "scores"),
    "yuvalkirstain/PickScore_v1": (
        "a4e4367c6dfa7288a00c550414478f865b875800", ["*.json", "*.txt", "model.safetensors"], "scores"),
    "laion/CLIP-ViT-H-14-laion2B-s32B-b79K": (
        "1c2b8495b28150b8a4922ee1c8edee224c284c0c", ["*.json", "*.txt"], "scores"),
    "xswu/HPSv2": (
        "697403c78157020a1ae59d23f111aa58ced35b0a", ["HPS_v2_compressed.pt"], "scores"),
    "THUDM/ImageReward": (
        "5736be03b2652728fb87788c9797b0570450ab72", ["ImageReward.pt", "med_config.json"], "scores"),
    "bert-base-uncased": (
        "86b5e0934494bd15c9632b12f734a8a67f723594", ["config.json", "tokenizer*", "vocab.txt"], "scores"),
    "zhiqiulin/clip-flant5-xxl": (
        "89bad6fffe1126b24d4360c1e1f69145eb6103aa", ["*.json", "*.model", "pytorch_model*"], "vqascore"),
    "google/flan-t5-xxl": (
        "ae7c9136adc7555eeccc78cdd960dfd60fb346ce", ["config.json", "tokenizer*", "special*", "*.model"], "vqascore"),
    "CodeGoat24/UnifiedReward-qwen-7b": (
        "7906fa68b36c4b0b42122e3a4c3a8ef93d7210a7", ["*.json", "*.txt", "*.safetensors"], "unifiedreward"),
    "google/gemma-4-31B-it": (
        "842da3794eaa0b77d5f08bae87a17459d91ff475", ["*.json", "*.jinja", "*.safetensors"], "terravis"),
}


def model(repo, download=False) -> str:
    """Local folder of a pinned model in the Hugging Face cache."""
    from huggingface_hub import snapshot_download
    revision, files, _ = MODELS[repo]
    try:
        return snapshot_download(repo, revision=revision, allow_patterns=files, local_files_only=not download)
    except FileNotFoundError:                             # huggingface_hub's LocalEntryNotFoundError
        raise SystemExit(f"{repo} is not in the Hugging Face cache; run `python benchmark.py step=prepare`") from None


def import_module_only(name, root=None):
    """Import ``package.sub.module`` without running the ``__init__`` files of its parent packages, which
    in some evaluation packages import training code and every other model."""
    parts = name.split(".")
    if root is None:
        root = next(p for p in sys.path if Path(p, parts[0]).is_dir())
    for depth in range(1, len(parts)):
        parent = ".".join(parts[:depth])
        if parent not in sys.modules:
            sys.modules[parent] = types.ModuleType(parent)
            sys.modules[parent].__path__ = [str(Path(root, *parts[:depth]))]
    return importlib.import_module(name)


def torch_device():
    """The one GPU the driver made visible, with the reduced-precision TF32 kernels off."""
    import torch
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.set_grad_enabled(False)
    return torch.device("cuda:0")
