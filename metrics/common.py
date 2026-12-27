"""What all metrics share: image sets, result files, image loading, pinned models.

Every metric runs as ``python -m metrics.<name> <image set> ...``; ``benchmark.py`` starts them.  Most need other
package versions than the training code and run in Python environments of their own (``metrics/requirements``).
This file therefore uses the standard library, NumPy and Pillow only.

An image set is a folder:

    images.jsonl                          one line per image: uid, file, and for generated images prompt and seed
    source.json                           what the images were made from (metrics/identity.py)
    images/000/<uid>.png                  the images (``file`` may also be an absolute path: real photographs)
    metrics/<metric>/<key>/00000.json     results, one file per SHARD images (.npy for features)

``<key>`` is a hash of what a result depends on besides its image, written out in ``identity.json`` next to the
results.  Results of another version of a metric are therefore never taken for these, and stay where they are.

A result file is written when its shard is finished and never recomputed, so every metric can be stopped
and started again, and several processes can share an image set (``--num-workers``, ``--worker``).
"""
from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import sys
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from metrics.identity import key

SHARD = 400                  # images per result file; a multiple of every metric's batch size


# ---------------------------------------------------------------------- image sets and their results
class ImageSet:
    def __init__(self, folder):
        self.folder = Path(folder)
        with open(self.folder / "images.jsonl", encoding="utf-8") as f:
            self.records = [json.loads(line) for line in f]
        self.source = json.loads((self.folder / "source.json").read_text(encoding="utf-8"))

    @property
    def key(self) -> str:
        return key(self.source)

    def path(self, record) -> Path:
        return self.folder / record["file"]              # an absolute ``file`` replaces the folder

    def image(self, record):
        from PIL import Image
        try:
            with Image.open(self.path(record)) as im:
                return im.convert("RGB")
        except (OSError, SyntaxError) as error:           # PIL reports some broken files as SyntaxError
            raise SystemExit(f"{self.path(record)} is missing or damaged ({error}). Delete a damaged generated image "
                             "and start the same command again: it is made anew") from None

    def complete(self) -> bool:
        return all(self.path(r).is_file() for r in self.records)

    @property
    def shards(self):
        return range(-(-len(self.records) // SHARD))

    def shard(self, index):
        return self.records[index * SHARD:(index + 1) * SHARD]

    def results(self, metric, reference=None) -> Path:
        """Folder of a metric's results.  ``reference``: key of what the images are compared with, if anything."""
        return self.folder / "metrics" / metric / key(identity(metric, reference))

    def result_file(self, metric, index, reference=None) -> Path:
        suffix = ".npy" if metric in ("inception", "clip") else ".json"
        return self.results(metric, reference) / f"{index:05d}{suffix}"

    def unfinished(self, metric, reference=None):
        return [i for i in self.shards if not self.result_file(metric, i, reference).is_file()]

    def save(self, metric, index, results, reference=None):
        """``results``: an array [n, d] of features, or one dictionary of scores per image."""
        path = self.result_file(metric, index, reference)
        for record, x in zip(self.shard(index), results, strict=True):
            numbers = x if isinstance(x, np.ndarray) else [v for v in x.values() if isinstance(v, float)]
            if not np.isfinite(numbers).all():
                raise SystemExit(f"{metric} of {self.path(record)} is not a finite number; nothing was saved")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not (path.parent / "identity.json").is_file():
            write(path.parent / "identity.json", json.dumps(identity(metric, reference), indent=2).encode())
        if isinstance(results, np.ndarray):
            buffer = io.BytesIO()
            np.save(buffer, results)
            write(path, buffer.getvalue())
        else:
            named = {r["uid"]: x for r, x in zip(self.shard(index), results)}
            write(path, (json.dumps(named, ensure_ascii=False, indent=0) + "\n").encode())

    def features(self, metric):
        """All features [n, d] of the set; stops at a missing or damaged file."""
        shards, dimension = [], identity(metric)["settings"]["dimension"]
        for i in self.shards:
            path = self.result_file(metric, i)
            try:
                x = np.load(path, allow_pickle=False)
            except (OSError, ValueError, EOFError) as error:
                raise damaged(path, error) from None
            if x.shape != (len(self.shard(i)), dimension):
                raise damaged(path, f"it holds {x.shape} numbers instead of {(len(self.shard(i)), dimension)}")
            if not np.isfinite(x).all():
                raise damaged(path, "it holds NaN or infinite values")
            shards.append(x)
        return np.concatenate(shards)

    def scores(self, metric, reference=None):
        """Per-image dictionaries in the order of the set, or None while shards are missing."""
        if self.unfinished(metric, reference):
            return None
        found = []
        for i in self.shards:
            path = self.result_file(metric, i, reference)
            try:
                named = json.loads(path.read_text(encoding="utf-8"))
                found += [named[r["uid"]] for r in self.shard(i)]
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise damaged(path, error) from None
        return found


def write(path, data: bytes):
    """Write through a temporary file, so that a result file is complete or does not exist."""
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def damaged(path, error):
    return SystemExit(f"{path} is missing or damaged ({error}). Delete it and start the same command again: only this "
                      "file is computed anew")


def check_paired(student, teacher):
    """Stop unless both sets hold the same images in the same order: identifier, prompt and noise seed."""
    if len(student.records) != len(teacher.records):
        raise SystemExit(f"{student.folder} holds {len(student.records)} images and {teacher.folder} "
                         f"{len(teacher.records)}; they cannot be compared")
    for i, (a, b) in enumerate(zip(student.records, teacher.records)):
        for field in ("uid", "prompt", "seed"):
            if field not in a or a[field] != b.get(field):
                raise SystemExit(f"{student.folder} and {teacher.folder} are not paired: image {i} has {field} "
                                 f"{a.get(field)!r} in the first and {b.get(field)!r} in the second")


def run(metric, description, load_model, *extra_arguments, reference=lambda args: None):
    """The command line of a metric.  ``load_model(args) -> score(images, records) -> results`` of one shard;
    the model is loaded only if a shard is unfinished."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("images", nargs="+", help="image set folders")
    p.add_argument("--assets", help="folder of `benchmark.py step=prepare`")
    p.add_argument("--logs", help="folder for the logs of the vLLM servers")
    p.add_argument("--memory-fraction", type=float, default=0.9, help="GPU memory of a vLLM server")
    p.add_argument("--start-timeout", type=float, default=1800, help="seconds a vLLM server may take to load")
    p.add_argument("--num-workers", type=int, default=1, help="split the shards over this many processes ...")
    p.add_argument("--worker", type=int, default=0, help="... this one takes index %% num_workers == worker")
    for name, options in extra_arguments:
        p.add_argument(name, **options)
    args = p.parse_args()
    if args.assets:
        os.environ["TORCH_HOME"] = args.assets            # Inception and AlexNet weights
    score, compared_with = None, reference(args)
    for folder in args.images:
        images = ImageSet(folder)
        for i in images.unfinished(metric, compared_with):
            if i % args.num_workers != args.worker:
                continue
            score = score or load_model(args)
            images.save(metric, i, score(images, images.shard(i)), compared_with)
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


# ---------------------------------------------------------------------- pinned models and files
FILES = {                    # file in the asset folder: (metric, SHA-256, URL); small, fetched on first use
    "hub/checkpoints/pt_inception-2015-12-05-6726825d.pth": (
        "inception", "6726825d0af5f729cebd5821db510b11b1cfad8faad88a03f1befd49fb9129b2",
        "https://github.com/mseitzer/pytorch-fid/releases/download/fid_weights/pt_inception-2015-12-05-6726825d.pth"),
    "hub/checkpoints/alexnet-owt-7be5be79.pth": (
        "lpips", "7be5be791159472b1fbf3c69796f7cb30dca7ad8466c2df70058c37116cdee02",
        "https://download.pytorch.org/models/alexnet-owt-7be5be79.pth"),
    "sac+logos+ava1-l14-linearMSE.pth": (
        "scores", "21dd590f3ccdc646f0d53120778b296013b096a035a2718c9cb0d511bff0f1e0",
        "https://raw.githubusercontent.com/christophschuhmann/improved-aesthetic-predictor/"
        "6934dd81792f086e613a121dbce43082cb8be85e/sac%2Blogos%2Bava1-l14-linearMSE.pth"),
}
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


def identity(metric, reference=None) -> dict:
    """What a result of a metric depends on besides its image.  Changing any of it starts new results."""
    module = importlib.import_module(f"metrics.{metric}")
    found = {"settings": module.SETTINGS, "packages": module.PACKAGES,
             "models": {repo: revision for repo, (revision, _, used_by) in MODELS.items() if metric in used_by.split()},
             "files": {name: sha256 for name, (used_by, sha256, _) in FILES.items() if metric == used_by}}
    return {**found, "reference": reference} if reference else found


def model(repo, download=False) -> str:
    """Local folder of a pinned model in the Hugging Face cache."""
    from huggingface_hub import snapshot_download
    revision, files, _ = MODELS[repo]
    try:
        folder = Path(snapshot_download(repo, revision=revision, allow_patterns=files, local_files_only=not download))
    except FileNotFoundError:                             # huggingface_hub's LocalEntryNotFoundError
        raise SystemExit(f"{repo} is not in the Hugging Face cache; run step=prepare with the same preset") from None
    # an interrupted download leaves a folder with files missing
    needed = {f for f in files if "*" not in f}
    for index in folder.glob("*.index.json"):
        needed |= set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
    missing = sorted(f for f in needed if not (folder / f).is_file())
    if missing:
        raise SystemExit(f"the download of {repo} is not complete ({', '.join(missing[:3])}); run step=prepare again "
                         "with the same preset")
    return str(folder)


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
