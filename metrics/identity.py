"""What images are made from, as plain dictionaries, so that stored work is reused only where it is still valid.

Three kinds of work are kept, each with an identity of its own:

    images              <image set>/source.json: prompts and noise seeds, base model, resolution, text encoding and
                        batch sizes; for a student also its checkpoint, basis and sampling times, for the teacher its
                        guidance and time grid.  A set with another identity is never overwritten: benchmark.py stops
    features, scores    metrics/<metric>/<key>/, <key> = hash of the metric's settings, package versions and pinned
                        weights (metrics/common.py)
    distances           metrics/<distance>/<key>.json, <key> = hash of the definition, the features and the reference

So another metric version recomputes that metric and no image, and another reference recomputes one distance.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from utils.io import sha_file

# what a diffusers component folder is loaded from; variants such as model.bf16-00001-of-00002.safetensors are not
LOADED = {"safetensors", "index", "json", "model", "txt"}


def key(identity) -> str:
    """A short name for an identity."""
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


def differences(old, new, name="") -> list:
    """One line per value that differs, e.g. "sampler.guidance_scale: 4.5, now 5.0"."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [line for k in sorted({*old, *new})
                for line in differences(old.get(k), new.get(k), f"{name}.{k}" if name else k)]
    return [] if old == new else [f"{name}: {str(old)[:60]}, now {str(new)[:60]}"]


def manifest(records) -> str:
    """The prompts and seeds of a dataset as published (prompts_and_seeds.jsonl): one line per image, in order.

    Seeds are strings, because many JSON readers turn integers of this size into doubles and round them; the text is
    plain ASCII, so it does not depend on the encoding a reader assumes."""
    return "".join(json.dumps({"rank": i, "uid": r["uid"], "prompt": r["prompt"], "seed": str(r["seed"])}) + "\n"
                   for i, r in enumerate(records))


def base_model(folder) -> dict:
    """{component: SHA-256 over the names and contents of the files it is loaded from} of a diffusers model folder.

    The scheduler is left out: neither sampler uses it."""
    folder = Path(folder)
    index = json.loads((folder / "model_index.json").read_text(encoding="utf-8"))
    files = {name: sorted(p for p in (folder / name).iterdir() if set(p.name.split(".")[1:]) <= LOADED and p.is_file())
             for name, value in index.items()
             if isinstance(value, list) and name != "scheduler" and (folder / name).is_dir()}
    everything = [p for paths in files.values() for p in paths]
    with ThreadPoolExecutor(8) as pool:
        hashes = dict(zip(everything, pool.map(sha_file, everything)))
    return {name: hashlib.sha256("".join(f"{hashes[p]}  {p.name}\n" for p in paths).encode()).hexdigest()
            for name, paths in files.items()}


def student_images(cfg, model, checkpoint_sha256, basis_sha256) -> dict:
    """``cfg``: the resolved configuration as plain dictionaries; ``model`` from ``base_model``."""
    from utils.schedule import ANCHORS
    backbone, student = cfg["backbone"], cfg["student"]
    return {"model": "student", "base_model": model, "checkpoint_sha256": checkpoint_sha256,
            "weights": str(cfg["inference"]["weights"]), "basis_sha256": basis_sha256,
            "sampling_times": list(ANCHORS) if cfg["schedule"]["nfe"] == 4 else [1.0, 0.0],
            "student": {**{k: student[k] for k in ("head", "lora_rank", "lora_alpha")},
                        "lora_targets": backbone["lora_targets"]},
            "resolution": backbone["resolution"],
            "text": {"max_sequence_length": backbone["text"]["max_sequence_length"]},
            "batch": cfg["images"]["student_batch"], "decode_batch": cfg["images"]["decode_batch"]}


def teacher_images(cfg, model) -> dict:
    """The part of this that ``metadata.json`` repeats says which teacher the published statistics describe."""
    backbone = cfg["backbone"]
    return {"model": "teacher", "base_model": model, "sampler": dict(backbone["teacher"]),
            "resolution": backbone["resolution"], "text": dict(backbone["text"]),
            "batch": cfg["images"]["teacher_batch"], "decode_batch": cfg["images"]["decode_batch"]}
