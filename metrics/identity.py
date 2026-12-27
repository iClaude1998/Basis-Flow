"""What stored work was made from, so that it is reused only where it is still valid.

    images              <image set>/source.json: prompts and noise seeds, base model, resolution, text encoding and
                        batch sizes; for a student also its checkpoint, basis and sampling times, for the teacher its
                        sampler.  benchmark.py stops at a set with another identity and never overwrites it
    features, scores    metrics/<metric>/<key>/, where <key> is a hash of the metric's settings, package versions and
                        pinned weights
    distances           metrics/<distance>/<key>.json, with a hash of the definition, the features and the reference

So another version of a metric recomputes that metric and no image, and another reference one distance.
"""
import hashlib
import importlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from metrics.assets import FILES, MODELS
from utils.io import sha_file
from utils.schedule import TIMES

# what a diffusers component is loaded from; variants such as model.bf16-00001-of-00002.safetensors are not
LOADED = {"safetensors", "index", "json", "model", "txt"}
SPEED = {"images": 40, "warmup": 8}      # the time per image is a median over these, without the first ones


def key(identity):
    """A short name for an identity."""
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:12]


def differences(old, new, name=""):
    """One line per value that differs, e.g. "sampler.guidance_scale: 4.5, now 5.0"."""
    if isinstance(old, dict) and isinstance(new, dict):
        return [line for k in sorted({*old, *new})
                for line in differences(old.get(k), new.get(k), f"{name}.{k}" if name else k)]
    return [] if old == new else [f"{name}: {str(old)[:60]}, now {str(new)[:60]}"]


def manifest(records):
    """The prompts and seeds of a dataset as published (prompts_and_seeds.jsonl): one line per image, in order.

    Seeds are strings, because many JSON readers turn integers of this size into doubles and round them; the text is
    plain ASCII, so it does not depend on the encoding a reader assumes."""
    return "".join(json.dumps({"rank": i, "uid": r["uid"], "prompt": r["prompt"], "seed": str(r["seed"])}) + "\n"
                   for i, r in enumerate(records))


def base_model(folder):
    """{component of a diffusers model: hash over the names and contents of the files it is loaded from}

    The scheduler is left out, because neither sampler uses it."""
    found = {}
    with ThreadPoolExecutor(8) as pool:
        for part, value in json.loads(Path(folder, "model_index.json").read_text(encoding="utf-8")).items():
            if isinstance(value, list) and part != "scheduler" and Path(folder, part).is_dir():
                files = sorted(p for p in Path(folder, part).iterdir()
                               if p.is_file() and set(p.name.split(".")[1:]) <= LOADED)
                lines = [f"{sha256}  {p.name}\n" for sha256, p in zip(pool.map(sha_file, files), files)]
                found[part] = hashlib.sha256("".join(lines).encode()).hexdigest()
    return found


def student_images(cfg, model, checkpoint_sha256, basis_sha256):
    """``cfg``: the resolved configuration as plain dictionaries; ``model``: from ``base_model``"""
    backbone, student = cfg["backbone"], cfg["student"]
    return {"model": "student", "base_model": model, "checkpoint_sha256": checkpoint_sha256,
            "weights": cfg["inference"]["weights"], "basis_sha256": basis_sha256,
            "sampling_times": list(TIMES[cfg["schedule"]["nfe"]]),
            "student": {**{k: student[k] for k in ("head", "lora_rank", "lora_alpha")},
                        "lora_targets": backbone["lora_targets"]},
            "resolution": backbone["resolution"],
            "text": {"max_sequence_length": backbone["text"]["max_sequence_length"]},
            "batch": cfg["images"]["student_batch"], "decode_batch": cfg["images"]["decode_batch"]}


def teacher_images(cfg, model):
    """``metadata.json`` repeats this for the published statistics."""
    backbone = cfg["backbone"]
    return {"model": "teacher", "base_model": model, "sampler": backbone["teacher"],
            "resolution": backbone["resolution"], "text": backbone["text"],
            "batch": cfg["images"]["teacher_batch"], "decode_batch": cfg["images"]["decode_batch"]}


def metric(name, reference=None):
    """What a result of a metric depends on besides its image.  ``reference``: key of the set it compares with."""
    module = importlib.import_module(f"metrics.{name}")
    found = {"settings": module.SETTINGS, "packages": module.PACKAGES,
             "models": {repo: revision for repo, (revision, _, used_by) in MODELS.items() if name in used_by.split()},
             "files": {file: sha256 for file, (used_by, sha256, _) in FILES.items() if name == used_by}}
    return {**found, "reference": reference} if reference else found
