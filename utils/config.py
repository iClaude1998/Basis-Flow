"""Configuration helpers around Hydra / OmegaConf.

``main.py`` composes the configuration with Hydra (``configs/config.yaml`` + one
``configs/backbone/*.yaml`` + one ``configs/task/*.yaml`` + command-line overrides), freezes the fully
resolved result into ``<run_dir>/config.yaml`` and starts the training ranks.  Each rank, and ``evaluation.py``, reads that frozen file, so a resumed run and an
evaluation always see exactly the recipe the run was started with.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import InterpolationResolutionError

REPO = Path(__file__).resolve().parents[1]

PATH_KEYS = ("model", "corpus", "basis", "dino", "clip", "interval_design", "excluded_uids",
             "eval_sets", "run_dir", "prompts", "out_dir", "reserved_rows", "basis_dir", "benchmark",
             "benchmark_assets", "coco_images")
# Sections that define the training recipe.  Paths, run control and inference options are excluded, so
# moving the assets or changing the checkpoint interval does not change the recipe identity.
RECIPE_SECTIONS = ("backbone", "basis_sha256", "schedule", "batch", "runtime", "student", "optimizer",
                   "loss", "discriminator", "seeds")


def register_resolvers():
    """``${repo:assets/x.json}`` -> absolute path inside this repository."""
    if not OmegaConf.has_resolver("repo"):
        OmegaConf.register_new_resolver("repo", lambda rel="": str(REPO / rel))


def freeze(cfg: DictConfig) -> DictConfig:
    """Resolve every interpolation and make the paths absolute.  Returns a plain, resolver-free config."""
    try:
        data = OmegaConf.to_container(cfg, resolve=True)
    except InterpolationResolutionError as exc:
        raise SystemExit(
            f"configuration could not be resolved: {exc}\n"
            "Export BASISFLOW_ASSET_ROOT and BASISFLOW_RUN_ROOT, or pass paths.asset_root=<dir> "
            "paths.run_root=<dir> on the command line.") from None
    for key in PATH_KEYS:
        value = data["paths"].get(key)
        if value is not None:
            # abspath, not resolve(): a cache symlink keeps its file name, and timm picks the
            # safetensors loader from the ".safetensors" suffix.
            data["paths"][key] = str(Path(str(value)).expanduser().absolute())
    return OmegaConf.create(data)


def load_frozen(path) -> DictConfig:
    cfg = OmegaConf.load(str(path))
    validate(cfg)
    return cfg


def as_dict(section):
    return OmegaConf.to_container(section, resolve=True) if OmegaConf.is_config(section) else dict(vars(section))


def recipe(cfg) -> dict:
    data = OmegaConf.to_container(cfg, resolve=True)
    return {key: data[key] for key in RECIPE_SECTIONS}


def recipe_sha256(cfg) -> str:
    return hashlib.sha256(json.dumps(recipe(cfg), sort_keys=True).encode()).hexdigest()


def validate(cfg):
    from models.backbones import available
    if str(cfg.backbone.name) not in available():
        raise ValueError(f"unknown backbone {cfg.backbone.name!r}; available: {', '.join(available())}")
    if str(cfg.corpus.mode) not in ("offline", "online"):
        raise ValueError("corpus.mode must be offline or online")
    b, r = cfg.batch, cfg.runtime
    from utils.schedule import PAIRED_PER_UPDATE
    # The multi-anchor batch algebra (3 paired samples per micro-batch, one micro-batch per anchor) is
    # written for exactly this layout.
    batch = PAIRED_PER_UPDATE.get(int(cfg.schedule.nfe))
    if (b.world_size, b.global_batch, b.gradient_accumulation) != (2, batch, 4):
        raise ValueError(f"the {cfg.schedule.nfe}-NFE trainer is defined for 2 ranks, global batch {batch}, "
                         "4 gradient micro-batches")
    rows = [int(j) for j in cfg.loss.equations]
    if not rows or rows != sorted(set(rows)) or not set(rows) <= {0, 1, 2, 3, 4}:
        raise ValueError("loss.equations must be a sorted subset of 0..4 (E1..E5)")
    if r.precision != "bfloat16" or r.tf32 is not False:
        raise ValueError("the recipe requires a bf16 backbone with TF32 disabled")
    if not 0 < float(r.memory_fraction) <= 1:
        raise ValueError("runtime.memory_fraction must be in (0, 1]")
    from utils.schedule import Schedule
    Schedule.from_config(cfg)          # raises on inconsistent stage boundaries


def missing_assets(cfg):
    """Files that must exist before any weight is loaded."""
    p = cfg.paths
    required = [Path(p.model) / "model_index.json", Path(p.corpus) / "manifest.jsonl",
                Path(p.corpus) / "manifest_stats.json", Path(p.basis), Path(p.dino),
                Path(p.clip) / "config.json", Path(p.interval_design)]
    required += [Path(x) for x in (p.excluded_uids, p.eval_sets) if x is not None]
    missing = [str(x) for x in required if not x.is_file()]
    if str(cfg.corpus.mode) == "offline" and not (Path(p.corpus) / "shards").is_dir():
        missing.append(str(Path(p.corpus) / "shards") + "  (teacher targets; or run with corpus.mode=online)")
    return missing
