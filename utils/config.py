"""Configuration helpers around Hydra.

Hydra composes the configuration from ``configs/`` and the command line.  ``main.py`` writes the resolved result to
``<run_dir>/config.yaml``, which every training process reads, so a resumed run keeps the recipe it was started with.
"""
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf
from omegaconf.errors import InterpolationResolutionError

from utils.schedule import Schedule

REPO = Path(__file__).resolve().parents[1]
# What makes a training recipe.  Paths, run control and inference options do not.
RECIPE = ("backbone", "basis_sha256", "schedule", "batch", "deterministic", "student", "optimizer", "loss",
          "discriminator", "seeds")

OmegaConf.register_new_resolver("repo", lambda path: str(REPO / path), replace=True)        # ${repo:assets/x.json}


def freeze(cfg):
    """The configuration with every interpolation resolved and all paths absolute."""
    try:
        data = OmegaConf.to_container(cfg, resolve=True)
    except InterpolationResolutionError as error:
        raise SystemExit(f"configuration could not be resolved: {error}\nExport BASISFLOW_ASSET_ROOT and "
                         "BASISFLOW_RUN_ROOT, or pass paths.asset_root=<dir> paths.run_root=<dir>.") from None
    # absolute(), not resolve(): timm recognises a safetensors file by its suffix, which the target of a link may lack
    data["paths"] = {k: v and str(Path(v).expanduser().absolute()) for k, v in data["paths"].items()}
    return OmegaConf.create(data)


def recipe_sha256(cfg):
    data = OmegaConf.to_container(cfg)
    return hashlib.sha256(json.dumps({k: data[k] for k in RECIPE}, sort_keys=True).encode()).hexdigest()


def validate(cfg):
    """Stop on settings that the training code is not written for."""
    if cfg.corpus.mode not in ("offline", "online"):
        raise ValueError("corpus.mode must be offline or online")
    plan, batch = Schedule.from_config(cfg), cfg.batch
    # 4 NFE: every rank trains each of the four anchors with one micro-batch of 3 samples
    expected = {4: 24, 1: 32}[plan.nfe]
    if (batch.world_size, batch.global_batch, batch.gradient_accumulation) != (2, expected, 4):
        raise ValueError(f"the {plan.nfe}-NFE recipe needs 2 GPUs, global_batch={expected}, gradient_accumulation=4")
    if not set(cfg.loss.equations) <= {0, 1, 2, 3, 4} or not cfg.loss.equations:
        raise ValueError("loss.equations selects from 0..4 (E1..E5)")


def missing_assets(cfg):
    paths = cfg.paths
    files = [Path(paths.model, "model_index.json"), Path(paths.corpus, "manifest.jsonl"),
             Path(paths.corpus, "manifest_stats.json"), Path(paths.clip, "config.json"),
             *(Path(p) for p in (paths.basis, paths.dino, paths.interval_design, paths.excluded_uids) if p)]
    missing = [str(f) for f in files if not f.is_file()]
    if cfg.corpus.mode == "offline" and not Path(paths.corpus, "shards").is_dir():
        missing.append(f"{paths.corpus}/shards  (teacher targets; or run with corpus.mode=online)")
    return missing
