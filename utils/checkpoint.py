"""Exact-resume checkpoints.

A checkpoint folder ``checkpoint-s<student>-d<discriminator>`` holds

    state.pt          head, LoRA, EMA, both optimizers, discriminator heads, clocks, data cursor
    rng_rank<r>.pt    the global RNG streams of every rank
    manifest.json     SHA-256 of the files above; its presence marks the checkpoint complete

The student and discriminator clocks count optimizer updates.  A resumed run continues bit-for-bit:
parameters, EMA, optimizer moments, per-rank RNG and the (counter-based) data assignment are restored.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from models.student import lora_state, load_lora_state
from utils.distributed import barrier, distributed, rank_world
from utils.io import atomic_write_json, sha_file
from utils.rng import rng_state_bundle, rng_state_restore

FORMAT = "basisflow_staged_v1"
WEIGHTS_FORMAT = "basisflow_weights_v1"     # released sampling weights (one safetensors file)


def tensor_hash(value):
    """Exact byte digest of nested tensors (including bf16); not a floating-point sum."""
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            t = x.detach().cpu().contiguous()
            h.update(str((str(t.dtype), tuple(t.shape))).encode())
            h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        elif isinstance(x, np.ndarray):
            h.update(str((x.dtype, x.shape)).encode())
            h.update(x.tobytes())
        else:
            h.update(repr(x).encode())

    visit(value)
    return h.hexdigest()


def state_digest(ctx):
    d = {"head": tensor_hash(ctx.student.head.state_dict()),
         "lora": tensor_hash(lora_state(ctx.student)),
         "ema": tensor_hash(ctx.ema.state_dict()),
         "optimizer": tensor_hash(ctx.opt.state_dict())}
    if ctx.D is not None:
        d.update(discriminator=tensor_hash(ctx.D.heads.state_dict()),
                 d_optimizer=tensor_hash(ctx.dopt.state_dict()))
    return d


def assert_synced(ctx):
    """All ranks must hold identical parameters, EMA, optimizer state and spectral-norm buffers."""
    d = state_digest(ctx)
    if distributed():
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, d)
        if any(g != gathered[0] for g in gathered):
            raise RuntimeError("DDP state divergence (parameters/EMA/optimizer/SN)")
    return d


def save_checkpoint(ctx, out, n, k):
    rank, _ = rank_world()
    plan = ctx.schedule
    folder = Path(out) / "checkpoints" / f"checkpoint-s{n:06d}-d{k:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    digests = assert_synced(ctx)
    if rank == 0:
        payload = {"format": FORMAT, "student_step": n, "d_step": k,
                   "phase": plan.phase(n, k), "optimizer_phase": ctx.optimizer_phase,
                   "optimizer_resets": ctx.optimizer_resets,
                   "head": ctx.student.head.state_dict(), "lora": lora_state(ctx.student),
                   "ema": ctx.ema.state_dict(), "optimizer": ctx.opt.state_dict(),
                   "d_heads": ctx.D.heads.state_dict() if ctx.D is not None else None,
                   "d_optimizer": ctx.dopt.state_dict() if ctx.dopt is not None else None,
                   "paired_cursor": plan.paired_before(n), "sequence": ctx.sequence.state(),
                   "binding": ctx.binding, "input_hashes": ctx.input_hashes,
                   "curriculum": plan.preview(), "learning_rates_next": plan.learning_rates(n),
                   "counters": ctx.counts, "digests": digests}
        torch.save(payload, folder / "state.pt.tmp")
        os.replace(folder / "state.pt.tmp", folder / "state.pt")
    torch.save({"rank": rank, "student_step": n, "d_step": k, "rng": rng_state_bundle()},
               folder / f"rng_rank{rank}.pt")
    barrier()
    if rank == 0:
        files = {p.name: sha_file(p) for p in folder.iterdir() if p.name != "manifest.json"}
        atomic_write_json(folder / "manifest.json", {"files": files, "student_step": n, "d_step": k})
    barrier()
    return folder


def latest_checkpoint(out):
    entries = []
    for folder in (Path(out) / "checkpoints").glob("checkpoint-s*-d*"):
        if (folder / "manifest.json").is_file():
            m = json.loads((folder / "manifest.json").read_text())
            entries.append(((m["student_step"], m["d_step"]), folder))
    return max(entries, default=(None, None))[1]


def verify_manifest(path):
    manifest = json.loads((Path(path) / "manifest.json").read_text())
    for name, digest in manifest["files"].items():
        if Path(name).name != name or sha_file(Path(path) / name) != digest:
            raise RuntimeError("checkpoint manifest mismatch")
    return manifest


def restore(ctx, path, ensure_gan, ensure_teacher):
    """Load a checkpoint into the live training context.  Returns (student_step, d_step)."""
    rank, _ = rank_world()
    plan = ctx.schedule
    path = Path(path)
    verify_manifest(path)
    saved = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    if saved["format"] != FORMAT or saved["binding"] != ctx.binding:
        raise RuntimeError("checkpoint is from another recipe")
    if saved["input_hashes"] != ctx.input_hashes or saved["curriculum"] != plan.preview():
        raise RuntimeError("frozen inputs or schedule changed")
    n, k = saved["student_step"], saved["d_step"]
    if not 0 <= n <= plan.total_updates or not 0 <= k <= plan.expected_d(n):
        raise RuntimeError("invalid optimizer clocks")
    if n > plan.gan_start and k != plan.expected_d(n):
        raise RuntimeError("D:G clock mismatch")
    if saved["paired_cursor"] != plan.paired_before(n):
        raise RuntimeError("paired data cursor mismatch")
    ctx.sequence.check_state(saved["sequence"])
    ctx.student.head.load_state_dict(saved["head"])
    load_lora_state(ctx.student, saved["lora"])
    ctx.ema.load_state_dict(saved["ema"])
    ctx.opt.load_state_dict(saved["optimizer"])
    ctx.optimizer_phase = saved["optimizer_phase"]
    expected_phase = plan.optimizer_phase(n)
    # A boundary save can be immediately before the weights-only transition into the multi-anchor stage.
    if ctx.optimizer_phase != expected_phase and not (
            plan.nfe == 4 and n == plan.pretrain_updates and ctx.optimizer_phase == "pretrain"):
        raise RuntimeError("optimizer phase does not match student clock")
    ctx.optimizer_resets = saved["optimizer_resets"]
    ctx.counts = saved["counters"]
    if saved["d_heads"] is not None:
        if n < plan.gan_start:
            raise RuntimeError("GAN state before the GAN boundary")
        ensure_gan(ctx)
        ctx.D.heads.load_state_dict(saved["d_heads"])
        ctx.dopt.load_state_dict(saved["d_optimizer"])
    elif k:
        raise RuntimeError("missing discriminator state")
    if state_digest(ctx) != saved["digests"]:
        raise RuntimeError("restored tensors differ from checkpoint")
    rng = torch.load(path / f"rng_rank{rank}.pt", map_location="cpu", weights_only=False)
    if (rng["rank"], rng["student_step"], rng["d_step"]) != (rank, n, k):
        raise RuntimeError("per-rank RNG checkpoint mismatch")
    ensure_teacher(ctx, n)
    rng_state_restore(rng["rng"])
    return n, k


def load_inference_state(path):
    """Read what sampling needs from a training checkpoint folder (its ``state.pt``) or from a released
    weights file (``*.safetensors``, see ``export_inference_weights``).  No training context."""
    path = Path(path)
    if path.suffix == ".safetensors":
        return load_released_weights(path)
    if not (path / "manifest.json").is_file() or not (path / "state.pt").is_file():
        raise FileNotFoundError(f"incomplete checkpoint: {path}")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False, mmap=True)
    if state["format"] != FORMAT or state.get("check_mode", False):
        raise ValueError("unsupported or debug checkpoint")
    return state


# ---------------------------------------------------------------- released sampling weights
def export_inference_weights(checkpoint, out_file):
    """Write the sampling weights of a training checkpoint — the EMA of the trajectory head and of the
    LoRA adapters, in the student's parameter order — to one safetensors file, with what the sampler
    checks (number of evaluations, hash of the temporal basis) and the training clocks as metadata.
    The frozen SANA weights are not included."""
    from safetensors.torch import save_file
    state = load_inference_state(checkpoint)
    names, shadow = state["ema"]["names"], state["ema"]["shadow"]
    tensors = {n: t.detach().contiguous().clone() for n, t in zip(names, shadow)}
    meta = {"format": WEIGHTS_FORMAT, "weights": "ema", "names": json.dumps(names),
            "nfe": str(int(state["curriculum"]["nfe"])), "basis_sha256": str(state["input_hashes"]["basis"]),
            "student_step": str(int(state["student_step"])), "d_step": str(int(state["d_step"]))}
    out = Path(out_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    save_file(tensors, str(tmp), metadata=meta)
    os.replace(tmp, out)
    return out


def load_released_weights(path):
    """A released weights file -> the subset of a checkpoint state that sampling reads."""
    from safetensors import safe_open
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != WEIGHTS_FORMAT:
            raise ValueError(f"not a BasisFlow weights file: {path}")
        names = json.loads(meta["names"])
        shadow = [f.get_tensor(n) for n in names]
    return {"format": WEIGHTS_FORMAT, "released": True,
            "ema": {"names": names, "shadow": shadow},
            "curriculum": {"nfe": int(meta["nfe"])},
            "input_hashes": {"basis": meta["basis_sha256"]},
            "student_step": int(meta["student_step"]), "d_step": int(meta["d_step"])}
