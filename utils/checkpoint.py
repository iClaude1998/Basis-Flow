"""Checkpoints of a training run, and the files in which weights are released.

    checkpoints/checkpoint-s<student updates>-d<discriminator updates>/
        state.pt         the student's weights, their EMA, the discriminator's heads and both optimizers
        manifest.json    the SHA-256 of state.pt; written last, so that it marks a complete checkpoint
"""
import hashlib
import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from models.student import load_weights, trainable
from utils.distributed import gather
from utils.io import atomic, sha_file, write_json

FORMAT = "basisflow_staged_v1"
WEIGHTS_FORMAT = "basisflow_weights_v1"


def digest(value):
    """SHA-256 of nested tensors, bit for bit."""
    h = hashlib.sha256()

    def visit(x):
        if torch.is_tensor(x):
            h.update(f"{x.dtype}{tuple(x.shape)}".encode())
            h.update(x.detach().cpu().contiguous().flatten().view(torch.uint8).numpy())
        elif isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for item in x:
                visit(item)
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def save_checkpoint(trainer):
    t = trainer
    state = {"student_step": t.n, "d_step": t.k, "head": t.student.head.state_dict(),
             "lora": {name: p.detach() for name, p in trainable(t.student)[1].items()},
             "ema": t.ema.state_dict(), "optimizer": t.optimizer.state_dict(),
             "d_heads": t.D.heads.state_dict() if t.D else None,
             "d_optimizer": t.d_optimizer.state_dict() if t.D else None}
    if len(set(gather(digest(state)))) > 1:
        raise RuntimeError("the GPUs do not hold the same weights and optimizer states any more")
    if t.rank == 0:
        folder = t.out / "checkpoints" / f"checkpoint-s{t.n:06d}-d{t.k:06d}"
        with atomic(folder / "state.pt") as tmp:
            torch.save({"format": FORMAT, "curriculum": t.plan.preview(), "input_hashes": t.input_hashes, **state}, tmp)
        write_json(folder / "manifest.json", {"files": {"state.pt": sha_file(folder / "state.pt")},
                                              "student_step": t.n, "d_step": t.k})
    dist.barrier()


def latest_checkpoint(run_dir):
    """The folder of the last complete checkpoint, or None."""
    folders = (m.parent for m in Path(run_dir).glob("checkpoints/checkpoint-s*-d*/manifest.json"))
    return max(folders, key=lambda folder: folder.name, default=None)


def verify(folder):
    """The state.pt of a checkpoint, if it is the file that the training wrote."""
    path, manifest = Path(folder) / "state.pt", Path(folder) / "manifest.json"
    if not (path.is_file() and manifest.is_file()):
        raise FileNotFoundError(f"{folder} is not a complete checkpoint (state.pt and manifest.json)")
    if sha_file(path) != json.loads(manifest.read_text())["files"]["state.pt"]:
        raise RuntimeError(f"{path} is damaged: its SHA-256 is not the one in manifest.json")
    return path


def resume(trainer, folder):
    """Continue from a checkpoint of the same recipe."""
    t, state = trainer, torch.load(verify(folder), map_location="cpu", weights_only=False)
    if state["format"] != FORMAT or state["input_hashes"] != t.input_hashes:
        raise RuntimeError(f"{folder} belongs to another recipe, basis, interval design or corpus")
    t.n, t.k = state["student_step"], state["d_step"]
    load_weights(t.student, state, "raw")
    t.ema.load_state_dict(state["ema"])
    t.optimizer.load_state_dict(state["optimizer"])
    if state["d_heads"]:
        t.add_discriminator()
        t.D.heads.load_state_dict(state["d_heads"])
        t.d_optimizer.load_state_dict(state["d_optimizer"])


# ---------------------------------------------------------------------- weights for sampling
def load_inference_state(path):
    """What sampling needs, from a checkpoint folder or from a released ``*.safetensors`` file."""
    path = Path(path)
    if path.suffix != ".safetensors":
        state = torch.load(path / "state.pt", map_location="cpu", weights_only=False, mmap=True)
        if state["format"] != FORMAT:
            raise ValueError(f"unknown checkpoint format in {path}")
        return state
    with safe_open(path, framework="pt") as f:
        about = f.metadata() or {}
        if about.get("format") != WEIGHTS_FORMAT:
            raise ValueError(f"not a BasisFlow weights file: {path}")
        names = json.loads(about["names"])
        return {"ema": {"names": names, "shadow": [f.get_tensor(n) for n in names]},
                "curriculum": {"nfe": int(about["nfe"])}, "input_hashes": {"basis": about["basis_sha256"]},
                "student_step": int(about["student_step"]), "d_step": int(about["d_step"])}


def export_weights(checkpoint, path):
    """Write the EMA weights of a checkpoint to one safetensors file; SANA's own weights are not in it."""
    state = load_inference_state(checkpoint)
    names = state["ema"]["names"]
    about = {"format": WEIGHTS_FORMAT, "weights": "ema", "names": json.dumps(names),
             "nfe": str(state["curriculum"]["nfe"]), "basis_sha256": state["input_hashes"]["basis"],
             "student_step": str(state["student_step"]), "d_step": str(state["d_step"])}
    with atomic(path) as tmp:
        save_file({n: s.contiguous().clone() for n, s in zip(names, state["ema"]["shadow"])}, tmp, metadata=about)
