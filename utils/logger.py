"""Observation only: nothing here touches an optimizer, a loss, sampling or a training RNG stream.

Every optimizer update is appended to ``<run_dir>/logs/optimizer_events.jsonl`` and mirrored in
``PROGRESS.json``; Weights & Biases is optional and configured through the usual environment variables
(``WANDB_MODE``, ``WANDB_ENTITY``, ``WANDB_PROJECT``, ``WANDB_NAME``).
"""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from loss.adversarial import D_KEYS
from utils.io import append_jsonl, atomic_write_json
from utils.rng import preserve_rng


def grad_norms(head_p, lora_p):
    return [float(torch.linalg.vector_norm(torch.stack([p.grad.detach().float().norm()
                                                        for p in ps if p.grad is not None])))
            for ps in (head_p, lora_p)]


def start_wandb(out, plan, binding, run_name):
    """One W&B run per training run; an offline node gets a fresh local segment for every resume."""
    mode = os.environ.get("WANDB_MODE", "online").lower()
    if mode not in ("online", "offline"):
        raise ValueError("WANDB_MODE must be online or offline")
    if mode == "offline":
        os.environ.setdefault("WANDB_DISABLE_GIT", "true")
    import wandb
    path = Path(out) / "wandb_run_id.txt"
    rid = path.read_text().strip() if path.exists() else uuid.uuid4().hex[:8]
    path.write_text(rid + "\n")              # written before init: retries cannot create several runs
    run = wandb.init(entity=os.environ.get("WANDB_ENTITY") or None,
                     project=os.environ.get("WANDB_PROJECT", "basisflow"),
                     group=os.environ.get("WANDB_RUN_GROUP", f"basisflow-{plan.nfe}step"),
                     name=os.environ.get("WANDB_NAME", run_name),
                     id=uuid.uuid4().hex[:8] if mode == "offline" else rid,
                     resume="allow" if mode == "online" else None, mode=mode, dir=str(out),
                     config=dict(schedule=plan.preview(), binding=binding, experiment_id=rid,
                                 total_student_updates=plan.total_updates,
                                 total_discriminator_updates=plan.expected_d(plan.total_updates)))
    for clock in ("student_updates", "discriminator_updates", "total_optimizer_updates"):
        run.define_metric(clock)
    run.define_metric("*", step_metric="total_optimizer_updates")
    return run


class RunLogger:
    def __init__(self, ctx, out, run):
        self.ctx, self.out, self.run = ctx, Path(out), run

    def _emit(self, row, role, seconds):
        # every rank participates; the slowest rank describes the critical path
        v = torch.tensor([seconds, torch.cuda.max_memory_allocated(self.ctx.dev) / 2 ** 30],
                         device=self.ctx.dev, dtype=torch.float64)
        dist.all_reduce(v, op=dist.ReduceOp.MAX)
        sec, alloc = v.cpu().tolist()
        row.update(role=role, seconds_role=sec, peak_allocated_gib=alloc)
        if self.ctx.rank == 0:
            append_jsonl(self.out / "logs/optimizer_events.jsonl", row)
            atomic_write_json(self.out / "PROGRESS.json", row)
            if self.run:
                with preserve_rng():
                    self.run.log(row)

    def discriminator(self, n, k, info, values):
        plan = self.ctx.schedule
        v = values.detach().clone()
        dist.all_reduce(v)
        v /= dist.get_world_size()
        vals = v.cpu().tolist()
        assert np.isfinite(vals).all()
        row = dict(student_updates=n, discriminator_updates=k, total_optimizer_updates=n + k,
                   phase="discriminator_warmup" if info["phase"] == "warmup" else plan.phase(n, k),
                   lambda_adv=plan.lambda_adv(n), d_lr=info["lr"], d_optimizer_stepped=info["stepped"],
                   **dict(zip(D_KEYS, vals)))
        self._emit(row, "discriminator_" + info["phase"], info["sec"])

    def student(self, n, k, row, adv, postclip):
        v = torch.as_tensor(adv, device=self.ctx.dev, dtype=torch.float64).clone()
        dist.all_reduce(v)
        v /= dist.get_world_size()
        a = v.cpu().tolist()
        row = dict(row)
        row.update(student_updates=n, discriminator_updates=k, total_optimizer_updates=n + k,
                   L_adv_anchor_weighted=a[0], L_adv_unweighted=-a[2] if row["gan_active"] else None,
                   head_grad_postclip=postclip[0], lora_grad_postclip=postclip[1])
        self._emit(row, "student", row["seconds_student"])

    def evaluation(self, n, rows):
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, rows)
        if self.ctx.rank or not self.run:
            return
        flat = [r for part in gathered for r in part]
        metrics = {}
        for variant in ("raw", "ema"):
            for split in ("val", "train"):
                rs = [r for r in flat if r["variant"] == variant and r["split"] == split]
                for key in ("L_multi", "endpoint_rel", "endpoint_rel_one_step", "psnr_db"):
                    vs = [r[key] for r in rs if key in r]
                    if vs:
                        metrics[f"eval/{variant}/{split}/{key}"] = float(np.mean(vs))
        latest = self.out / "PROGRESS.json"
        clock = json.loads(latest.read_text()) if latest.exists() else dict(
            student_updates=n, discriminator_updates=0, total_optimizer_updates=n)
        metrics.update({x: clock[x] for x in ("student_updates", "discriminator_updates",
                                               "total_optimizer_updates")})
        import wandb
        folder = self.out / "previews" / f"step_{n:06d}"
        paths = [p for variant in ("raw", "ema") for split in ("val", "train")
                 for p in sorted(folder.glob(f"{variant}_{split}_*.png"))[:4]]
        with preserve_rng():
            if paths:
                metrics["fixed_previews"] = [wandb.Image(str(p), caption=p.stem) for p in paths]
            self.run.log(metrics)


def save_preview(out, n, variant, split, uid, pred, truth, prompt):
    """Side-by-side PNG: student prediction (left) and stored teacher endpoint (right)."""
    from PIL import Image
    folder = Path(out) / "previews" / f"step_{n:06d}"
    folder.mkdir(parents=True, exist_ok=True)
    pair = torch.cat((pred, truth), dim=2).permute(1, 2, 0).clamp(0, 1).mul(255).round().byte().numpy()
    Image.fromarray(pair).save(folder / f"{variant}_{split}_{uid:08d}.png")
    (folder / f"{variant}_{split}_{uid:08d}.txt").write_text(
        prompt + "\nLeft: prediction. Right: stored teacher endpoint.\n")
