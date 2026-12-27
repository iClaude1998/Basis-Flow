"""BasisFlow distillation: one process per GPU, started by ``main.py`` with the frozen configuration of the run.

The student predicts the trajectory parameters q = (v0, a1..a4) and is trained with

    the equation loss       on q predicted at the noise                                          loss/multi_interval.py
    the endpoint loss       at every sampling anchor of its own roll-out, 4 NFE only             loss/trajectory.py
    the adversarial loss    on its decoded endpoint, in the last part of the training            loss/adversarial.py

``utils/schedule.py`` says when what happens.  Samples, anchors and augmentation are functions of the update index, and
nothing draws from the global random streams once the networks are initialised, so a run that is interrupted and started
again goes on with the updates it would have made.
"""
import argparse
import contextlib
import functools
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_

from loss.adversarial import anchor_weight, discriminator_update, generator_backward
from loss.multi_interval import IntervalDesign, equation_loss
from loss.trajectory import endpoint_loss
from models.backbones import build_backbone
from models.backbones.base import Cond
from models.discriminator import Discriminator
from models.student import EMA, build_student, make_optimizer
from models.teacher import Teacher
from models.text import ClipTextEncoder
from utils.basis import BasisIntegrator
from utils.checkpoint import latest_checkpoint, resume, save_checkpoint
from utils.config import recipe_sha256, validate
from utils.data import (JOINT, WARMUP, Corpus, SampleStream, TrainingData, TrajectoryEncoder, evaluation_uids,
                        micro_batches)
from utils.distributed import any_rank, gather, log
from utils.images import save_png
from utils.io import sha_file, write_json
from utils.logger import RunLog
from utils.rng import configure_precision
from utils.schedule import TIMES, Schedule


class Trainer:
    def __init__(self, cfg, device):
        self.cfg, self.device, self.plan, paths = cfg, device, Schedule.from_config(cfg), cfg.paths
        self.rank, self.world, self.out = dist.get_rank(), dist.get_world_size(), Path(paths.run_dir)
        self.n = self.k = 0                                  # finished updates of the student and the discriminator
        self.input_hashes = {"recipe": recipe_sha256(cfg), "basis": sha_file(paths.basis),
                             "interval_design": sha_file(paths.interval_design),
                             "corpus_manifest": sha_file(Path(paths.corpus, "manifest.jsonl")),
                             "excluded_uids": paths.excluded_uids and sha_file(paths.excluded_uids)}
        if self.input_hashes["basis"] != cfg.basis_sha256:
            raise ValueError("paths.basis is not the file with the configured basis_sha256")
        self.log = RunLog(cfg, self.out, device)

        self.backbone = build_backbone(cfg)
        self.student = build_student(self.backbone, cfg.student, device)
        self.start_optimizer()
        self.text = self.backbone.load_text_encoder(device)
        self.integrator = BasisIntegrator(paths.basis, device)
        self.D = self.decoder = None                         # loaded when they are needed

        self.design = IntervalDesign(paths.interval_design, device)
        self.corpus = Corpus(paths.corpus, cfg.basis_sha256, paths.excluded_uids)
        self.data = TrainingData(self.corpus, self.record_source(), self.backbone.noise, paths.basis, self.design)
        self.stream = SampleStream(self.corpus.train, cfg.seeds.run + 10)

        checkpoint = latest_checkpoint(self.out)
        if checkpoint:
            resume(self, checkpoint)
            log(f"resumed from {checkpoint}")
        self.model = DistributedDataParallel(self.student, device_ids=[device], broadcast_buffers=False)

    def start_optimizer(self):
        self.optimizer = make_optimizer(self.student, self.cfg.optimizer)
        self.ema = EMA(self.student, self.cfg.student.ema_decay)

    def record_source(self):
        """uid -> the teacher's record of the sample: a stored one, or computed now."""
        if self.cfg.corpus.mode == "offline":
            return self.corpus.read
        teacher = Teacher(self.backbone, self.device, self.cfg.corpus.compile_teacher)
        encode = TrajectoryEncoder(self.cfg.paths.basis, self.backbone.time_grid())
        return lambda uid: encode(*teacher.rollout(self.text, self.corpus.prompts[uid], self.corpus.seeds[uid]))

    def add_discriminator(self):
        import bitsandbytes
        cfg = self.cfg.discriminator
        torch.manual_seed(self.cfg.seeds.gan)
        self.D = Discriminator(self.cfg.paths.dino).to(self.device)
        self.d_optimizer = bitsandbytes.optim.AdamW8bit(self.D.head_parameters(), lr=cfg.lr_start,
                                                        betas=tuple(cfg.betas), eps=cfg.eps,
                                                        weight_decay=cfg.weight_decay)
        self.clip = ClipTextEncoder(self.cfg.paths.clip, self.device)
        self.decoder = self.decoder or self.backbone.load_decoder(self.device)

    # ------------------------------------------------------------------ updates
    def supervised_backward(self, is_last):
        """Gradients of the equation loss and the endpoint loss, in four micro-batches.  ``is_last``: no adversarial
        micro-batch follows, so the GPUs exchange their gradients in the last of the four."""
        cfg, times, n = self.cfg, TIMES[self.plan.nfe], self.n
        batch = self.data.batch(self.stream.take(*self.plan.samples(n, self.rank, self.world)))
        cond, count = self.text.encode(batch["prompts"]), len(batch["prompts"])
        x1, y, x_end = (batch[name].to(self.device) for name in ("x1", "y", "x_end"))
        parts = micro_batches(cfg.seeds.run, self.plan.nfe, self.rank, n, count, cfg.batch.gradient_accumulation)
        values = {"L_multi": 0.0, "L_end": 0.0}
        for part, (anchor, rows) in enumerate(parts, 1):
            t, c, size = times[anchor], cond[rows], len(rows)
            with contextlib.nullcontext() if is_last and part == len(parts) else self.model.no_sync():
                if anchor == 0:                              # at the noise one prediction serves both losses
                    x = x1[rows]
                    q = q_noise = self.model(x, t, c)
                else:
                    x = self.integrator.rollout(self.student, x1[rows], c, times[:anchor + 1]).to(torch.bfloat16)
                    both = self.model(torch.cat([x, x1[rows]]), [t] * size + [1.0] * size, Cond.cat([c, c]))
                    q, q_noise = both[:size], both[size:]
                multi = equation_loss(self.design, q_noise, y[rows], cfg.loss.equations, cfg.loss.lambda_cos).sum()
                loss = cfg.loss.w_multi * multi
                values["L_multi"] += multi.detach() / count
                if cfg.loss.w_endpoint:
                    x_0 = self.integrator.advance(x, q, t, 0.0)
                    end = endpoint_loss(x_0, x_end[rows], self.design.endpoint_energy).sum()
                    loss = loss + cfg.loss.w_endpoint * end
                    values["L_end"] += end.detach() / count
                (loss / count).backward()
        return values

    def update_student(self):
        n, plan, cfg, start = self.n, self.plan, self.cfg.optimizer, time.monotonic()
        adversarial = plan.lambda_adv(n) * anchor_weight(self, n) > 0
        self.optimizer.zero_grad()
        values = self.supervised_backward(is_last=not adversarial)
        if adversarial:
            values["L_adv"] = generator_backward(self, n)
        for name, group, lr, clip in zip(("head", "lora"), self.optimizer.param_groups, plan.learning_rates(n),
                                         (cfg.head_clip, cfg.lora_clip)):
            group["lr"] = values[f"{name}_lr"] = lr
            values[f"{name}_grad_norm"] = clip_grad_norm_(group["params"], clip, error_if_nonfinite=True)
        self.optimizer.step()
        self.ema.update()
        self.n += 1
        self.record("student", {**values, "lambda_adv": plan.lambda_adv(n)}, start)

    def update_discriminator(self):
        plan, start = self.plan, time.monotonic()
        if self.D is None:
            self.add_discriminator()
        draw = ((WARMUP, self.k, 0) if self.k < plan.d_warmup else
                (JOINT, self.n, (self.k - plan.d_warmup) % plan.d_per_g))
        values = discriminator_update(self, draw, self.k)
        self.k += 1
        self.record("discriminator", values, start)

    def record(self, role, values, start):
        values = self.log.update(role, self.n, self.k, {**values, "seconds": time.monotonic() - start})
        if (self.n + self.k) % 10 == 0:
            log(f"[{self.n}/{self.plan.total_updates} student, {self.k} discriminator updates] {role}: "
                + ", ".join(f"{name} {value:.4g}" for name, value in values.items()))

    # ------------------------------------------------------------------ evaluation during training
    @functools.cached_property
    def evaluation_samples(self):
        """This GPU's part of the fixed samples: [(split, uid, whether to draw a picture, batch)]"""
        samples = [(split, uid, i < 16) for split, uids in evaluation_uids(self.corpus, self.cfg.seeds.eval).items()
                   for i, uid in enumerate(uids)]
        return [(*sample, self.data.batch([sample[1]])) for sample in samples[self.rank::self.world]]

    @torch.no_grad()
    def evaluate(self):
        """The raw and the EMA weights on 64 validation and 64 training samples, with pictures of 16 of each."""
        rows, loss = [], self.cfg.loss
        self.decoder = self.decoder or self.backbone.load_decoder(self.device)
        for weights in ("raw", "ema"):
            with self.ema.installed() if weights == "ema" else contextlib.nullcontext():
                for split, uid, picture, batch in self.evaluation_samples:
                    cond = self.text.encode(batch["prompts"])
                    x1, y, x_end = (batch[name].to(self.device) for name in ("x1", "y", "x_end"))
                    multi = equation_loss(self.design, self.student(x1, 1.0, cond), y, loss.equations, loss.lambda_cos)
                    x = self.integrator.rollout(self.student, x1, cond, TIMES[self.plan.nfe])
                    rows.append({"weights": weights, "split": split, "uid": uid, "prompt": batch["prompts"][0],
                                 "L_multi": float(multi), "endpoint_error": float((x - x_end).norm() / x_end.norm())})
                    if picture:                              # the student's image beside the teacher's
                        save_png(torch.cat([self.decoder(x)[0], self.decoder(x_end)[0]], dim=2),
                                 self.out / "previews" / f"step_{self.n:06d}" / f"{weights}_{split}_{uid}.png")
        rows = [row for part in gather(rows) for row in part]
        if self.rank == 0:
            means = {f"eval/{weights}/{split}/{name}": np.mean([r[name] for r in rows if (r["weights"], r["split"]) ==
                                                                (weights, split)])
                     for weights in ("raw", "ema") for split in ("val", "train")
                     for name in ("L_multi", "endpoint_error")}
            write_json(self.out / "eval" / f"step_{self.n:06d}.json", {"means": means, "samples": rows})
            self.log.metrics(means, self.n + self.k)

    # ------------------------------------------------------------------ the loop
    def run(self):
        plan, cfg, first = self.plan, self.cfg.train, self.n
        if self.n == 0 and 0 in cfg.eval_at:
            self.evaluate()
        while self.n < plan.total_updates:
            if any_rank((self.out / "STOP").exists(), self.device):
                save_checkpoint(self)
                break
            if self.k < plan.discriminator_updates(self.n):
                self.update_discriminator()
                continue
            if self.n == plan.restart_at:
                self.start_optimizer()
            self.update_student()
            stop = self.n == plan.total_updates or self.n - first == cfg.stop_after
            if stop or self.n % cfg.ckpt_every == 0 or self.n in cfg.eval_at:
                save_checkpoint(self)
            if self.n in cfg.eval_at:
                self.evaluate()
            if stop:
                break
        log(f"finished {self.n} of {plan.total_updates} student updates and {self.k} discriminator updates; "
            f"peak GPU memory {torch.cuda.max_memory_reserved() / 2 ** 30:.1f} GiB")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="<run_dir>/config.yaml, written by main.py")
    cfg = OmegaConf.load(parser.parse_args().config)
    validate(cfg)
    configure_precision()
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    if cfg.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    Trainer(cfg, device).run()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
