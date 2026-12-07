"""BasisFlow distillation — one training rank.

Started by ``main.py`` (one process per GPU through ``torch.distributed.run``) with the frozen
configuration of the run:

    python -m torch.distributed.run --standalone --nproc_per_node=2 train.py --config <run_dir>/config.yaml

The student predicts trajectory parameters ``q = (v0, a1..a4)`` under the frozen global temporal basis.
Supervision, by stage (see ``utils/schedule.py``):

  one-step stage      multi-interval equation loss on q predicted at the noise anchor
  four-anchor stage   0.5 * multi-interval equation loss (still at the noise anchor)
                      + 0.5 * endpoint loss from a student roll-out anchor
                      + intra-segment guidance on fresh-noise samples (one teacher query each)
  adversarial stage   the stage's supervision + lambda_adv * image-space adversarial term

A student update uses a global batch of 32 over 2 ranks and 4 gradient micro-batches per rank.

The teacher targets of the paired samples are read from the precomputed corpus (``corpus.mode=offline``)
or computed by the frozen teacher as the samples are drawn (``corpus.mode=online``); the training loop is
the same in both.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from loss.adversarial import discriminator_update, generator_adversarial_backward
from loss.multi_interval import FiveEquationOperator, five_equation_loss
from loss.trajectory import endpoint_loss, isg_loss
from models import discriminator as VD
from models.backbones import Cond, build_backbone
from models.student import EMA, EmaSwap, build_student, make_optimizer, param_groups
from models.teacher import Teacher
from models.text import ClipTextEncoder
from utils.basis import BasisIntegrator
from utils.checkpoint import assert_synced, latest_checkpoint, restore, save_checkpoint
from utils.config import load_frozen, recipe_sha256
from utils.data import (MICRO_ISG, MICRO_PAIRED, PER_RANK_ISG, PER_RANK_PAIRED, CorpusIndex, CorpusReader,
                        IntervalTargets, OnlineReader, PairedSequence, TrajectoryEncoder, anchor_plan,
                        assemble_paired, gan_anchor, isg_noise, load_eval_sets)
from utils.distributed import barrier, collective_bad, distributed, log, rank_world
from utils.io import append_jsonl, atomic_write_json, sha_file
from utils.logger import RunLogger, grad_norms, save_preview, start_wandb
from utils.rng import preserve_rng, rng_state_bundle, rng_state_restore, seed_everything
from utils.schedule import START_ANCHORS, Schedule

PSNR_MSE_FLOOR = 1e-10
PER_RANK_ROWS = PER_RANK_PAIRED + PER_RANK_ISG        # 16: the per-rank loss denominator


# ------------------------------------------------------------------ lazily loaded frozen models
def apply_optimizer_phase(ctx, n):
    """Entering the four-anchor stage keeps the raw weights and both clocks, and rebuilds the student
    optimizer and the EMA.  This is the only reset of the run."""
    phase = ctx.schedule.optimizer_phase(n)
    if ctx.optimizer_phase == phase:
        return False
    if ctx.optimizer_phase != "pretrain" or phase != "multianchor":
        raise RuntimeError("invalid optimizer-phase transition")
    ctx.opt = make_optimizer(ctx.head_p, ctx.lora_p, ctx.cfg.optimizer)
    ctx.ema = EMA(ctx.student, decay=float(ctx.cfg.student.ema_decay))
    ctx.optimizer_phase = phase
    ctx.optimizer_resets += 1
    return True


def ensure_teacher(ctx, n):
    if not ctx.schedule.multianchor(n) or ctx.teacher is not None:
        return
    # The one-step student never enters this branch and never loads a teacher.
    with preserve_rng(), torch.random.fork_rng(devices=[ctx.dev] if ctx.dev.type == "cuda" else []):
        ctx.teacher = Teacher(ctx.backbone, ctx.dev)


def ensure_gan(ctx):
    if ctx.D is not None:
        return
    d_cfg = ctx.cfg.discriminator
    with preserve_rng(), torch.random.fork_rng(devices=[ctx.dev]):
        import bitsandbytes as bnb
        torch.manual_seed(int(ctx.cfg.seeds.gan))
        D = VD.build_discriminator(ctx.cfg.paths.dino, ctx.dev)
        clip = ClipTextEncoder(ctx.cfg.paths.clip, ctx.dev)
        dec = ctx.dec or ctx.backbone.load_decoder(ctx.dev)
    opt = bnb.optim.AdamW8bit(VD.head_params(D), lr=float(d_cfg.lr_start),
                              betas=tuple(float(b) for b in d_cfg.betas), eps=float(d_cfg.eps),
                              weight_decay=float(d_cfg.weight_decay))
    if distributed():
        with torch.no_grad():
            for _, tensor in sorted(D.heads.state_dict().items()):
                dist.broadcast(tensor, src=0)
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {id(p) for p in VD.head_params(D)}
    assert not any(p.requires_grad for p in D.dino.parameters())
    assert not any(p.requires_grad for p in clip.m.parameters())
    assert not any(p.requires_grad for p in dec.parameters())
    ctx.D, ctx.dopt, ctx.clip, ctx.dec = D, opt, clip, dec


# ------------------------------------------------------------------ supervised backward passes
def one_step_backward(ctx, model, batch, gan_active):
    """Multi-interval equation loss only: q predicted once at the noise anchor (x1, t = 1)."""
    dev = ctx.dev
    accum = int(ctx.cfg.batch.gradient_accumulation)
    lam = float(ctx.cfg.loss.lambda_cos)
    per = len(batch["uids"])
    timestep_of = ctx.backbone.timestep
    cond = ctx.text.encode(batch["prompts"])
    x = batch["x1"].to(dev)
    y = batch["y"].to(dev)
    result = np.zeros(13, dtype=np.float64)
    size = per // accum
    assert size * accum == per
    for m in range(accum):
        lo, hi = m * size, (m + 1) * size
        # DDP synchronises gradients on the last backward of the update only
        sync = contextlib.nullcontext() if m == accum - 1 and not gan_active else model.no_sync()
        with sync:
            q = model(x[lo:hi], timestep_of(1., dev, size), *cond[lo:hi])
            loss, nmse, cosine = five_equation_loss(ctx.op, q.reshape(size, 5, -1), y[lo:hi], lam=lam)
            (loss.sum() / per).backward()
        result[0] += float(loss.detach().sum()) / per
        result[3:8] += nmse.detach().double().sum(0).cpu().numpy() / per
        result[8:13] += cosine.detach().double().sum(0).cpu().numpy() / per
    return result


def multianchor_backward(ctx, model, paired, n, gan_active):
    """Four-anchor supervision: per rank 12 paired + 4 guidance samples, one micro-batch per anchor.

    Every non-trivial anchor state is produced by the current raw student rolling out from noise under
    no_grad (re-predicting q at each segment start) and is detached: no back-propagation through earlier
    segments, no teacher states as inputs.

      five-equation loss   q at the ORIGINAL noise x1 (the targets belong to the teacher trajectory
                           from that start), for the micro-batch's 3 paired samples
      endpoint loss        the anchor state's direct read-out to t = 0 against the stored teacher endpoint
      guidance loss        the student's advance over the anchor's segment (t -> r) against: one guided
                           teacher Euler step t -> s, then the student from s to r (no gradient)
    """
    cfg, dev, student, integrator = ctx.cfg, ctx.dev, ctx.student, ctx.integrator
    timestep_of = ctx.backbone.timestep
    lam = float(cfg.loss.lambda_cos)
    w5, we, wi = float(cfg.loss.w_five_eq), float(cfg.loss.w_endpoint), float(cfg.loss.lambda_isg)
    rank, _ = rank_world()
    plan = anchor_plan(cfg.seeds.run, len(ctx.train_uids), rank, n)
    prompts, noises = [], []
    for item in plan["isg"]:
        uid = int(ctx.train_uids[item["train_index"]])
        prompts.append(ctx.index.prompt[uid])
        noises.append(isg_noise(cfg.seeds.run, rank, n, item["m"], ctx.backbone.latent_shape))
    cond = ctx.text.encode(paired["prompts"] + prompts)
    cond_p, cond_i = cond[:PER_RANK_PAIRED], cond[PER_RANK_PAIRED:]      # paired rows, guidance rows
    x1, y, xe = paired["x1"].to(dev), paired["y"].to(dev), paired["x_end"].to(dev)
    P = MICRO_PAIRED                                    # rows [0, P) paired, row P the guidance sample
    microbatches = []
    with torch.no_grad():
        for m, a in enumerate(plan["anchor_order"]):
            pos, item = plan["paired_groups"][m], plan["isg"][m]
            t, r, s = item["t"], item["r"], item["s"]
            cm = Cond.cat([cond_p[pos], cond_i[m:m+1]])
            start = torch.cat([x1[pos].float(), noises[m].to(dev).unsqueeze(0)])
            xa = integrator.rollout(student, start, a, cm).to(torch.bfloat16).detach()
            vt = ctx.teacher.velocity(xa[P:P+1], t, cond_i[m:m+1], ctx.text.uncond)
            xs = xa[P:P+1].float() - (t-s) * vt
            target = integrator.step(student, xs, s, r, cond_i[m:m+1]).detach()
            microbatches.append((a, pos, t, r, xa, target, cm))
    result = np.zeros(13, dtype=np.float64)
    last = len(microbatches) - 1
    for m, (a, pos, t, r, xa, target, cm) in enumerate(microbatches):
        sync = contextlib.nullcontext() if m == last and not gan_active else model.no_sync()
        with sync:
            if a == 0:
                # the anchor state IS x1: one forward serves the five-equation and the endpoint loss
                q = model(xa, timestep_of(t, dev, P + MICRO_ISG), *cm)
                q_anchor = q_x1 = q[:P].float()
                q_isg = q[P:].float()
            else:
                inputs = torch.cat([xa[:P], x1[pos], xa[P:]])
                ts = torch.cat([timestep_of(t, dev, P), timestep_of(1., dev, P),
                                timestep_of(t, dev, MICRO_ISG)])
                q = model(inputs, ts, *Cond.cat([cond_p[pos], cond_p[pos], cond_i[m:m+1]]))
                q_anchor, q_x1, q_isg = q[:P].float(), q[P:2*P].float(), q[2*P:].float()
            l5, nmse, cosine = five_equation_loss(ctx.op, q_x1.reshape(P, 5, -1), y[pos], lam=lam)
            end = integrator.endpoint(xa[:P], q_anchor, t)
            le = endpoint_loss(end, xe[pos], ctx.E4)
            pred = integrator.advance(xa[P:], q_isg, t, r)
            li = isg_loss(pred, target)
            ((w5*l5.sum() + we*le.sum() + wi*li.sum()) / PER_RANK_ROWS).backward()
        result[:3] += [float(l5.detach().sum())/PER_RANK_PAIRED, float(le.detach().sum())/PER_RANK_PAIRED,
                       float(li.detach().sum())/PER_RANK_ISG]
        result[3:8] += nmse.detach().double().sum(0).cpu().numpy()/PER_RANK_PAIRED
        result[8:13] += cosine.detach().double().sum(0).cpu().numpy()/PER_RANK_PAIRED
    return result


# ------------------------------------------------------------------ fixed evaluation during training
def psnr_db(pred, ref) -> float:
    mse = float((pred.double() - ref.double()).pow(2).mean())
    return float(10.0 * np.log10(1.0 / max(mse, PSNR_MSE_FLOOR)))


@torch.no_grad()
def evaluate(ctx, n, eval_sets, out, images=True):
    """Fixed paired latent metrics (64 validation + 64 training samples, raw and EMA weights) and decoded
    previews of the first 16 per split.  Leaves weights, modes and every RNG stream as it found them."""
    plan = ctx.schedule
    timestep_of = ctx.backbone.timestep
    lam = float(ctx.cfg.loss.lambda_cos)
    rank, world = rank_world()
    snapshot = rng_state_bundle()
    was_training = ctx.student.training
    ctx.student.eval()
    if images and ctx.dec is None:
        ctx.dec = ctx.backbone.load_decoder(ctx.dev)
    rows = []
    try:
        for variant in ("raw", "ema"):
            scope = EmaSwap(ctx.student, ctx.ema) if variant == "ema" else contextlib.nullcontext()
            with scope:
                for split in ("val", "train"):
                    uids = eval_sets[f"{split}_uids"][:64]
                    for uid in uids[rank::world]:
                        b = assemble_paired(ctx.index, ctx.reader, ctx.targets, [uid])
                        cond = ctx.text.encode(b["prompts"])
                        x = b["x1"].to(ctx.dev)
                        q = ctx.student(x, timestep_of(1., ctx.dev, 1), *cond).float()
                        loss, _, _ = five_equation_loss(ctx.op, q.reshape(1, 5, -1),
                                                        b["y"].to(ctx.dev), lam=lam)
                        x_one = ctx.integrator.advance(x, q, 1., 0.)
                        if plan.nfe == 4:
                            x_out = ctx.integrator.advance(x, q, 1., .75)
                            for t, r in ((.75, .5), (.5, .25), (.25, 0.)):
                                x_out = ctx.integrator.step(ctx.student, x_out, t, r, cond)
                        else:
                            x_out = x_one
                        truth = b["x_end"].to(ctx.dev).reshape_as(x_out)
                        rel = (x_out-truth).norm()/truth.norm().clamp_min(1e-30)
                        rec = {"variant": variant, "split": split, "uid": int(uid), "nfe": plan.nfe,
                               "L5": float(loss[0]), "endpoint_rel": float(rel),
                               "endpoint_rel_one_step": float((x_one-truth).norm()/truth.norm().clamp_min(1e-30))}
                        if images and uid in uids[:16]:
                            a = ctx.dec.decode01_cpu(x_out)
                            b_rgb = ctx.dec.decode01_cpu(truth)
                            rec["psnr_db"] = psnr_db(a[0], b_rgb[0])
                            save_preview(out, n, variant, split, int(uid), a[0], b_rgb[0], b["prompts"][0])
                        rows.append(rec)
        gathered = [None] * world
        if distributed():
            dist.all_gather_object(gathered, rows)
        else:
            gathered[0] = rows
        if rank == 0:
            all_rows = [r for part in gathered for r in part]
            atomic_write_json(out / "eval" / f"step_{n:06d}.json",
                              {"student_step": n, "nfe": plan.nfe, "rows": all_rows,
                               "scope": "paired64 latent; first16 decoded per split"})
        ctx.logger.evaluation(n, rows)
        return rows
    finally:
        ctx.student.train(was_training)
        ctx.student.transformer.eval()
        rng_state_restore(snapshot)


# ------------------------------------------------------------------ training
def distill(cfg):
    plan = Schedule.from_config(cfg)
    run_cfg = cfg.train
    if int(run_cfg.ckpt_every) <= 0 or int(run_cfg.stop_after) < 0:
        raise SystemExit("invalid checkpoint/stop interval")
    if bool(cfg.runtime.deterministic):
        # must precede the first cuBLAS handle; main.py also exports it for the whole process
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        raise SystemExit("distillation requires CUDA")
    dist.init_process_group("nccl")
    rank, world = rank_world()
    if world != int(cfg.batch.world_size):
        raise RuntimeError(f"this recipe requires {cfg.batch.world_size} ranks / global batch {cfg.batch.global_batch}")
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    memory_fraction = float(os.environ.get("BASISFLOW_MEMORY_FRACTION", cfg.runtime.memory_fraction))
    if not 0 < memory_fraction <= 1:
        raise ValueError("BASISFLOW_MEMORY_FRACTION must be in (0,1]")
    torch.cuda.set_per_process_memory_fraction(memory_fraction, local)
    dev = torch.device("cuda", local)
    seed_everything(int(cfg.seeds.run) + rank)

    out = Path(cfg.paths.run_dir)
    (out / "logs").mkdir(parents=True, exist_ok=True)
    paths = cfg.paths
    binding = {"recipe_sha256": recipe_sha256(cfg),
               "excluded_uids_sha256": sha_file(paths.excluded_uids) if paths.excluded_uids else None}
    if sha_file(paths.basis) != cfg.basis_sha256:
        raise RuntimeError("frozen basis identity mismatch")

    # ---- data
    backbone = build_backbone(cfg)                    # reads configuration files only
    index = CorpusIndex(paths.corpus, cfg.basis_sha256, cache_dir=out / "data",
                        excluded_uids=paths.excluded_uids, log=log)
    online = str(cfg.corpus.mode) == "online"
    if online:
        reader = OnlineReader(backbone, index, TrajectoryEncoder(paths.basis, backbone.time_grid()),
                              cache_size=int(cfg.corpus.cache))
    else:
        reader = CorpusReader(paths.corpus, backbone, index, max_handles=64)
    op = FiveEquationOperator(paths.interval_design, device=dev)
    targets = IntervalTargets(op, paths.basis, cfg.basis_sha256, reader)
    sequence = PairedSequence(index.train_uids, seed=int(cfg.seeds.run) + 10)
    if rank == 0:
        load_eval_sets(out / "data", int(cfg.seeds.eval), index=index, latent_shape=backbone.latent_shape)
    barrier()
    eval_sets = torch.load(out / "data/eval_sets.pt", map_location="cpu", weights_only=False)

    # ---- student
    student = build_student(backbone, cfg.student, dev)
    hp, lp = param_groups(student)
    assert {id(p) for p in student.parameters() if p.requires_grad} == {id(p) for p in hp+lp}
    opt = make_optimizer(hp, lp, cfg.optimizer)
    input_hashes = {"corpus_manifest_stats": sha_file(Path(paths.corpus) / "manifest_stats.json"),
                    "corpus_manifest": sha_file(Path(paths.corpus) / "manifest.jsonl"),
                    "basis": sha_file(paths.basis), "design": sha_file(paths.interval_design),
                    "eval_sets": sha_file(out / "data/eval_sets.pt")}
    ctx = SimpleNamespace(
        cfg=cfg, schedule=plan, dev=dev, rank=rank, backbone=backbone, student=student, head_p=hp, lora_p=lp,
        opt=opt,
        ema=EMA(student, decay=float(cfg.student.ema_decay)), optimizer_phase="pretrain", optimizer_resets=0,
        D=None, dopt=None, clip=None, dec=None, teacher=None,
        integrator=BasisIntegrator(paths.basis, dev),
        text=backbone.load_text_encoder(dev, per_sample=False),
        op=op, E4=float(op.E64[4]), index=index, reader=reader, targets=targets, sequence=sequence,
        train_uids=index.train_uids, binding=binding, input_hashes=input_hashes,
        counts=dict(student_updates=0, d_updates=0, paired_exposures=0, isg_exposures=0), logger=None)

    if online:
        # The teacher that computes the targets is the one the guidance stage queries: load it now.
        with preserve_rng(), torch.random.fork_rng(devices=[dev]):
            ctx.teacher = Teacher(backbone, dev, compile_mode=cfg.corpus.compile_teacher)
            seconds = ctx.teacher.warm_up(ctx.text)
        if seconds:
            log(f"teacher sampler compiled ({cfg.corpus.compile_teacher}) in {seconds:.0f}s")
        reader.attach(ctx.teacher, ctx.text)
        reader.pin(eval_sets["val_uids"][:64] + eval_sets["train_uids"][:64])     # the fixed evaluation samples
        log("corpus.mode=online: every new paired sample costs one teacher trajectory "
            f"({backbone.time_grid().steps} guided steps)")

    # ---- resume
    prior = latest_checkpoint(out)
    n, k = restore(ctx, prior, ensure_gan, ensure_teacher) if prior else (0, 0)
    ensure_teacher(ctx, n)
    model = DDP(student, device_ids=[local], broadcast_buffers=False, find_unused_parameters=False)
    assert_synced(ctx)

    run = None
    wandb_error = [None]
    if rank == 0 and bool(run_cfg.wandb):
        try:
            with preserve_rng():
                run = start_wandb(out, plan, binding, str(cfg.run_name))
        except Exception as exc:
            wandb_error[0] = f"{type(exc).__name__}: {exc}"
    dist.broadcast_object_list(wandb_error, src=0)
    if wandb_error[0]:
        raise RuntimeError("W&B initialization failed (set train.wandb=false to run without it): " + wandb_error[0])
    ctx.logger = logger = RunLogger(ctx, out, run)

    milestones = {x for x in (0, 2000, 4000, 8000, 12000, 16000, 20000, 21000, 22000, 26000, 30000,
                              plan.gan_start, plan.gan_start + plan.gan_ramp) if x <= plan.total_updates}
    do_eval, images = bool(run_cfg.eval), bool(run_cfg.images)
    start = n
    student.train()
    student.transformer.eval()
    if n == 0 and do_eval:
        evaluate(ctx, n, eval_sets, out, images=images)
    try:
        while n < plan.total_updates:
            if collective_bad((out / "STOP").exists(), dev):
                save_checkpoint(ctx, out, n, k)
                break
            if apply_optimizer_phase(ctx, n):
                if rank == 0:
                    append_jsonl(out / "logs/transitions.jsonl", {
                        "student_step": n, "event": "weights_only_multianchor_transition",
                        "optimizer_resets": ctx.optimizer_resets})
            ensure_teacher(ctx, n)

            # ---- discriminator: warm-up once at gan_start, then d_per_g updates before every G update
            if n >= plan.gan_start:
                ensure_gan(ctx)
                while k < plan.d_warmup:
                    info, d_values, bad = discriminator_update(ctx, "warmup", k, 0, k)
                    if bad:
                        raise FloatingPointError("nonfinite discriminator warm-up")
                    k += 1
                    ctx.counts["d_updates"] += 1
                    logger.discriminator(n, k, info, d_values)
                    if collective_bad((out / "STOP").exists(), dev):
                        save_checkpoint(ctx, out, n, k)
                        log(f"WARMUP_CHECKPOINT_STOP student_step={n} d_step={k}")
                        return 0
                    if k % 100 == 0 or k == plan.d_warmup:
                        save_checkpoint(ctx, out, n, k)
                assert k == plan.expected_d(n)
                for sub in range(plan.d_per_g):
                    info, d_values, bad = discriminator_update(ctx, "joint", n, sub, k)
                    if bad:
                        raise FloatingPointError("nonfinite discriminator update")
                    k += 1
                    ctx.counts["d_updates"] += 1
                    logger.discriminator(n, k, info, d_values)

            # ---- student
            lam = plan.lambda_adv(n)
            # the anchor the generator micro-batch of this update will draw; (1-t)^2 is 0 at the noise anchor
            anchor = gan_anchor(cfg.seeds.gan, plan.nfe, "joint", n, plan.d_per_g)
            active = lam * plan.omega(START_ANCHORS[anchor]) > 0
            lrh, lrl = plan.learning_rates(n)
            ctx.opt.param_groups[0]["lr"] = lrh
            ctx.opt.param_groups[1]["lr"] = lrl
            ctx.opt.zero_grad(set_to_none=True)
            global_uids = sequence.take(plan.paired_before(n), plan.paired_count(n))
            per = plan.paired_count(n) // world
            batch = assemble_paired(index, reader, targets, global_uids[rank*per:(rank+1)*per])
            t0 = time.monotonic()
            losses = multianchor_backward(ctx, model, batch, n, active) if plan.multianchor(n) else \
                one_step_backward(ctx, model, batch, active)
            adv_value = 0.
            adv_stats = np.zeros(6, dtype=np.float64)
            if active:
                _, v = generator_adversarial_backward(ctx, model, n, lam)
                adv_value = float(v[1])
                adv_stats = v.detach()
            gh = torch.nn.utils.clip_grad_norm_(hp, float(cfg.optimizer.head_clip))
            gl = torch.nn.utils.clip_grad_norm_(lp, float(cfg.optimizer.lora_clip))
            if collective_bad(not np.isfinite(losses).all() or not torch.isfinite(gh) or
                              not torch.isfinite(gl) or not np.isfinite(adv_value), dev):
                raise FloatingPointError("nonfinite student loss or gradient")
            postclip = grad_norms(hp, lp)
            ctx.opt.step()
            ctx.ema.update()
            ctx.opt.zero_grad(set_to_none=True)

            # ---- bookkeeping
            values = torch.tensor([*losses, adv_value], device=dev, dtype=torch.float64)
            dist.all_reduce(values)
            values /= world
            vals = values.cpu().tolist()
            base = .375*vals[0]+.375*vals[1]+.25*vals[2] if plan.multianchor(n) else vals[0]
            row = {"global_step": n+1, "phase": plan.phase(n, k), "d_step": k,
                   "L5": vals[0], "L_end": vals[1], "L_isg": vals[2], "L_base": base,
                   "L_adv_weighted": vals[13], "L_total": base+vals[13],
                   "lambda_adv": lam, "gan_active": active, "head_lr": lrh, "lora_lr": lrl,
                   "head_grad_preclip": float(gh), "lora_grad_preclip": float(gl),
                   "paired_count": plan.paired_count(n), "isg_count": plan.isg_count(n),
                   "seconds_student": time.monotonic()-t0,
                   **{f"eq{j}_nmse": vals[3+j] for j in range(5)},
                   **{f"eq{j}_cosine": vals[8+j] for j in range(5)}}
            ctx.counts["student_updates"] += 1
            ctx.counts["paired_exposures"] += plan.paired_count(n)
            ctx.counts["isg_exposures"] += plan.isg_count(n)
            n += 1
            logger.student(n, k, row, adv_stats, postclip)
            if rank == 0:
                append_jsonl(out / "logs/trace.jsonl", row)
                if n % 10 == 0:
                    log(f"[{row['phase']}] G={n}/{plan.total_updates} D={k} L5={vals[0]:.5f} "
                        f"ISG={vals[2]:.5f} lambda_GAN={lam:.3f}")
            stopping = bool(int(run_cfg.stop_after) and n-start >= int(run_cfg.stop_after))
            if n % int(run_cfg.ckpt_every) == 0 or n in milestones or stopping:
                save_checkpoint(ctx, out, n, k)
            if n in milestones and do_eval:
                evaluate(ctx, n, eval_sets, out, images=images)
            if stopping:
                break
        digests = assert_synced(ctx)
        if n == plan.total_updates:
            assert (n, k, n+k) == (plan.total_updates, plan.expected_d(n), plan.total_updates+plan.expected_d(n))
            assert (ctx.counts["student_updates"], ctx.counts["d_updates"]) == (n, k)
        if rank == 0:
            atomic_write_json(out / "RUN_STATUS.json", {
                "status": "COMPLETE" if n == plan.total_updates else "STOPPED",
                "student_step": n, "d_step": k, "total_optimizer_updates": n+k,
                "updates_this_process": n-start, "digests": digests, "counts": ctx.counts,
                "peak_allocated_gb_rank0": torch.cuda.max_memory_allocated(dev)/2**30,
                "binding": binding})
    finally:
        if run:
            run.finish()
        barrier()
        dist.destroy_process_group()
    log(f"TRAIN_EXIT_OK student_updates={n} d_updates={k}; complete={n == plan.total_updates}")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="frozen run configuration written by main.py")
    args = parser.parse_args(argv)
    return distill(load_frozen(args.config))


if __name__ == "__main__":
    sys.exit(main())
