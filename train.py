"""BasisFlow distillation — one training rank.

Started by ``main.py`` (one process per GPU through ``torch.distributed.run``) with the frozen
configuration of the run:

    python -m torch.distributed.run --standalone --nproc_per_node=2 train.py --config <run_dir>/config.yaml

The student predicts trajectory parameters ``q = (v0, a1..a4)`` under the frozen global temporal basis.
Supervision (see ``utils/schedule.py``), from the first update:

  4-NFE   0.375 * multi-interval equation loss (E2-E5, q predicted at the noise anchor)
          + 0.375 * endpoint loss from each sampling anchor of a student roll-out
  1-NFE   multi-interval equation loss (E1-E5, q predicted at the noise anchor)
  from gan_start, + lambda_adv * the image-space adversarial term

The optimizer and the EMA of the 4-NFE student start afresh once, at restart_at.  A student update uses 24
(4-NFE) or 32 (1-NFE) paired teacher trajectories over 2 ranks and 4 gradient micro-batches per rank.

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
from loss.trajectory import endpoint_loss
from models import discriminator as VD
from models.backbones import Cond, build_backbone
from models.student import EMA, EmaSwap, build_student, make_optimizer, param_groups
from models.teacher import Teacher
from models.text import ClipTextEncoder
from utils.basis import BasisIntegrator
from utils.checkpoint import assert_synced, latest_checkpoint, restore, save_checkpoint
from utils.config import load_frozen, recipe_sha256
from utils.data import (MICRO_PAIRED, PER_RANK_PAIRED, CorpusIndex, CorpusReader, IntervalTargets,
                        OnlineReader, PairedSequence, TrajectoryEncoder, anchor_plan, assemble_paired,
                        gan_anchor, load_eval_sets)
from utils.distributed import barrier, collective_bad, distributed, log, rank_world
from utils.io import append_jsonl, atomic_write_json, sha_file
from utils.logger import RunLogger, grad_norms, save_preview, start_wandb
from utils.rng import preserve_rng, rng_state_bundle, rng_state_restore, seed_everything
from utils.schedule import START_ANCHORS, Schedule

PSNR_MSE_FLOOR = 1e-10


# ------------------------------------------------------------------ lazily loaded frozen models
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


def restart_optimizer(ctx):
    """A new AdamW, and a new EMA that starts from the current raw weights.  The weights, the clocks and the
    training stream go on; ``Schedule.learning_rates`` begins both warm-ups again at the same update."""
    ctx.opt = make_optimizer(ctx.head_p, ctx.lora_p, ctx.cfg.optimizer)
    ctx.ema = EMA(ctx.student, decay=float(ctx.cfg.student.ema_decay))
    ctx.restarted = True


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
    result = np.zeros(12, dtype=np.float64)
    size = per // accum
    assert size * accum == per
    for m in range(accum):
        lo, hi = m * size, (m + 1) * size
        # DDP synchronises gradients on the last backward of the update only
        sync = contextlib.nullcontext() if m == accum - 1 and not gan_active else model.no_sync()
        with sync:
            q = model(x[lo:hi], timestep_of(1., dev, size), *cond[lo:hi])
            loss, nmse, cosine = five_equation_loss(ctx.op, q.reshape(size, 5, -1), y[lo:hi], lam=lam,
                                                    rows=ctx.equations)
            (loss.sum() / per).backward()
        result[0] += float(loss.detach().sum()) / per
        result[2:7] += nmse.detach().double().sum(0).cpu().numpy() / per
        result[7:12] += cosine.detach().double().sum(0).cpu().numpy() / per
    return result


def multianchor_backward(ctx, model, paired, n, gan_active):
    """Four-anchor supervision: per rank 12 paired samples, 4 micro-batches of 3, one anchor each.

    Every non-trivial anchor state is produced by the current raw student rolling out from noise under
    no_grad (re-predicting q at each segment start) and is detached: no back-propagation through earlier
    segments, no teacher states as inputs.

      multi-interval loss  q at the ORIGINAL noise x1 (the targets belong to the teacher trajectory from
                           that start), equations E2-E5
      endpoint loss        the anchor state's direct read-out to t = 0 against the stored teacher endpoint

    The update minimises w_multi * L_multi + w_end * L_end, each averaged over the 24 paired samples.
    """
    cfg, dev, student, integrator = ctx.cfg, ctx.dev, ctx.student, ctx.integrator
    timestep_of = ctx.backbone.timestep
    lam = float(cfg.loss.lambda_cos)
    wm, we = float(cfg.loss.w_multi), float(cfg.loss.w_endpoint)
    rank, _ = rank_world()
    plan = anchor_plan(cfg.seeds.run, rank, n)
    cond = ctx.text.encode(paired["prompts"])
    x1, y, xe = paired["x1"].to(dev), paired["y"].to(dev), paired["x_end"].to(dev)
    P = MICRO_PAIRED
    microbatches = []
    with torch.no_grad():
        for m, a in enumerate(plan["anchor_order"]):
            pos = plan["paired_groups"][m]
            xa = integrator.rollout(student, x1[pos].float(), a, cond[pos]).to(torch.bfloat16).detach()
            microbatches.append((a, pos, START_ANCHORS[a], xa))
    result = np.zeros(12, dtype=np.float64)
    last = len(microbatches) - 1
    for m, (a, pos, t, xa) in enumerate(microbatches):
        sync = contextlib.nullcontext() if m == last and not gan_active else model.no_sync()
        with sync:
            if a == 0:
                # the anchor state IS x1: one forward serves the multi-interval and the endpoint loss
                q_anchor = q_x1 = model(xa, timestep_of(t, dev, P), *cond[pos]).float()
            else:
                inputs = torch.cat([xa, x1[pos]])
                ts = torch.cat([timestep_of(t, dev, P), timestep_of(1., dev, P)])
                q = model(inputs, ts, *Cond.cat([cond[pos], cond[pos]]))
                q_anchor, q_x1 = q[:P].float(), q[P:].float()
            lm, nmse, cosine = five_equation_loss(ctx.op, q_x1.reshape(P, 5, -1), y[pos], lam=lam,
                                                  rows=ctx.equations)
            end = integrator.endpoint(xa, q_anchor, t)
            le = endpoint_loss(end, xe[pos], ctx.E4)
            ((wm*lm.sum() + we*le.sum()) / PER_RANK_PAIRED).backward()
        result[:2] += [float(lm.detach().sum())/PER_RANK_PAIRED, float(le.detach().sum())/PER_RANK_PAIRED]
        result[2:7] += nmse.detach().double().sum(0).cpu().numpy()/PER_RANK_PAIRED
        result[7:12] += cosine.detach().double().sum(0).cpu().numpy()/PER_RANK_PAIRED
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
                                                        b["y"].to(ctx.dev), lam=lam, rows=ctx.equations)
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
                               "L_multi": float(loss[0]), "endpoint_rel": float(rel),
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
        opt=opt, ema=EMA(student, decay=float(cfg.student.ema_decay)), restarted=False,
        D=None, dopt=None, clip=None, dec=None, teacher=None,
        integrator=BasisIntegrator(paths.basis, dev),
        text=backbone.load_text_encoder(dev, per_sample=False),
        op=op, equations=tuple(int(j) for j in cfg.loss.equations), E4=float(op.E64[4]), index=index, reader=reader, targets=targets, sequence=sequence,
        train_uids=index.train_uids, binding=binding, input_hashes=input_hashes,
        counts=dict(student_updates=0, d_updates=0, paired_exposures=0), logger=None)

    if online:
        # The frozen teacher computes the targets of new paired samples as they are drawn.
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
    n, k = restore(ctx, prior, ensure_gan) if prior else (0, 0)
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
            if n == plan.restart_at and not ctx.restarted:      # after the checkpoint and evaluation of n
                restart_optimizer(ctx)
                log(f"G={n}: new student optimizer, EMA and learning-rate warm-up")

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
            # the anchor the generator micro-batch of this update will draw (4-NFE: weight 0 at the noise anchor)
            anchor = gan_anchor(cfg.seeds.gan, plan.nfe, "joint", n, plan.d_per_g)
            active = lam * plan.omega(START_ANCHORS[anchor]) > 0
            lrh, lrl = plan.learning_rates(n)
            ctx.opt.param_groups[0]["lr"] = lrh
            ctx.opt.param_groups[1]["lr"] = lrl
            ctx.opt.zero_grad(set_to_none=True)
            batch = assemble_paired(index, reader, targets, sequence.take(*plan.paired_slice(n, rank, world)))
            t0 = time.monotonic()
            losses = multianchor_backward(ctx, model, batch, n, active) if plan.multianchor() else \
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
            base = (float(cfg.loss.w_multi)*vals[0] + float(cfg.loss.w_endpoint)*vals[1]
                    if plan.multianchor() else vals[0])
            row = {"global_step": n+1, "phase": plan.phase(n, k), "d_step": k,
                   "L_multi": vals[0], "L_end": vals[1], "L_base": base,
                   "L_adv_weighted": vals[12], "L_total": base+vals[12],
                   "lambda_adv": lam, "gan_active": active, "head_lr": lrh, "lora_lr": lrl,
                   "head_grad_preclip": float(gh), "lora_grad_preclip": float(gl),
                   "paired_count": plan.paired_count(),
                   "seconds_student": time.monotonic()-t0,
                   **{f"eq{j}_nmse": vals[2+j] for j in range(5)},
                   **{f"eq{j}_cosine": vals[7+j] for j in range(5)}}
            ctx.counts["student_updates"] += 1
            ctx.counts["paired_exposures"] += plan.paired_count()
            n += 1
            logger.student(n, k, row, adv_stats, postclip)
            if rank == 0:
                append_jsonl(out / "logs/trace.jsonl", row)
                if n % 10 == 0:
                    log(f"[{row['phase']}] G={n}/{plan.total_updates} D={k} L_multi={vals[0]:.5f} "
                        f"L_end={vals[1]:.5f} lambda_GAN={lam:.3f}")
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
