"""Adversarial supervision in image space (SenseFlow VFM discriminator, hinge loss).

    real  I_T = VAEdecode(x0^T)        x0^T: the stored teacher endpoint latent of a training sample
    fake  I_S = VAEdecode(x_hat_0)     x_hat_0 = S(sg(x_tj); t_j -> 0): the student's endpoint read-out
                                       from its own roll-out state at a random anchor t_j
    D(I, text embedding, psi(I_T))     the discriminator also sees the teacher image's DINO features

    L_D   = E[relu(1 - D(real))] + E[relu(1 + D(fake))]
    L_adv = -E[ omega(t_j) * D(fake) ]            omega(t) = t^2  (the paper's (t_m - 1)^2; 1 at the noise)
    L_G   = L_supervised + lambda_adv(n) * L_adv

Real and fake share the sample: same prompt, same noise.  Sampling is counter-based and separate from
every supervised stream.  ``phase='warmup'``: step = warm-up index, sub = 0.  ``phase='joint'``: step =
student update n, sub = 0..d_per_g-1 for the discriminator updates preceding it and sub = d_per_g for
its generator micro-batch.

Spectral normalisation runs one power iteration per forward in train mode only.  Discriminator updates
run the heads in train mode; the generator step runs them in eval mode with requires_grad off, so
neither the discriminator parameters nor its spectral-norm vectors change during the student's turn.
"""
from __future__ import annotations

import time

import torch
import torch.distributed as dist

from models import discriminator as VD
from utils.data import assemble_gan, diffaug_seed, gan_anchor, gan_uids
from utils.schedule import N_SEGMENTS, START_ANCHORS

GAN_BATCH = 1            # per rank, for both the discriminator update and the generator micro-batch

# fixed-length statistics vectors (fp64); summed over ranks by the logger
D_KEYS = ["L_D", "L_D_real", "L_D_fake", "D_real_mean", "D_fake_mean", "D_real_acc", "D_fake_acc",
          "d_grad_norm_preclip", "nonfinite"]
D_NV = len(D_KEYS) + 2 * N_SEGMENTS          # + per-anchor count, per-anchor D_fake sum
G_KEYS = ["L_adv", "L_adv_weighted", "D_fake_on_G", "nonfinite", "x0_rms", "active"]
G_NV = len(G_KEYS)


# ------------------------------------------------------------------ hinge terms
def d_hinge_real(lg):
    """Per-sample relu(1 - D_real), averaged over the logits."""
    return torch.relu(1.0 - lg).mean(dim=1)


def d_hinge_fake(lg):
    return torch.relu(1.0 + lg).mean(dim=1)


def g_score(lg):
    """Per-sample mean logit D_fake (the generator's hinge loss is its negative)."""
    return lg.mean(dim=1)


def discriminator_lr(k, d_cfg):
    """Learning rate of discriminator update k (0-based): linear warm-up, then constant."""
    if k < d_cfg.lr_warmup:
        return (d_cfg.lr_max - d_cfg.lr_start) / d_cfg.lr_warmup * k + d_cfg.lr_start
    return d_cfg.lr_max


# ------------------------------------------------------------------ the student's fake endpoint
@torch.no_grad()
def fake_nograd(student, integrator, x1_bf16, a, cond):
    """Roll the raw student out to anchor a, evaluate it there, read the endpoint out.  All no_grad."""
    t_a = START_ANCHORS[a]
    B = x1_bf16.shape[0]
    x_a = integrator.rollout(student, x1_bf16.float(), a, cond)
    xb = x_a.to(torch.bfloat16)
    q = student(xb, student.backbone.timestep(t_a, xb.device, B), *cond).float()
    return integrator.endpoint(xb, q, t_a), xb, q


# ------------------------------------------------------------------ one discriminator update
def discriminator_update(ctx, phase, step, sub, d_index):
    """-> (info dict, statistics [D_NV] fp64, bad: bool).

    Student, teacher image and VAE receive no gradient.  The non-finite decision is all-reduced before
    the optimizer step, so every rank takes or skips the step together."""
    cfg, dev, rank = ctx.cfg, ctx.dev, ctx.rank
    D, dopt, dec, student, integrator = ctx.D, ctx.dopt, ctx.dec, ctx.student, ctx.integrator
    B = GAN_BATCH
    t0 = time.time()
    a = gan_anchor(cfg.seeds.gan, ctx.schedule.nfe, phase, step, sub)
    uids = gan_uids(cfg.seeds.gan, ctx.train_uids, phase, step, sub, rank, B)
    bt = assemble_gan(ctx.index, ctx.reader, uids)
    cond = ctx.text.encode(bt["prompts"])
    c = ctx.clip.encode(bt["prompts"])
    x1 = bt["x1"].to(dev)
    xe = bt["x_end"].to(dev)
    with torch.no_grad():
        x0, _, _ = fake_nograd(student, integrator, x1, a, cond)
        fake = dec.decode_raw(x0)
        real = dec.decode_raw(xe)
    assert not fake.requires_grad and not real.requires_grad
    lr = discriminator_lr(d_index, cfg.discriminator)
    for g in dopt.param_groups:
        g["lr"] = lr
    D.heads.train(True)
    VD.broadcast_sn_buffers(D)
    dopt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rf = VD.ref_features(D, real)
        lg_r = VD.logits(D, real, c, rf, diffaug_seed(cfg.seeds.gan, phase, step, sub, rank, "d_real"), dev)
    l_real = d_hinge_real(lg_r.float()).mean()
    l_real.backward()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg_f = VD.logits(D, fake, c, rf, diffaug_seed(cfg.seeds.gan, phase, step, sub, rank, "d_fake"), dev)
    l_fake = d_hinge_fake(lg_f.float()).mean()
    l_fake.backward()
    VD.allreduce_head_grads(D)
    gn = torch.nn.utils.clip_grad_norm_(VD.head_params(D), float(cfg.discriminator.grad_clip))
    lsum = (l_real + l_fake).detach()
    nf = (~torch.isfinite(lg_r.detach())).sum() + (~torch.isfinite(lg_f.detach())).sum()
    bad = ((~torch.isfinite(lsum)) | (~torch.isfinite(gn)) | (nf > 0)).double().reshape(1)
    if dist.is_initialized():
        dist.all_reduce(bad, op=dist.ReduceOp.MAX)
    stepped = bool(bad.item() == 0.0)
    if stepped:
        dopt.step()
    dopt.zero_grad(set_to_none=True)
    with torch.no_grad():
        lr_m, lf_m = lg_r.float().mean(1), lg_f.float().mean(1)
        v = torch.zeros(D_NV, dtype=torch.float64, device=dev)
        v[0] = lsum.double()
        v[1] = l_real.detach().double()
        v[2] = l_fake.detach().double()
        v[3] = lr_m.mean().double()
        v[4] = lf_m.mean().double()
        v[5] = (lr_m > 0).double().mean()
        v[6] = (lf_m < 0).double().mean()
        v[7] = gn.detach().double()
        v[8] = nf.double()
        v[len(D_KEYS) + a] += 1.0
        v[len(D_KEYS) + N_SEGMENTS + a] += lf_m.mean().double()
    info = {"phase": phase, "step": step, "sub": sub, "d_index": d_index, "anchor": a, "uids": uids,
            "lr": lr, "stepped": stepped, "sec": time.time() - t0}
    return info, v, (not stepped)


# ------------------------------------------------------------------ the student's adversarial micro-batch
def generator_adversarial_backward(ctx, model, n, lam):
    """Backward of lam * L_adv; runs as the LAST micro-batch of student update n, inside the DDP sync.

    Called only when lam * omega(t_j) > 0 (decided from n alone, so all ranks agree).  The discriminator
    is frozen — heads in eval mode, requires_grad off — but its forward is not under no_grad: the
    gradient flows through the heads, the frozen DINO and the frozen VAE decoder into the student.  The
    fake is not detached; the roll-out prefix is (no back-propagation through earlier segments)."""
    cfg, dev, rank = ctx.cfg, ctx.dev, ctx.rank
    D, dec, student, integrator = ctx.D, ctx.dec, ctx.student, ctx.integrator
    B = GAN_BATCH
    t0 = time.time()
    sub = ctx.schedule.d_per_g
    a = gan_anchor(cfg.seeds.gan, ctx.schedule.nfe, "joint", n, sub)
    t_a = START_ANCHORS[a]
    w = ctx.schedule.omega(t_a)
    assert lam * w > 0.0, (lam, w)
    uids = gan_uids(cfg.seeds.gan, ctx.train_uids, "joint", n, sub, rank, B)
    bt = assemble_gan(ctx.index, ctx.reader, uids)
    cond = ctx.text.encode(bt["prompts"])
    c = ctx.clip.encode(bt["prompts"])
    x1 = bt["x1"].to(dev)
    xe = bt["x_end"].to(dev)
    with torch.no_grad():
        x_a = integrator.rollout(student, x1.float(), a, cond)
        xb = x_a.to(torch.bfloat16).detach()
        real = dec.decode_raw(xe)
    q = model(xb, ctx.backbone.timestep(t_a, dev, B), *cond)
    x0 = integrator.endpoint(xb, q.float(), t_a)
    D.heads.train(False)
    D.heads.requires_grad_(False)
    try:
        fake = dec.decode_raw(x0)
        assert fake.requires_grad and not real.requires_grad
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rf = VD.ref_features(D, real)
            lg = VD.logits(D, fake, c, rf, diffaug_seed(cfg.seeds.gan, "joint", n, sub, rank, "g_fake"), dev)
        score = g_score(lg.float())                          # per-sample mean logit
        L_adv = -(w * score).mean()
        (lam * L_adv).backward()
        assert all(p.grad is None for p in VD.head_params(D)), "D heads received a gradient in the G step"
    finally:
        D.heads.requires_grad_(True)
        D.heads.train(True)
    with torch.no_grad():
        v = torch.zeros(G_NV, dtype=torch.float64, device=dev)
        v[0] = L_adv.detach().double()
        v[1] = (lam * L_adv).detach().double()
        v[2] = score.mean().double()
        v[3] = ((~torch.isfinite(lg.detach())).sum() + (~torch.isfinite(q.detach())).sum()).double()
        v[4] = x0.detach().pow(2).mean().sqrt().double()
        v[5] = 1.0
    info = {"anchor": a, "t": t_a, "omega": w, "lambda_adv": lam, "uids": uids, "sec": time.time() - t0}
    return info, v
