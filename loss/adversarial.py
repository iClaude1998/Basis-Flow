"""The adversarial loss, a hinge loss between images:

    real     the teacher's endpoint x_end of a training sample, decoded
    fake     the student's endpoint for the same prompt and noise, decoded.  It is read out at one sampling anchor t,
             drawn at random, of the student's own roll-out
    L_D    = relu(1 - D(real)) + relu(1 + D(fake))
    L_adv  = -alpha(t) * D(fake)                alpha(t) = (1 - t)^2; the 1-NFE student has alpha = 1

The discriminator also sees the CLIP embedding of the prompt and the DINO features of the real image.  An update draws
one sample per GPU, independently of the supervised batches (``utils/data.py``).  ``trainer`` is that of ``train.py``.
"""
import torch
import torch.distributed as dist

from utils.data import JOINT, augmentation_seed, gan_anchor, gan_uid
from utils.distributed import average_gradients
from utils.schedule import TIMES


def draw_images(trainer, draw, network):
    """The real and the fake image of a draw; ``network`` makes the student's prediction at the anchor.
    -> (real, fake, DINO features of the real image, CLIP embedding of the prompt)"""
    t, times = trainer, TIMES[trainer.plan.nfe]
    anchor = gan_anchor(t.cfg.seeds.gan, t.plan.nfe, draw)
    batch = t.data.batch([gan_uid(t.cfg.seeds.gan, t.corpus.train, draw, t.rank)])
    cond = t.text.encode(batch["prompts"])
    x = t.integrator.rollout(t.student, batch["x1"].to(t.device), cond, times[:anchor + 1]).to(torch.bfloat16)
    x_end = t.integrator.advance(x, network(x, times[anchor], cond), times[anchor], 0.0)
    with torch.no_grad():
        real = t.decoder(batch["x_end"].to(t.device))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            reference = t.D.features(real)
    return real, t.decoder(x_end), reference, t.clip.encode(batch["prompts"])


def judge(trainer, draw, name, image, reference, text):
    """The mean logit of an image is what the losses are made of.  -> logits"""
    seed = augmentation_seed(trainer.cfg.seeds.gan, draw, trainer.rank, name)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return trainer.D(image, text, reference, seed).float()


def learning_rate(cfg, k):
    """Of discriminator update k: linear warm-up, then constant."""
    if k < cfg.lr_warmup:
        return (cfg.lr_max - cfg.lr_start) / cfg.lr_warmup * k + cfg.lr_start
    return cfg.lr_max


def discriminator_update(trainer, draw, k):
    """Discriminator update k.  -> values for the log"""
    t, cfg = trainer, trainer.cfg.discriminator
    with torch.no_grad():
        real, fake, reference, text = draw_images(t, draw, t.student)
    t.D.heads.train()                                        # the spectral norms make their power iterations only here
    for vector in t.D.heads.buffers():                       # and start them from the same vectors on all GPUs
        dist.broadcast(vector, src=0)
    t.d_optimizer.zero_grad()
    values = {}
    for name, image, sign in (("real", real, 1), ("fake", fake, -1)):
        logits = judge(t, draw, name, image, reference, text)
        loss = torch.relu(1.0 - sign * logits).mean()
        loss.backward()
        values.update({f"L_D_{name}": loss.detach(), f"D_{name}": logits.detach().mean()})
    parameters = t.D.head_parameters()
    average_gradients(parameters)
    values["grad_norm"] = torch.nn.utils.clip_grad_norm_(parameters, cfg.grad_clip, error_if_nonfinite=True)
    values["lr"] = t.d_optimizer.param_groups[0]["lr"] = learning_rate(cfg, k)
    t.d_optimizer.step()
    return values


def anchor_weight(trainer, n):
    """alpha at the anchor that student update n draws, which is the same on all ranks."""
    plan = trainer.plan
    return plan.alpha(TIMES[plan.nfe][gan_anchor(trainer.cfg.seeds.gan, plan.nfe, (JOINT, n, plan.d_per_g))])


def generator_backward(trainer, n):
    """Backward pass of lambda_adv * L_adv, the last micro-batch of student update n.

    The gradient goes through the frozen discriminator and the decoder into the student's prediction at the anchor, but
    not into the roll-out before it."""
    t, draw = trainer, (JOINT, n, trainer.plan.d_per_g)
    t.D.heads.eval().requires_grad_(False)
    _, fake, reference, text = draw_images(t, draw, t.model)
    score = judge(t, draw, "generator", fake, reference, text).mean()
    loss = t.plan.lambda_adv(n) * -(anchor_weight(t, n) * score)
    loss.backward()
    t.D.heads.requires_grad_(True)
    return loss.detach()
