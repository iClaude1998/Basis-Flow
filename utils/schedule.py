"""Training schedule, counted in completed student (generator) optimizer updates.

Both students train on one continuous student clock ``n`` with one optimizer and one EMA::

    n in [0, gan_start)              supervision only (4-NFE: multi-interval equation loss + endpoint loss
                                     at the four sampling anchors; 1-NFE: multi-interval equation loss)
    n == gan_start                   discriminator-only warm-up (the student clock does not advance)
    n in [gan_start, total_updates)  the same supervision + adversarial term, d_per_g D updates per G

Importing this module needs no ML dependency.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

ANCHORS = (1.0, 0.75, 0.5, 0.25, 0.0)       # t = 1 is pure noise, t = 0 is data; all exact in bfloat16
N_SEGMENTS = 4
SEGMENTS = tuple((ANCHORS[i], ANCHORS[i + 1]) for i in range(N_SEGMENTS))
START_ANCHORS = tuple(ANCHORS[:N_SEGMENTS])  # the four anchors a student evaluation can start from

# paired teacher trajectories per student update, over all ranks
PAIRED_PER_UPDATE = {4: 24, 1: 32}


@dataclass(frozen=True)
class Schedule:
    nfe: int
    total_updates: int
    gan_start: int
    gan_ramp: int
    d_warmup: int
    d_per_g: int
    gan_weight: float
    # optimizer schedule (head: linear warm-up then cosine to the floor; LoRA: warm-up then constant)
    head_lr: float
    head_lr_final: float
    head_warmup: int
    head_cosine_horizon: int
    lora_lr: float
    lora_warmup: int

    def __post_init__(self):
        if self.nfe not in PAIRED_PER_UPDATE:
            raise ValueError("only the 1-NFE and 4-NFE contracts are defined")
        if not 0 < self.gan_start < self.total_updates:
            raise ValueError("invalid schedule boundaries")
        if min(self.gan_ramp, self.d_warmup, self.d_per_g) <= 0:
            raise ValueError("warm-up, ramp and update ratio must be positive")
        if self.head_cosine_horizon <= self.head_warmup:
            raise ValueError("the head cosine horizon must exceed its warm-up")

    @classmethod
    def from_config(cls, cfg):
        s, o = cfg.schedule, cfg.optimizer
        return cls(nfe=int(s.nfe), total_updates=int(s.total_updates), gan_start=int(s.gan_start),
                   gan_ramp=int(s.gan_ramp), d_warmup=int(s.d_warmup), d_per_g=int(s.d_per_g),
                   gan_weight=float(s.gan_weight),
                   head_lr=float(o.head_lr), head_lr_final=float(o.head_lr_final),
                   head_warmup=int(o.head_warmup), head_cosine_horizon=int(o.head_cosine_horizon),
                   lora_lr=float(o.lora_lr), lora_warmup=int(o.lora_warmup))

    # ------------------------------------------------------------------ stages
    def multianchor(self, n=None):
        """The 4-NFE student trains at its four sampling anchors from the first update."""
        return self.nfe == 4

    def phase(self, n, d_done=None):
        if not 0 <= n <= self.total_updates:
            raise ValueError("student-update clock outside run")
        if n == self.total_updates:
            return "complete"
        if n < self.gan_start:
            return "multianchor" if self.nfe == 4 else "one_step"
        if d_done is not None and d_done < self.d_warmup:
            return "discriminator_warmup"
        return "gan_ramp" if n < self.gan_start + self.gan_ramp else "gan_joint"

    # ------------------------------------------------------------------ batch composition
    def paired_count(self, n=None):
        return PAIRED_PER_UPDATE[self.nfe]

    def paired_before(self, n):
        """Position of the paired-data cursor before update n."""
        return self.paired_count() * n

    # ------------------------------------------------------------------ adversarial term
    def lambda_adv(self, n):
        return self.gan_weight * min(1.0, max(0.0, (n - self.gan_start) / self.gan_ramp))

    def omega(self, t):
        """Anchor weight alpha of the generator's adversarial term.

        The paper writes alpha = (t_m - 1)^2 with t = 0 at the noise; in this code's time coordinate
        (t = 1 at the noise) that is t^2: weight 1 at the noise anchor, decreasing towards the data, so the
        earlier anchors gain more from the adversarial loss.  The one-step student's only anchor is the
        noise, so its weight is 1 either way."""
        return float(t) ** 2

    def expected_d(self, n):
        """Discriminator updates completed before student update n, once the warm-up at gan_start is done."""
        if n < self.gan_start:
            return 0
        return self.d_warmup + self.d_per_g * (n - self.gan_start)

    # ------------------------------------------------------------------ learning rates
    def learning_rates(self, n):
        """(head_lr, lora_lr) for student update n; the adversarial stage changes neither."""
        if n < self.head_warmup:
            head = self.head_lr * (n + 1) / self.head_warmup
        else:
            head = self.head_lr_final + .5 * (self.head_lr - self.head_lr_final) * (
                1 + math.cos(math.pi * min(1.0, (n - self.head_warmup) /
                                           (self.head_cosine_horizon - self.head_warmup))))
        return head, self.lora_lr * min(1.0, (n + 1) / self.lora_warmup)

    def preview(self):
        return {**asdict(self), "total_d_updates": self.expected_d(self.total_updates),
                "paired_per_update": self.paired_count(),
                "anchors": list(ANCHORS) if self.nfe == 4 else [1.0, 0.0],
                "gan_anchor_weight": "t^2 (paper: (t_m - 1)^2, t = 0 at the noise)"}
