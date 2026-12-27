"""Training schedule, counted in completed student (generator) optimizer updates.

Both students train on one continuous student clock ``n``::

    n in [0, gan_start)              supervision only (4-NFE: multi-interval equation loss + endpoint loss
                                     at the four sampling anchors; 1-NFE: multi-interval equation loss)
    n == restart_at                  4-NFE only: the student's optimizer, EMA and learning rates start
                                     afresh; its weights, the clock n and the training stream go on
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

# paired teacher trajectories a student update trains on, over all ranks
PAIRED_PER_UPDATE = {4: 24, 1: 32}
# Until the restart a 4-NFE update moves the training stream on by 32 samples, 16 per rank, and trains on the
# first 12 of each rank's 16.  This decides which samples the run sees, so it is part of the recipe.
DRAWN_BEFORE_RESTART = 32


@dataclass(frozen=True)
class Schedule:
    nfe: int
    total_updates: int
    restart_at: int | None              # None: one optimizer and one EMA for the whole run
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
    head_cosine_horizon_before_restart: int | None
    lora_lr: float
    lora_warmup: int

    def __post_init__(self):
        if self.nfe not in PAIRED_PER_UPDATE:
            raise ValueError("only the 1-NFE and 4-NFE contracts are defined")
        if not 0 < self.gan_start < self.total_updates:
            raise ValueError("invalid schedule boundaries")
        if self.restart_at is not None and not (self.nfe == 4 and 0 < self.restart_at <= self.gan_start):
            raise ValueError("schedule.restart_at is for the 4-NFE student and must not exceed gan_start")
        if min(self.gan_ramp, self.d_warmup, self.d_per_g) <= 0:
            raise ValueError("warm-up, ramp and update ratio must be positive")
        if (self.head_cosine_horizon_before_restart is None) != (self.restart_at is None):
            raise ValueError("optimizer.head_cosine_horizon_before_restart is set together with schedule.restart_at")
        if min(self.head_cosine_horizon, self.head_cosine_horizon_before_restart or math.inf) <= self.head_warmup:
            raise ValueError("the head cosine horizon must exceed its warm-up")

    @classmethod
    def from_config(cls, cfg):
        s, o = cfg.schedule, cfg.optimizer

        def optional(value):
            return None if value is None else int(value)
        return cls(nfe=int(s.nfe), total_updates=int(s.total_updates), restart_at=optional(s.restart_at),
                   gan_start=int(s.gan_start), gan_ramp=int(s.gan_ramp), d_warmup=int(s.d_warmup),
                   d_per_g=int(s.d_per_g), gan_weight=float(s.gan_weight),
                   head_lr=float(o.head_lr), head_lr_final=float(o.head_lr_final),
                   head_warmup=int(o.head_warmup), head_cosine_horizon=int(o.head_cosine_horizon),
                   head_cosine_horizon_before_restart=optional(o.head_cosine_horizon_before_restart),
                   lora_lr=float(o.lora_lr), lora_warmup=int(o.lora_warmup))

    # ------------------------------------------------------------------ stages
    def multianchor(self):
        """The 4-NFE student trains at its four sampling anchors from the first update."""
        return self.nfe == 4

    def before_restart(self, n):
        return self.restart_at is not None and n < self.restart_at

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
    def paired_count(self):
        """Samples an update trains on, over all ranks."""
        return PAIRED_PER_UPDATE[self.nfe]

    def paired_drawn(self, n):
        """Samples by which update n moves the training stream on, over all ranks."""
        return DRAWN_BEFORE_RESTART if self.before_restart(n) else self.paired_count()

    def paired_before(self, n):
        """Position of the training stream before update n."""
        first = min(n, self.restart_at or 0)
        return DRAWN_BEFORE_RESTART * first + self.paired_count() * (n - first)

    def paired_slice(self, n, rank, world):
        """(position in the training stream, count) of the samples a rank trains on at update n."""
        return self.paired_before(n) + rank * (self.paired_drawn(n) // world), self.paired_count() // world

    # ------------------------------------------------------------------ adversarial term
    def lambda_adv(self, n):
        return self.gan_weight * min(1.0, max(0.0, (n - self.gan_start) / self.gan_ramp))

    def omega(self, t):
        """Anchor weight of the generator's adversarial term: (1 - t)^2, i.e. 0, 1/16, 1/4 and 9/16 at the four
        anchors from the noise on.  An update that draws the noise anchor has no adversarial term.

        The noise is the only anchor of the one-step student, whose weight is therefore 1."""
        return 1.0 if self.nfe == 1 else (1.0 - float(t)) ** 2

    def expected_d(self, n):
        """Discriminator updates completed before student update n, once the warm-up at gan_start is done."""
        if n < self.gan_start:
            return 0
        return self.d_warmup + self.d_per_g * (n - self.gan_start)

    # ------------------------------------------------------------------ learning rates
    def learning_rates(self, n):
        """(head_lr, lora_lr) for student update n.  Both warm-ups run again after the restart; the adversarial
        stage changes neither rate."""
        k, horizon = n - (self.restart_at or 0), self.head_cosine_horizon
        if self.before_restart(n):
            k, horizon = n, self.head_cosine_horizon_before_restart
        if k < self.head_warmup:
            head = self.head_lr * (k + 1) / self.head_warmup
        else:
            head = self.head_lr_final + .5 * (self.head_lr - self.head_lr_final) * (
                1 + math.cos(math.pi * min(1.0, (k - self.head_warmup) / (horizon - self.head_warmup))))
        return head, self.lora_lr * min(1.0, (k + 1) / self.lora_warmup)

    def preview(self):
        anchors = ANCHORS if self.nfe == 4 else (1.0, 0.0)
        return {**asdict(self), "total_d_updates": self.expected_d(self.total_updates),
                "paired_per_update": self.paired_count(),
                "paired_drawn_before_restart": DRAWN_BEFORE_RESTART if self.restart_at else None,
                "anchors": list(anchors), "gan_anchor_weights": [self.omega(t) for t in anchors[:-1]]}
