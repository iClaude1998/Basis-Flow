"""Training schedule, counted in completed student (generator) optimizer updates.

A 4-NFE run has three stages on one continuous student clock ``n``::

    n in [0, pretrain_updates)          one-step five-equation supervision at the noise anchor
    n in [pretrain_updates, gan_start)  four-anchor supervision: five-equation + endpoint + guidance
    n == gan_start                      discriminator-only warm-up (the student clock does not advance)
    n in [gan_start, total_updates)     the same supervision + adversarial term, d_per_g D updates per G

A 1-NFE run has no multi-anchor stage (``pretrain_updates == gan_start``).  Importing this module needs
no ML dependency.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

ANCHORS = (1.0, 0.75, 0.5, 0.25, 0.0)       # t = 1 is pure noise, t = 0 is data; all exact in bfloat16
N_SEGMENTS = 4
SEGMENTS = tuple((ANCHORS[i], ANCHORS[i + 1]) for i in range(N_SEGMENTS))
START_ANCHORS = tuple(ANCHORS[:N_SEGMENTS])  # the four anchors a student evaluation can start from


@dataclass(frozen=True)
class Schedule:
    nfe: int
    total_updates: int
    pretrain_updates: int
    gan_start: int
    gan_ramp: int
    d_warmup: int
    d_per_g: int
    gan_weight: float
    # optimizer schedule (head: linear warm-up then cosine to the floor; LoRA: warm-up then constant)
    head_lr: float
    head_lr_final: float
    head_warmup: int
    head_cosine_horizon_pretrain: int
    head_cosine_horizon_multianchor: int
    lora_lr: float
    lora_warmup: int

    def __post_init__(self):
        if self.nfe not in (1, 4):
            raise ValueError("only the 1-NFE and 4-NFE contracts are defined")
        if not 0 < self.pretrain_updates <= self.gan_start < self.total_updates:
            raise ValueError("invalid schedule boundaries")
        if min(self.gan_ramp, self.d_warmup, self.d_per_g) <= 0:
            raise ValueError("warm-up, ramp and update ratio must be positive")
        if self.nfe == 1 and self.pretrain_updates != self.gan_start:
            raise ValueError("the one-step student has no multi-anchor stage")
        if min(self.head_cosine_horizon_pretrain, self.head_cosine_horizon_multianchor) <= self.head_warmup:
            raise ValueError("the head cosine horizon must exceed its warm-up")

    @classmethod
    def from_config(cls, cfg):
        s, o = cfg.schedule, cfg.optimizer
        return cls(nfe=int(s.nfe), total_updates=int(s.total_updates),
                   pretrain_updates=int(s.pretrain_updates), gan_start=int(s.gan_start),
                   gan_ramp=int(s.gan_ramp), d_warmup=int(s.d_warmup), d_per_g=int(s.d_per_g),
                   gan_weight=float(s.gan_weight),
                   head_lr=float(o.head_lr), head_lr_final=float(o.head_lr_final),
                   head_warmup=int(o.head_warmup),
                   head_cosine_horizon_pretrain=int(o.head_cosine_horizon_pretrain),
                   head_cosine_horizon_multianchor=int(o.head_cosine_horizon_multianchor),
                   lora_lr=float(o.lora_lr), lora_warmup=int(o.lora_warmup))

    # ------------------------------------------------------------------ stages
    def multianchor(self, n):
        return self.nfe == 4 and n >= self.pretrain_updates

    def phase(self, n, d_done=None):
        if not 0 <= n <= self.total_updates:
            raise ValueError("student-update clock outside run")
        if n == self.total_updates:
            return "complete"
        if n < self.gan_start:
            return "multianchor_isg" if self.multianchor(n) else "one_step_fiveeq"
        if d_done is not None and d_done < self.d_warmup:
            return "discriminator_warmup"
        return "gan_ramp" if n < self.gan_start + self.gan_ramp else "gan_joint"

    def optimizer_phase(self, n):
        return "multianchor" if self.multianchor(n) else "pretrain"

    # ------------------------------------------------------------------ batch composition
    def paired_count(self, n):
        return 24 if self.multianchor(n) else 32

    def isg_count(self, n):
        return 8 if self.multianchor(n) else 0

    def paired_before(self, n):
        """Position of the paired-data cursor before update n (continuous across the 32 -> 24 change)."""
        if self.nfe == 1:
            return 32 * n
        a = min(n, self.pretrain_updates)
        return 32 * a + 24 * (n - a)

    # ------------------------------------------------------------------ adversarial term
    def lambda_adv(self, n):
        return self.gan_weight * min(1.0, max(0.0, (n - self.gan_start) / self.gan_ramp))

    def omega(self, t):
        """Anchor weight of the generator's adversarial term.

        (1 - t)^2 is zero at the noise anchor t = 1, which is the only anchor of the one-step student,
        so that student uses weight 1."""
        return 1.0 if self.nfe == 1 else (1.0 - float(t)) ** 2

    def expected_d(self, n):
        """Discriminator updates completed before student update n, once the warm-up at gan_start is done."""
        if n < self.gan_start:
            return 0
        return self.d_warmup + self.d_per_g * (n - self.gan_start)

    # ------------------------------------------------------------------ learning rates
    def learning_rates(self, n):
        """(head_lr, lora_lr) for student update n.

        The 4-NFE student restarts both warm-ups when it enters the multi-anchor stage (its optimizer and
        EMA are rebuilt there); the adversarial stage never resets anything."""
        multi = self.multianchor(n)
        k = n - self.pretrain_updates if multi else n
        horizon = self.head_cosine_horizon_multianchor if multi else self.head_cosine_horizon_pretrain
        if k < self.head_warmup:
            head = self.head_lr * (k + 1) / self.head_warmup
        else:
            head = self.head_lr_final + .5 * (self.head_lr - self.head_lr_final) * (
                1 + math.cos(math.pi * min(1.0, (k - self.head_warmup) / (horizon - self.head_warmup))))
        return head, self.lora_lr * min(1.0, (k + 1) / self.lora_warmup)

    def preview(self):
        return {**asdict(self), "total_d_updates": self.expected_d(self.total_updates),
                "anchors": list(ANCHORS) if self.nfe == 4 else [1.0, 0.0],
                "isg": self.nfe == 4,
                "gan_anchor_weight": "(1-t)^2" if self.nfe == 4 else "1",
                "optimizer_reset_at": [self.pretrain_updates] if self.nfe == 4 else []}
