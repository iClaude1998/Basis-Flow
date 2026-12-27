"""The training schedule, counted in updates of the student:

    [0, gan_start)                supervision only
    at restart_at                 4 NFE only: new optimizer, EMA and learning-rate warm-up; the weights go on
    at gan_start                  d_warmup updates of the discriminator alone
    [gan_start, total_updates)    the same supervision plus the adversarial loss, with d_per_g discriminator updates
                                  before every student update
"""
import math
from dataclasses import asdict, dataclass, fields

# The times at which a student is evaluated, and 0: t = 1 is noise, t = 0 is data.  All are exact in bfloat16.
TIMES = {4: (1.0, 0.75, 0.5, 0.25, 0.0), 1: (1.0, 0.0)}
# Until the restart, a 4-NFE update moves the training stream on by 32 samples, 16 per rank, and trains on the first 12
# of each rank's 16.  This decides which samples a run sees, so it is part of the recipe.
DRAWN_BEFORE_RESTART = 32


@dataclass(frozen=True)
class Schedule:
    nfe: int
    global_batch: int                   # samples a student update trains on, over all ranks
    total_updates: int
    restart_at: int | None
    gan_start: int
    gan_ramp: int
    d_warmup: int
    d_per_g: int
    gan_weight: float
    head_lr: float                      # head: linear warm-up, then cosine down to head_lr_final
    head_lr_final: float
    head_warmup: int
    head_cosine_horizon: int
    head_cosine_horizon_before_restart: int | None
    lora_lr: float                      # LoRA: linear warm-up, then constant
    lora_warmup: int

    @classmethod
    def from_config(cls, cfg):
        settings = {**cfg.batch, **cfg.schedule, **cfg.optimizer}
        return cls(**{f.name: settings[f.name] for f in fields(cls)})

    def __post_init__(self):
        if self.nfe not in TIMES or not 0 < self.gan_start < self.total_updates:
            raise ValueError("schedule: nfe must be 1 or 4, and gan_start lie between 0 and total_updates")
        if self.restart_at is not None and not (self.nfe == 4 and 0 < self.restart_at <= self.gan_start):
            raise ValueError("schedule.restart_at is for the 4-NFE student and must not exceed gan_start")
        if (self.head_cosine_horizon_before_restart is None) != (self.restart_at is None):
            raise ValueError("optimizer.head_cosine_horizon_before_restart is set together with schedule.restart_at")
        if min(self.head_cosine_horizon, self.head_cosine_horizon_before_restart or math.inf) <= self.head_warmup:
            raise ValueError("optimizer.head_cosine_horizon must exceed head_warmup")

    def before_restart(self, n):
        return self.restart_at is not None and n < self.restart_at

    def samples(self, n, rank, world):
        """Where a rank reads the training stream at update n: (position, number of samples)."""
        early = min(n, self.restart_at or 0)
        position = DRAWN_BEFORE_RESTART * early + self.global_batch * (n - early)
        drawn = DRAWN_BEFORE_RESTART if self.before_restart(n) else self.global_batch
        return position + rank * (drawn // world), self.global_batch // world

    def learning_rates(self, n):
        """(head, LoRA) at update n; the adversarial stage changes neither."""
        k, horizon = n - (self.restart_at or 0), self.head_cosine_horizon
        if self.before_restart(n):
            k, horizon = n, self.head_cosine_horizon_before_restart
        if k < self.head_warmup:
            head = self.head_lr * (k + 1) / self.head_warmup
        else:
            progress = min(1.0, (k - self.head_warmup) / (horizon - self.head_warmup))
            head = self.head_lr_final + .5 * (self.head_lr - self.head_lr_final) * (1 + math.cos(math.pi * progress))
        return head, self.lora_lr * min(1.0, (k + 1) / self.lora_warmup)

    def lambda_adv(self, n):
        return self.gan_weight * min(1.0, max(0.0, (n - self.gan_start) / self.gan_ramp))

    def alpha(self, t):
        """Weight of the adversarial loss at sampling time t: 0, 1/16, 1/4, 9/16 from the noise on.

        The 1-NFE student has the noise as its only anchor, with weight 1."""
        return 1.0 if self.nfe == 1 else (1.0 - t) ** 2

    def discriminator_updates(self, n):
        """How many discriminator updates precede student update n: the warm-up, and d_per_g for every joint update."""
        return self.d_warmup + self.d_per_g * (n - self.gan_start + 1) if n >= self.gan_start else 0

    def preview(self):
        times = TIMES[self.nfe]
        return {**asdict(self), "total_d_updates": self.discriminator_updates(self.total_updates - 1),
                "sampling_times": times, "gan_anchor_weights": [self.alpha(t) for t in times[:-1]]}
