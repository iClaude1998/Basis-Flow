"""The backbone interface: everything BasisFlow needs to know about one text-to-image flow model.

The method — temporal basis, trajectory head, losses, schedule, adversarial term — is model independent
and never names a concrete network.  What does depend on the model sits behind :class:`Backbone`:

    geometry             shape of the ODE state, where the trajectory head reads its features
    frozen components    velocity network, text encoder, latent decoder
    calling convention   how a time becomes the network's timestep input, how the network is called
    reference sampler    the teacher's own Euler loop (time grid, guidance, update arithmetic); the
                         temporal basis is extracted from it and the teacher targets were collected with it

To apply BasisFlow to another model, subclass :class:`Backbone` in ``models/backbones/<name>.py``,
decorate it with ``@register("<name>")`` and add ``configs/backbone/<name>.yaml``.  ``sana.py`` is the
reference implementation.

Time runs from t = 1 (noise) to t = 0 (data); a velocity v satisfies x_r = x_t - (t - r) v.
"""
from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch


class Cond:
    """Text conditioning of a batch of prompts: a few tensors, each with the batch on dim 0.

    The trainer only slices, concatenates and forwards it, so a backbone is free to choose what it
    holds — (embeddings, attention mask) for SANA, (embeddings, pooled embedding) for an SD3-type model."""

    __slots__ = ("tensors",)

    def __init__(self, *tensors):
        self.tensors = tuple(tensors)

    def __len__(self):
        return int(self.tensors[0].shape[0])

    def __iter__(self):
        return iter(self.tensors)

    def __getitem__(self, rows):
        """Select samples (slice, list of positions or index tensor) in every tensor."""
        return Cond(*(t[rows] for t in self.tensors))

    def to(self, device):
        return Cond(*(t.to(device) for t in self.tensors))

    def expand(self, n):
        """Repeat a single-prompt conditioning (the unconditional branch) for n samples."""
        return Cond(*(t.expand(n, *t.shape[1:]) for t in self.tensors))

    @staticmethod
    def cat(parts):
        return Cond(*(torch.cat(group, 0) for group in zip(*(p.tensors for p in parts))))


@dataclass(frozen=True)
class TimeGrid:
    """The teacher's reference sampler: T Euler steps from noise to data.

    ``t_states``, ``t_vel`` and ``dt_actual`` are written into the basis file and read back by the
    trainer; ``t_start`` / ``t_end`` are the step boundaries as the sampler really evaluates them (they
    differ from the nominal times when the sampler works in reduced precision)."""

    t_states: np.ndarray                 # [T+1] nominal state times, t_states[0] = noise, t_states[T] = data
    t_vel: np.ndarray                    # [T]   nominal times the teacher is queried at (step starts)
    t_start: np.ndarray                  # [T]   realised start time of every step
    t_end: np.ndarray                    # [T]   realised end time of every step
    dt_actual: np.ndarray                # [T]   step length the update really applied (> 0)
    extras: dict = field(default_factory=dict)   # further arrays a backbone wants stored with the basis

    def __post_init__(self):
        steps = len(self.dt_actual)
        if not (len(self.t_states) == steps + 1 and len(self.t_vel) == len(self.t_start) == len(self.t_end) == steps):
            raise ValueError("inconsistent time grid lengths")
        if not np.all(np.asarray(self.dt_actual) > 0):
            raise ValueError("the reference sampler must move from noise to data in every step")

    @property
    def steps(self) -> int:
        return len(self.dt_actual)

    @property
    def tau(self) -> np.ndarray:
        """[T+1] realised state times: tau[j] is the time of the state the sampler holds before step j."""
        return np.concatenate([self.t_start, self.t_end[-1:]])

    def weights(self) -> np.ndarray:
        """Time weights w_j = dt_j / sum(dt): each velocity node weighted by the time it is held for."""
        w = np.abs(np.asarray(self.dt_actual, dtype=np.float64))
        return w / w.sum()

    def arrays(self) -> dict:
        return {"t_vel": self.t_vel, "t_states": self.t_states, "dt_actual": self.dt_actual, **self.extras}


class Backbone(abc.ABC):
    """One pretrained flow-matching text-to-image model, as teacher and as the student's frozen trunk.

    Constructing a backbone reads configuration files only; weights are loaded by the ``load_*`` methods.
    """

    name = "abstract"
    dtype = torch.bfloat16               # working precision of the frozen network

    def __init__(self, cfg, model_dir):
        self.cfg = cfg                    # the ``backbone`` configuration node
        self.model_dir = Path(model_dir)
        self.guidance_scale = float(cfg.teacher.guidance_scale)
        self.lora_targets = list(cfg.lora_targets)

    # ------------------------------------------------------------------ geometry
    @property
    @abc.abstractmethod
    def latent_shape(self) -> tuple:
        """Per-sample shape of the ODE state, e.g. (C, H, W)."""

    @property
    @abc.abstractmethod
    def feature_dim(self) -> int:
        """Width of the token features the trajectory head reads."""

    @property
    def feature_grid(self) -> tuple:
        """(h, w) layout of those tokens.  Default: the latent grid (a patch size of 1)."""
        return tuple(self.latent_shape[-2:])

    @property
    def field_channels(self) -> int:
        """Channels the head emits per field on the token grid.  Default: the latent channels."""
        return int(self.latent_shape[0])

    def fields_to_latent(self, fields):
        """Head output [B, 5, field_channels, h, w] -> [B, 5, *latent_shape].

        The identity when tokens and latent share a grid.  A patchified backbone emits
        ``patch * patch * C`` channels per token and folds them back into the latent grid here."""
        return fields

    # ------------------------------------------------------------------ frozen components
    @abc.abstractmethod
    def load_transformer(self, device):
        """The pretrained velocity network: frozen, eval mode, in ``self.dtype`` on ``device``."""

    @abc.abstractmethod
    def load_text_encoder(self, device, per_sample=False):
        """An object with ``encode(prompts) -> Cond`` and ``uncond`` (the Cond of the unconditional
        branch, one row).  ``per_sample=True`` encodes every prompt alone — the collection recipe."""

    @abc.abstractmethod
    def load_decoder(self, device):
        """An object with ``decode_raw(z) -> images in about [-1, 1]`` (differentiable in z),
        ``decode01_cpu(z) -> images in [0, 1] on CPU`` and ``parameters()``."""

    # ------------------------------------------------------------------ calling convention
    @abc.abstractmethod
    def timestep(self, t, device, n=None):
        """The network's timestep input for time(s) t: a scalar repeated n times, or a 1-D array."""

    @abc.abstractmethod
    def predict(self, transformer, x, timestep, cond):
        """One forward of the velocity network.  x [n, *latent_shape] in ``self.dtype``,
        ``cond`` the conditioning tensors in the order the text encoder returns them."""

    @abc.abstractmethod
    def feature_module(self, transformer):
        """The sub-module whose input is the token feature map the head reads (its output layer)."""

    # ------------------------------------------------------------------ teacher
    @abc.abstractmethod
    def noise(self, seed):
        """Start noise of one sample [*latent_shape], a pure function of the seed."""

    @abc.abstractmethod
    def guided_velocity(self, transformer, x, t, cond, uncond):
        """Classifier-free-guided velocity at time t for x [n, *latent_shape], in ``self.dtype``."""

    @abc.abstractmethod
    def time_grid(self) -> TimeGrid:
        """The grid of the reference sampler."""

    def sampler_velocity(self, transformer, x, j, cond, uncond):
        """Velocity the reference sampler uses in step j."""
        return self.guided_velocity(transformer, x, float(self.time_grid().t_start[j]), cond, uncond)

    @abc.abstractmethod
    def sampler_step(self, x, v, j):
        """State after step j of the reference sampler, with exactly its arithmetic."""
