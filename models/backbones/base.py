"""The interface between BasisFlow and a text-to-image flow model.

The method itself, that is the temporal basis, the head, the losses and the schedule, never names a network.  Everything
that depends on the model is behind :class:`Backbone`.  To distil another model, write a subclass in
``models/backbones/<name>.py`` after the example of ``sana.py``, enter it in ``models/backbones/__init__.py``, and
describe it in ``configs/backbone/<name>.yaml``.

Time runs from t = 1 (noise) to t = 0 (data), and a velocity v satisfies x_r = x_t - (t - r) v.
"""
import abc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


class Cond:
    """The text condition of a batch: a few tensors with the batch on dim 0, such as (embeddings, attention mask).

    Only the backbone knows what they mean.  Everyone else selects rows, repeats and concatenates."""

    def __init__(self, *tensors):
        self.tensors = tensors

    def __iter__(self):
        return iter(self.tensors)

    def __getitem__(self, rows):
        return Cond(*(t[rows] for t in self.tensors))

    def expand(self, n):
        return Cond(*(t.expand(n, *t.shape[1:]) for t in self.tensors))

    @staticmethod
    def cat(parts):
        return Cond(*(torch.cat(tensors) for tensors in zip(*parts)))


@dataclass(frozen=True)
class TimeGrid:
    """The T Euler steps of the teacher's sampler, from noise to data."""

    t_states: np.ndarray             # [T + 1] times of the states as the sampler's definition gives them
    tau: np.ndarray                  # [T + 1] the same times as the sampler computes with them, e.g. rounded to bf16

    @property
    def dt(self):
        return self.tau[:-1] - self.tau[1:]

    def arrays(self):
        """What the basis file and the corpus record of the grid."""
        return {"t_vel": self.t_states[:-1], "t_states": self.t_states, "dt_actual": self.dt}


class Backbone(abc.ABC):
    """A pretrained model, as the teacher and as the frozen part of the student.

    Creating one reads configuration files only; the ``load_*`` methods load weights."""

    latent_shape: tuple              # of one sample, e.g. (channels, height, width)
    feature_dim: int                 # width of the token features that the head reads

    def __init__(self, cfg, model_dir):
        self.cfg, self.model_dir = cfg, Path(model_dir)
        self.guidance_scale = cfg.teacher.guidance_scale
        self.lora_targets = list(cfg.lora_targets)

    # ------------------------------------------------------------------ where the head sits
    @property
    def feature_grid(self):
        """(h, w) of the tokens; by default there is one token per latent position."""
        return self.latent_shape[-2:]

    @property
    def field_channels(self):
        """Channels the head predicts per token and field."""
        return self.latent_shape[0]

    def fields_to_latent(self, fields):
        """[n, 5, field_channels, h, w] -> [n, 5, *latent_shape].  A model with patches unfolds them here."""
        return fields

    @abc.abstractmethod
    def feature_module(self, transformer):
        """The submodule whose input the head reads: the network's output layer."""

    # ------------------------------------------------------------------ frozen networks
    @abc.abstractmethod
    def load_transformer(self, device):
        """The velocity network, frozen, in eval mode and bf16."""

    @abc.abstractmethod
    def load_text_encoder(self, device):
        """An object with ``encode(prompts) -> Cond`` and ``uncond``, the Cond of the unconditional branch (one row)."""

    @abc.abstractmethod
    def load_decoder(self, device):
        """A function latents -> images in about [-1, 1], through which gradients can flow."""

    # ------------------------------------------------------------------ how the network is called
    @abc.abstractmethod
    def timestep(self, t, device, n):
        """The network's time input for n samples; t is one time or a list of n."""

    @abc.abstractmethod
    def predict(self, transformer, x, timestep, cond):
        """One forward of the velocity network."""

    # ------------------------------------------------------------------ the teacher's sampler
    @abc.abstractmethod
    def noise(self, seed):
        """Start noise [*latent_shape] of a sample, in the precision the sampler starts from."""

    @abc.abstractmethod
    def time_grid(self) -> TimeGrid:
        """The steps of the sampler."""

    @abc.abstractmethod
    def guided_velocity(self, transformer, x, t, cond, uncond):
        """Velocity with classifier-free guidance at time t."""

    @abc.abstractmethod
    def euler_step(self, x, v, t, r):
        """The state at time r, with exactly the sampler's arithmetic."""
