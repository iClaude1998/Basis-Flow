"""The frozen teacher: a pretrained backbone with classifier-free guidance.

* ``trajectory``  the teacher's reference Euler sampler from noise to data.  Everything the student is
                  supervised with comes from it: the global temporal basis (``basis_extraction.py``), the
                  interval design (``interval_design.py``) and the per-sample teacher targets, whether
                  they are precomputed (``teacher_corpus.py``) or computed during training.
* ``velocity``    one guided velocity at an arbitrary state and time.

How the network is called, how guidance is combined and how a step is taken belong to the backbone.

Speed.  A trajectory is ``steps`` sequential guided forwards, and for SANA those are compute bound: time
per sample does not improve with batching, and cuDNN autotuning changes nothing.  What does help is
``torch.compile`` of the network (``compile_mode``): measured on an RTX PRO 6000 with
``max-autotune-no-cudagraphs``, a trajectory takes about 1.5x less time, for a few minutes of compilation
on first use (cached in ``TORCHINDUCTOR_CACHE_DIR``).  A compiled network evaluates the same function
with different bf16 rounding, which the 50 steps amplify: per-sample targets move by about 10 %, the same
order as running the plain teacher on another GPU model.  Only ``trajectory`` uses the compiled network;
``velocity`` always runs the plain one.
"""
from __future__ import annotations

import time

import torch

COMPILE_MODES = ("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")


class Teacher:
    def __init__(self, backbone, device, compile_mode=None):
        self.backbone = backbone
        self.dev = device
        self.tr = backbone.load_transformer(device)
        assert not any("lora" in n for n, _ in self.tr.named_parameters())
        assert not any(p.requires_grad for p in self.tr.parameters())
        self.compile_mode = None if compile_mode in (None, False, "", "none", "None") else str(compile_mode)
        self.sampler_tr = self.tr                      # the network the reference sampler calls
        if self.compile_mode is not None:
            if self.compile_mode not in COMPILE_MODES:
                raise ValueError(f"teacher compile mode must be one of {COMPILE_MODES} or null, not {compile_mode!r}")
            options = {} if self.compile_mode == "default" else {"mode": self.compile_mode}
            self.sampler_tr = torch.compile(self.tr, **options)     # same weights; compiled on first call

    @torch.no_grad()
    def warm_up(self, text):
        """Trigger compilation now (one sampler forward on dummy noise) instead of inside the first
        trajectory.  -> seconds spent; 0.0 for an uncompiled teacher."""
        if self.compile_mode is None:
            return 0.0
        t0 = time.time()
        x0 = self.backbone.noise(0).unsqueeze(0).to(self.dev)
        self.backbone.sampler_velocity(self.sampler_tr, x0, 0, text.uncond, text.uncond)
        return time.time() - t0

    @torch.no_grad()
    def velocity(self, x, t: float, cond, uncond):
        """Guided velocity at time t for x [n, *latent], fp32.  Samples are evaluated one at a time, the
        way the teacher trajectories were collected."""
        return torch.cat([self.backbone.guided_velocity(self.tr, x[i:i + 1], t, cond[i:i + 1], uncond).float()
                          for i in range(x.shape[0])], 0)

    @torch.no_grad()
    def trajectory(self, x0, cond, uncond):
        """Run the reference sampler for one sample.  x0 [1, *latent] in the backbone's dtype.

        -> (velocities [T, *latent], states [T+1, *latent]).  velocities[j] is the guided velocity at the
        start of step j, evaluated at the state the sampler itself reached; states[0] is x0 and
        states[T] the teacher's endpoint."""
        backbone, x, velocities, states = self.backbone, x0, [], [x0[0]]
        for j in range(backbone.time_grid().steps):
            v = backbone.sampler_velocity(self.sampler_tr, x, j, cond, uncond)
            x = backbone.sampler_step(x, v, j)
            velocities.append(v[0])
            states.append(x[0])
        return torch.stack(velocities).contiguous(), torch.stack(states).contiguous()

    @torch.no_grad()
    def sample(self, x0, cond, uncond):
        """Endpoints of a batch, x0 [n, *latent] -> [n, *latent], for the reference images of the benchmark.

        The samples share their forwards, so an endpoint is not bitwise the one ``trajectory`` reaches."""
        x = x0
        for j in range(self.backbone.time_grid().steps):
            x = self.backbone.sampler_step(x, self.backbone.sampler_velocity(self.sampler_tr, x, j, cond, uncond), j)
        return x

    @torch.no_grad()
    def rollout(self, text, prompt, seed):
        """The teacher trajectory of one sample (prompt, noise seed), with the collection recipe: the
        prompt is encoded alone and the sampler runs one sample per forward.  ``text`` is the backbone's
        text encoder on this device."""
        x0 = self.backbone.noise(seed).unsqueeze(0).to(self.dev)
        return self.trajectory(x0, text.encode([prompt]), text.uncond)
