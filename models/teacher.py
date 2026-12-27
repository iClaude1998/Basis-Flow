"""The teacher: the pretrained model with classifier-free guidance, sampled by its own Euler sampler.

Everything the student learns from comes from its trajectories: the temporal basis (``basis_extraction.py``), the
interval design (``interval_design.py``) and the targets of the training samples (``teacher_corpus.py``, or computed
during training).

``compile_mode`` runs the network through ``torch.compile``.  With ``max-autotune-no-cudagraphs`` the sampler is about
1.5 times faster on an RTX PRO 6000, after some minutes of compilation in the first trajectory.  A compiled network
rounds differently in bf16, and 50 steps amplify that: targets move by about 10 %, as much as on another GPU model.
"""
import os
import time

import torch

from utils.io import atomic


class Teacher:
    def __init__(self, backbone, device, compile_mode=None):
        self.backbone, self.device = backbone, device
        self.network = backbone.load_transformer(device)
        if compile_mode:
            self.network = torch.compile(self.network, mode=compile_mode)

    @torch.no_grad()
    def trajectory(self, x, cond, uncond):
        """The sampler from the noise x [n, *latent] in bf16.  -> (velocities [T, n, ...], states [T + 1, n, ...]):
        velocities[j] is the guided velocity at states[j]; states[0] is the noise and states[T] the endpoint."""
        velocities, states, tau = [], [x], self.backbone.time_grid().tau
        for t, r in zip(tau[:-1], tau[1:]):
            velocities.append(self.backbone.guided_velocity(self.network, states[-1], t, cond, uncond))
            states.append(self.backbone.euler_step(states[-1], velocities[-1], t, r))
        return torch.stack(velocities), torch.stack(states)

    def rollout(self, text, prompt, seed):
        """The trajectory of one sample: velocities [T, *latent], states [T + 1, *latent]."""
        noise = self.backbone.noise(seed)[None].to(self.device)
        velocities, states = self.trajectory(noise, text.encode([prompt]), text.uncond)
        return velocities[:, 0], states[:, 0]


def collect(cfg, backbone, shards, save):
    """Trajectories of many samples, summarised in files.

    ``shards``: [(path, records with prompt and latent_seed)].  ``save(tmp, records, trajectories)`` writes a file from
    the pairs (velocities, states) of its records.  A finished file is never computed again, and
    ``collect.num_workers`` processes, each with its own ``collect.worker``, share the work.
    -> True if every file is finished"""
    options = cfg.collect
    if not 0 <= options.worker < options.num_workers:
        raise SystemExit("collect.worker must be one of 0 ... collect.num_workers - 1")
    todo = [shard for shard in shards[options.worker::options.num_workers] if not shard[0].is_file()]
    print(f"[collect] {len(todo)} files to write, of {len(shards)} in all", flush=True)
    if todo:
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{cfg.paths.run_root}/inductor_cache")
        device, start = torch.device(options.device), time.monotonic()
        teacher, text = Teacher(backbone, device, options.compile), backbone.load_text_encoder(device)
        for done, (path, records) in enumerate(todo, 1):
            with atomic(path) as tmp:
                save(tmp, records, (teacher.rollout(text, r["prompt"], r["latent_seed"]) for r in records))
            hours = (time.monotonic() - start) / 3600
            print(f"[collect] {path.name}: {done} of {len(todo)}, {hours / done * (len(todo) - done):.1f} h left",
                  flush=True)
    return all(path.is_file() for path, _ in shards)
