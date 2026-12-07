"""Seeding, precision flags and RNG snapshots.

Training randomness comes from two places:

* the global Python / NumPy / torch streams, seeded once per rank and saved in every checkpoint;
* counter-based generators keyed by (seed, stream, rank, step, ...), which make data assignment a pure
  function of the update index, so a resumed run reproduces it without storing generator state.
"""
from __future__ import annotations

import contextlib
import random

import numpy as np
import torch


def configure_precision():
    """TF32 stays off: the frozen backbone runs in bf16, trainable parameters and losses in fp32."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch.backends.cuda.matmul.allow_tf32
    assert not torch.backends.cudnn.allow_tf32


def seed_everything(seed):
    configure_precision()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rng_state_bundle():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all(),
    }


def rng_state_restore(bundle):
    random.setstate(bundle["python"])
    np.random.set_state(bundle["numpy"])
    torch.set_rng_state(bundle["torch_cpu"])
    torch.cuda.set_rng_state_all(bundle["torch_cuda"])


@contextlib.contextmanager
def preserve_rng():
    """Run a block (model loading, logging, evaluation) without disturbing the training streams."""
    snapshot = rng_state_bundle()
    try:
        yield
    finally:
        rng_state_restore(snapshot)


def counter_rng(seed, stream, *keys):
    """NumPy generator addressed by integers only; identical on every machine and after every resume."""
    return np.random.default_rng([int(seed), int(stream), *[int(k) for k in keys]])


def counter_torch_generator(seed, stream, *keys):
    """torch.Generator whose seed is drawn from the matching counter stream."""
    value = int(counter_rng(seed, stream, *keys).integers(1, 2 ** 62))
    return torch.Generator().manual_seed(value)
