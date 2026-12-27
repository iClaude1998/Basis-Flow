"""Random streams and the numerical settings all results were obtained with."""
import numpy as np
import torch


def configure_precision():
    """No TF32: the frozen networks run in bf16, everything that is trained and the losses in fp32."""
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def counter_rng(seed, stream, *keys):
    """A NumPy generator addressed by integers.

    What an update draws from it is a function of the update's index, so a resumed run draws the same."""
    return np.random.default_rng([int(k) for k in (seed, stream, *keys)])
