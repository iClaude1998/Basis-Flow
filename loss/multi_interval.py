"""The multi-interval equation loss.

One prediction q = (v0, a1..a4) at the noise x_1 is read out by five fixed linear equations M q = y and compared with
the teacher's trajectory:

    y_0 = v0                               its velocity at the noise                            E1 of the paper
    y_j = (x_1 - x_{r_j}) / (1 - r_j)      its mean velocity over (r_j, 1), j = 1..3            E2, E3, E4
    y_4 = x_1 - x_0                        its mean velocity over the whole time                E5

``interval_design.py`` chose the interval ends r_1 > r_2 > r_3.  With E_j the mean energy of y_j over the teacher's
trajectories, the loss of a sample is the mean over the supervised equations of

    mean((M q - y)_j^2) / E_j  +  lambda_cos * (1 - cos((M q)_j, y_j))
"""
import json
from pathlib import Path

import torch

EPS = 1e-12


class IntervalDesign:
    """Interval ends, read-out matrix M and target energies E, as ``interval_design.py`` writes them."""

    def __init__(self, path, device="cpu"):
        design = json.loads(Path(path).read_text())["selected"]
        self.nodes = design["nodes"]                 # positions of r_1, r_2, r_3 on the teacher's time grid
        self.M = torch.tensor(design["M"], dtype=torch.float32, device=device)          # [5, 5]
        self.E = torch.tensor(design["E"], dtype=torch.float32, device=device)          # [5]
        self.endpoint_energy = design["E"][4]


def equation_loss(design, q, y, equations, lambda_cos):
    """q [n, 5, *latent], y [n, 5, D] -> loss of each sample [n]"""
    p = torch.einsum("jk,nkd->njd", design.M, q.flatten(2))
    error = (p - y).pow(2).mean(2) / (design.E + EPS)
    norms = p.pow(2).sum(2).clamp_min(EPS).sqrt() * y.pow(2).sum(2).clamp_min(EPS).sqrt()
    cosine = (p * y).sum(2) / norms.clamp_min(EPS)
    return (error + lambda_cos * (1.0 - cosine))[:, list(equations)].mean(1)
