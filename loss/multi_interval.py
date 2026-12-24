"""Multi-interval equation loss.

One prediction ``q = (v0, a1..a4)`` made at the noise anchor is read out through five fixed linear
equations and compared with teacher quantities:

    y_0 = v0                               initial velocity of the teacher trajectory
    y_j = (x_1 - x_{r_j}) / (1 - r_j)      mean velocity over (r_j, 1), j = 1..3
    y_4 =  x_1 - x_0                       mean velocity over the whole trajectory (endpoint displacement)

In the paper's numbering these are E1 (y_0) .. E5 (y_4).  The interval ends r_1 > r_2 > r_3 and the 5x5
read-out matrix M (rows ``[1, B(1, r_j)]``) come from a frozen interval design; E holds the per-equation
target energies used as normalisers.  Per equation the loss is a normalised squared error plus a cosine
term, averaged over the supervised equations ``rows``:

    L_j = mean_d (M q - y)_j^2 / (E_j + eps)  +  lambda_cos * (1 - cos((M q)_j, y_j))
    L   = mean_{j in rows} L_j

The 4-NFE student supervises the four interval means E2-E5 (``rows = (1, 2, 3, 4)``), as in the paper;
the 1-NFE student supervises all five.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

EPS = 1e-12
COS_EPS = 1e-12


class FiveEquationOperator:
    def __init__(self, design_path, device="cpu", dtype=torch.float32):
        design_path = Path(design_path)
        raw = open(design_path, "rb").read()
        self.design_sha = hashlib.sha256(raw).hexdigest()
        sha_file = design_path.with_suffix(".sha256")
        if sha_file.exists():
            assert self.design_sha == sha_file.read_text().split()[0], "interval design hash mismatch"
        sel = json.loads(raw)["selected"]
        self.nodes = [int(j) for j in sel["nodes"]]      # grid indices of r_1, r_2, r_3 ([2, 14, 38] for SANA)
        self.r = [float(x) for x in sel["r"]]
        assert len(self.nodes) == 3 and self.nodes == sorted(set(self.nodes)), self.nodes
        # fp64 masters from the JSON; training copies derived from them
        self.M64 = torch.tensor(sel["M"], dtype=torch.float64)
        self.E64 = torch.tensor(sel["E"], dtype=torch.float64)
        self.M = self.M64.to(device, dtype)                              # [5,5]
        self.E = self.E64.to(device, dtype)                              # [5]

    def predict(self, q):
        """q [B,5,D] -> the five read-outs [B,5,D]."""
        return torch.einsum("jk,bkd->bjd", self.M.to(q.dtype), q)


ALL_EQUATIONS = (0, 1, 2, 3, 4)


def five_equation_loss(op, q, y, lam, rows=ALL_EQUATIONS):
    """Per-sample loss.  q [B,5,...], y [B,5,D] -> (loss [B], normalised mse [B,5], cosine [B,5]).

    ``rows`` selects the equations the loss averages over; the diagnostics cover all five."""
    B = q.shape[0]
    yh = op.predict(q.reshape(B, 5, -1))
    raw = (yh - y).pow(2).mean(dim=2)                                      # [B,5]
    norm = raw / (op.E.to(raw.dtype) + EPS)
    num = (yh * y).sum(dim=2)
    den = (yh.pow(2).sum(dim=2).clamp_min(COS_EPS).sqrt() * y.pow(2).sum(dim=2).clamp_min(COS_EPS).sqrt())
    cos = num / den.clamp_min(COS_EPS)
    rows = list(rows)
    if not rows or sorted(set(rows)) != rows or not set(rows) <= set(ALL_EQUATIONS):
        raise ValueError(f"invalid equation rows {rows}")
    per_eq = norm + lam * (1.0 - cos)
    return per_eq[:, rows].mean(dim=1), norm, cos
