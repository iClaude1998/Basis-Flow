"""The global temporal basis and its analytic integral, with which one student evaluation covers a whole interval.

Time runs from t = 1 (noise) to t = 0 (data).  The student predicts q = (v0, a1..a4), and

    v(s)           = v0 + sum_k phi_k(s) a_k                      the velocity along the trajectory
    B(t, r)        = [1, mean of phi_1 over (r, t), ..., mean of phi_4 over (r, t)]
    S(x_t; t -> r) = x_t - (t - r) * B(t, r) q                    the state at a later time

The basis functions phi_k are values on the time grid of the teacher's sampler: tau_0 = 1 > tau_1 > ... > tau_T = 0.
Between two grid times the velocity is constant, v(s) = v(tau_j) on (tau_{j+1}, tau_j], as in the teacher's Euler steps.
"""
import functools

import numpy as np
import torch


class TemporalBasis:
    """The basis on the teacher's grid and its cumulative integrals (fp64).  Column 0 is the constant function of v0."""

    def __init__(self, path):
        with np.load(path) as basis:
            self.dt = basis["dt_actual"]                                                     # [T]
            self.functions = np.concatenate([np.ones((len(self.dt), 1)), basis["basis_K4"]], axis=1)      # [T, 5]
        self.tau = np.concatenate([[1.0], 1.0 - np.cumsum(self.dt)])                         # [T + 1]
        self.cumulative = np.concatenate([np.zeros((1, 5)), np.cumsum(self.dt[:, None] * self.functions, axis=0)])

    def integral(self, t):
        """Integral of the five functions over (t, 1)."""
        j = max(np.searchsorted(-self.tau, -t) - 1, 0)                                       # tau_{j+1} < t <= tau_j
        return self.cumulative[j] + (self.tau[j] - t) * self.functions[j]

    def mean(self, t, r):
        """B(t, r)"""
        return (self.integral(r) - self.integral(t)) / (t - r)


class BasisIntegrator:
    """Moves the student's state from one time to another."""

    def __init__(self, basis_path, device):
        basis = TemporalBasis(basis_path)
        self.row = functools.cache(lambda t, r: torch.tensor(basis.mean(t, r), dtype=torch.float32, device=device))

    def advance(self, x, q, t, r):
        """S(x; t -> r) for x [n, *latent] in bf16, exactly what the network saw, and q [n, 5, *latent].  -> fp32"""
        velocity = torch.einsum("k,nkd->nd", self.row(t, r), q.flatten(2))
        return (x.float().flatten(1) - (t - r) * velocity).reshape(x.shape)

    @torch.no_grad()
    def rollout(self, student, x, cond, times):
        """The student's sampler: from x at times[0] to times[-1], with one evaluation per interval.  -> fp32"""
        for t, r in zip(times[:-1], times[1:]):
            x = x.to(torch.bfloat16)
            x = self.advance(x, student(x, t, cond), t, r)
        return x.float()
