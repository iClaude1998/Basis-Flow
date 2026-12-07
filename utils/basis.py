"""The frozen global temporal basis and its analytic integrals.

Time runs from t = 1 (noise) to t = 0 (data).  The student predicts ``q = (v0, a1..a4)`` and the
velocity along the trajectory is

    v(s) = v0 + sum_k phi_k(s) a_k,

with the basis functions phi_k shared by all samples (uncentred weighted temporal PCA of teacher
velocity residuals, ``phi_k(1) = 0``).  Integrating it gives the state at any earlier-indexed time:

    B(t, r)        = [1, mean of phi_1 over (r, t), ..., mean of phi_4 over (r, t)]
    S(x_t; t -> r) = x_t - (t - r) * B(t, r) q

Frozen conventions (they define the teacher targets and must not change):

* time coordinate: the bf16-realised teacher grid tau_j = fp64(bf16(t_start_j)), tau_0 = 1, tau_T = 0
  (T = 50 for the released SANA basis).  The teacher took Euler steps of length
  dt_actual_j = tau_j - tau_{j+1}.
* velocity between grid nodes: piecewise-constant HOLD, v(s) = v(tau_j) on (tau_{j+1}, tau_j], as the
  Euler collection implies — not linear interpolation.  Its integral is piecewise linear in t.
* state realisation: the bf16 tensor fed to the transformer is also the minuend of the advance, i.e.
  x_r = fp32(bf16(x_t)) - (t - r) * B(t, r) q(bf16(x_t), t, c).
"""
from __future__ import annotations

import numpy as np
import torch

from utils.schedule import ANCHORS, N_SEGMENTS


def load_basis(path):
    z = np.load(path)
    b = {
        "phi": z["basis_K4"].astype(np.float64),
        "t_vel": z["t_vel"].astype(np.float64),
        "t_states": z["t_states"].astype(np.float64),
        "dt_actual": z["dt_actual"].astype(np.float64),
        "weights": z["weights"].astype(np.float64),
    }
    assert np.abs(b["phi"][0]).max() == 0.0
    assert np.array_equal(b["t_vel"], b["t_states"][:-1])
    return b


def realised_grid(basis):
    """The exact bf16-realised start times of the teacher's Euler steps, recovered from the basis file."""
    ts = torch.from_numpy(basis["t_vel"]).to(torch.bfloat16).double().numpy()
    tau = np.concatenate([ts, [0.0]])
    assert tau[0] == 1.0 and len(ts) == len(basis["dt_actual"])
    assert np.array_equal(tau[:-1] - tau[1:], basis["dt_actual"]), "basis grid != realised collection dt"
    return ts


def bf16_time(t) -> float:
    """fp64 value of the bf16 realisation of a time (the frozen coordinate)."""
    return float(torch.tensor(float(t), dtype=torch.float64).to(torch.bfloat16))


def sample_intermediate_time(t: float, r: float, u_pool) -> float:
    """A time s in the OPEN interval (r, t), realised in the frozen bf16 coordinate.

    Draws whose realisation lands on either endpoint are rejected; the next value of the (deterministic,
    step-addressed) pool is used."""
    for u in u_pool:
        s = bf16_time(r + (t - r) * float(u))
        if r < s < t:
            return s
    raise RuntimeError(f"no admissible s in ({r}, {t}) after {len(u_pool)} draws")


class TemporalBasis:
    """Cumulative integrals of the K = 4 basis on the realised grid (fp64 NumPy core)."""

    def __init__(self, basis_path):
        b = load_basis(basis_path)
        phi = b["phi"]                                   # [T,4] fp64, phi[0] = 0
        self.dt = b["dt_actual"]                         # [T] fp64 > 0
        self.n_grid = len(self.dt)                       # T, the teacher's Euler steps
        tsb = realised_grid(b)                           # [T] realised step start times
        self.tau = np.concatenate([tsb, [tsb[-1] - self.dt[-1]]])   # [T+1]
        assert self.tau[0] == 1.0 and abs(self.tau[-1]) < 1e-12, self.tau[[0, -1]]
        assert np.array_equal(self.tau[:-1] - self.tau[1:], self.dt), "realised grid diffs != dt_actual"
        assert np.abs(phi[0]).max() == 0.0
        self.tau[-1] = 0.0
        # augmented columns: column 0 is the constant function (coefficient v0), columns 1..4 are phi
        self.phi_aug = np.concatenate([np.ones((self.n_grid, 1)), phi], axis=1)     # [T,5]
        self.cum = np.concatenate(
            [np.zeros((1, 5)),
             np.cumsum(self.dt[:, None] * self.phi_aug, axis=0)], axis=0)           # [T+1,5]
        self.t0 = float(self.tau[0])

    def integral_from_start(self, t):
        """t [N] fp64 -> [N,5]: integral of phi_aug over (t, tau_0)."""
        t = np.asarray(t, dtype=np.float64)
        assert np.all(t >= -1e-12), t.min()
        out = np.empty((t.shape[0], 5))
        # l such that tau_{l+1} < t <= tau_l  (tau is decreasing)
        l = np.searchsorted(-self.tau, -t, side="left") - 1
        l = np.clip(l, 0, self.n_grid - 1)
        out[:] = self.cum[l] + (self.tau[l] - t)[:, None] * self.phi_aug[l]
        above = t > self.t0
        if above.any():
            out[above] = -(t[above] - self.t0)[:, None] * self.phi_aug[0]
        return out

    def mean_rows(self, t, r):
        """t, r [N] fp64 with t > r -> B(t, r) [N,5] fp64.  Column 0 is 1 by telescoping."""
        t = np.asarray(t, dtype=np.float64)
        r = np.asarray(r, dtype=np.float64)
        assert np.all(t - r > 1e-9), (t, r)
        return (self.integral_from_start(r) - self.integral_from_start(t)) / (t - r)[:, None]


class BasisIntegrator:
    """Cached B(t, r) rows and the student's analytic advance / roll-out on the four anchors."""

    def __init__(self, basis_path, device, dtype=torch.float32):
        self.basis = TemporalBasis(basis_path)
        self.dev, self.dtype = device, dtype
        self.anchors = tuple(float(a) for a in ANCHORS)
        assert all(bf16_time(a) == a for a in self.anchors), "an anchor is not exact in bf16"
        assert all(self.anchors[i] > self.anchors[i + 1] for i in range(N_SEGMENTS))
        self._rows = {}
        b10 = self.basis.mean_rows(np.array([1.0]), np.array([0.0]))[0]
        assert abs(b10[0] - 1.0) < 1e-12, b10[0]

    def row(self, t: float, r: float):
        """B(t, r) as a [5] tensor (memoised; computed in fp64)."""
        key = (float(t), float(r))
        v = self._rows.get(key)
        if v is None:
            assert t > r, (t, r)
            v = torch.tensor(self.basis.mean_rows(np.array([t]), np.array([r]))[0],
                             dtype=self.dtype, device=self.dev)
            self._rows[key] = v
        return v

    def advance(self, x_bf16, q, t: float, r: float):
        """S(x; t -> r) from an already predicted q.  x [n,*latent] bf16, q [n,5,*latent] -> [n,*latent] fp32."""
        n = x_bf16.shape[0]
        u = torch.einsum("k,nkd->nd", self.row(t, r).to(q.dtype), q.reshape(n, 5, -1))
        return (x_bf16.float().reshape(n, -1) - float(t - r) * u).reshape(x_bf16.shape)

    def step(self, student, x_f32, t: float, r: float, cond):
        """One student evaluation at (x, t) followed by the analytic advance to r."""
        if float(t) == float(r):
            return x_f32
        xb = x_f32.to(torch.bfloat16)
        n = xb.shape[0]
        q = student(xb, student.backbone.timestep(t, xb.device, n), *cond)
        return self.advance(xb, q.float(), t, r)

    @torch.no_grad()
    def rollout(self, student, x1_f32, k: int, cond):
        """Advance from the noise anchor to anchor k with k student evaluations (k == 0 -> the input).

        Each segment re-predicts q at its own start.  Always no_grad: roll-out states are inputs, never
        part of a backward graph."""
        assert 0 <= k <= N_SEGMENTS
        x = x1_f32
        for j in range(k):
            x = self.step(student, x, self.anchors[j], self.anchors[j + 1], cond)
        return x

    def endpoint(self, x_bf16, q, t: float):
        """S(x; t -> 0): read the data endpoint directly from an anchor."""
        return self.advance(x_bf16, q, float(t), 0.0)
