"""BasisFlow — interval design of the multi-interval equation loss.

    python interval_design.py                                  # reads <run_root>/basis_<backbone>/
    python interval_design.py paths.basis_dir=/runs/basis_sana

The equation loss reads one student prediction ``q = (v0, a1..a4)`` through five linear equations and
compares each with a teacher quantity (``loss/multi_interval.py``):

    y_0 = v(tau_0)                                    the initial velocity
    y_k = (x_0 - x_{j_k}) / (tau_0 - tau_{j_k})       mean velocity over three intervals, k = 1..3
    y_4 =  x_0 - x_T                                  mean velocity over the whole trajectory

with read-out matrix  M = [A(tau_0); B(tau_0, tau_j1); B(tau_0, tau_j2); B(tau_0, tau_j3); B(tau_0, 0)].
Five equations determine the five fields exactly, so WHICH interval ends j1 < j2 < j3 are used decides
how well the solved ``q_dag = M^-1 y`` represents the teacher's velocity along the whole trajectory.
This script chooses them, exhaustively over all node triples, on the basis-fit trajectories:

    feasible     rank(W^1/2 M) = 5 and cond(W^1/2 M) <= 50,   W = diag(1 / E),  E_j = mean |y_j|^2 / D
    error        E_vel(q) = sqrt( sum_j w_j |A(tau_j) q - v(tau_j)|^2 / sum_j w_j |v(tau_j)|^2 ) per trajectory
    ratio        median E_vel(q_dag) / median E_vel(q_star),  q_star = (v_0, Phi^T W (V - v_0)) the oracle
                 projection of the trajectory on the basis
    winner       lexicographic minimum of ( largest ratio over 5 folds of the trajectories, ratio over
                 all trajectories, the same ratio of 90th percentiles, cond(W^1/2 M), node indices )

No trajectory is read: every quantity is a function of the three Gram matrices that
``basis_extraction.py step=collect`` stored per trajectory.  The result, ``interval_design.json`` (nodes,
interval ends r, M and the energies E), is what ``paths.interval_design`` of a training run points to.
"""
from __future__ import annotations

import hashlib
import itertools
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from basis_extraction import DESIGN_GRAMS
from utils.basis import TemporalBasis
from utils.config import freeze, register_resolvers
from utils.io import atomic_write_json, sha_file

register_resolvers()
EPS = 1e-12                       # the loss's own regulariser of the energies
KAPPA_MAX = 50.0
N_FOLDS = 5
RULE = ("rank 5; cond(W^1/2 M) <= 50; then minimise (max fold median ratio, pooled median ratio, "
        "pooled P90 ratio, cond(W^1/2 M), node indices) lexicographically")


# ====================================================================== geometry
class Geometry:
    """The time grid and the basis as the five equations see them (fp64).

    A [T, 5]   rows A(tau_j) = [1, phi_1(tau_j), ..., phi_4(tau_j)]: the velocity at node j is A_j q
    B [T, 5]   row j-1 = B(tau_0, tau_j): the mean velocity over (tau_j, tau_0) is B q
    """

    def __init__(self, basis_path):
        tb = TemporalBasis(basis_path)
        self.tau, self.dt, self.steps = tb.tau, tb.dt, len(tb.dt)
        self.w = self.dt / self.dt.sum()
        self.A = tb.phi_aug
        self.GA = self.A.T @ (self.w[:, None] * self.A)                     # A^T W A
        span = self.tau[0] - self.tau[1:]                                   # tau_0 - tau_j, j = 1..T
        assert np.all(np.abs(span - np.cumsum(self.dt)) < 1e-15), "state times do not add up to the steps"
        self.B = np.cumsum(self.dt[:, None] * self.A, 0) / span[:, None]

    def M_of(self, nodes):
        j1, j2, j3 = nodes
        return np.stack([self.A[0], self.B[j1 - 1], self.B[j2 - 1], self.B[j3 - 1], self.B[self.steps - 1]])

    def rows_of(self, nodes):
        """Indices of the five measurements among the T + 1 rows y_0..y_T."""
        return [0, nodes[0], nodes[1], nodes[2], self.steps]


def conditioning(M, E):
    W = 1.0 / (E + EPS)
    sigma = np.linalg.svd(np.sqrt(W)[:, None] * M, compute_uv=False)
    return {"W": W, "sigma": sigma, "rank": int((sigma > sigma[0] * 1e-12).sum()),
            "kappa2": float(sigma[0] / sigma[-1]) if sigma[-1] > 0 else float("inf")}


# ====================================================================== statistics
def load_grams(basis_dir: Path, basis):
    """The per-trajectory Gram matrices of the basis fit, in manifest order."""
    files = sorted((basis_dir / "shards").glob("shard_*.npz"))
    if not files:
        raise SystemExit(f"no shards in {basis_dir}/shards; run basis_extraction.py first")
    ids, residual, grams, dims = [], [], {k: [] for k in DESIGN_GRAMS}, set()
    for path in files:
        z = np.load(path, allow_pickle=False)
        if not set(DESIGN_GRAMS) <= set(z.files):
            raise SystemExit(f"{path} holds no interval-design statistics (collected by an older "
                             "basis_extraction.py); collect again into a new paths.out_dir")
        ids.extend(z["sample_ids"].tolist())
        residual.extend(z["grams"])
        dims.add(int(z["latent_dim"]))
        for k in DESIGN_GRAMS:
            grams[k].append(z[k])
    # the basis file must be the fit of exactly these trajectories
    if len(ids) != int(basis["n_fit"]) or not np.array_equal(np.stack(residual).sum(axis=0), basis["gram_unweighted"]):
        raise SystemExit(f"{basis_dir}/pca_basis.npz was not fitted on the trajectories in {basis_dir}/shards")
    assert len(dims) == 1
    return ids, {k: np.concatenate(v) for k, v in grams.items()}, dims.pop()


def sufficient_statistics(grams, geo: Geometry):
    """Gram matrices -> the statistics the selection needs, per trajectory n.

    With V the velocities, Y the measurement rows, q_star = P V the oracle projection and b = A^T W V:

        G   [n, T+1, T+1]  Y Y^T              C   [n, 5, T+1]  b Y^T
        Qq  [n, 5, 5]      q_star q_star^T    Qb  [n, 5, 5]    q_star b^T        v2 [n]  sum_j w_j |v_j|^2
    """
    T, w, phi = geo.steps, geo.w, geo.A[:, 1:]
    P = np.zeros((5, T))                       # q_star = (v_0, Phi^T W (V - v_0))
    P[0, 0] = 1.0
    P[1:] = (phi * w[:, None]).T
    P[1:, 0] -= (phi * w[:, None]).sum(0)
    Bm = (geo.A * w[:, None]).T                # b = A^T W V
    VV = grams["velocity_gram"]
    return {"G": grams["state_gram"], "C": Bm @ grams["cross_gram"], "Qq": P @ VV @ P.T, "Qb": P @ VV @ Bm.T,
            "v2": np.einsum("j,njj->n", w, VV)}


def _relative(error2, v2):
    return np.sqrt(np.maximum(error2 / v2, 0.0))


def oracle_error(S, geo: Geometry):
    """E_vel(q_star) per trajectory: the best any five fields can do under this basis with v_0 exact."""
    return _relative(np.einsum("ij,nji->n", geo.GA, S["Qq"]) - 2 * np.einsum("nii->n", S["Qb"]) + S["v2"], S["v2"])


def equation_error(S, geo: Geometry, nodes, M_inv):
    """E_vel(q_dag) per trajectory for one candidate, q_dag = M^-1 y."""
    rows = geo.rows_of(nodes)
    qq = M_inv @ S["G"][:, rows][:, :, rows] @ M_inv.T                       # q_dag q_dag^T
    qb = M_inv @ np.transpose(S["C"][:, :, rows], (0, 2, 1))                 # q_dag b^T
    return _relative(np.einsum("ij,nji->n", geo.GA, qq) - 2 * np.einsum("nii->n", qb) + S["v2"], S["v2"])


def fold_assignment(sample_ids):
    """Deterministic folds: rank the sample ids by SHA-256, fold = rank mod 5."""
    order = sorted((hashlib.sha256(s.encode("utf-8")).hexdigest(), s) for s in sample_ids)
    fold_of = {s: rank % N_FOLDS for rank, (_, s) in enumerate(order)}
    return np.array([fold_of[s] for s in sample_ids])


# ====================================================================== selection
def select(S, sample_ids, geo: Geometry, latent_dim, top=10, log=print):
    """Exhaustive search.  -> (design dict of the winner, ranked list of the best candidates)."""
    t0 = time.time()
    fold = fold_assignment(sample_ids)
    energies = np.einsum("njj->nj", S["G"]).mean(0) / latent_dim             # E_j for every node, [T+1]
    oracle = oracle_error(S, geo)
    oracle_fold = np.array([np.median(oracle[fold == f]) for f in range(N_FOLDS)])
    oracle_med, oracle_p90 = np.median(oracle), np.percentile(oracle, 90)

    candidates = list(itertools.combinations(range(1, geo.steps), 3))        # interior nodes j1 < j2 < j3
    feasible = []
    for nodes in candidates:
        c = conditioning(geo.M_of(nodes), energies[geo.rows_of(nodes)])
        if c["rank"] == 5 and c["kappa2"] <= KAPPA_MAX:
            feasible.append((nodes, c["kappa2"]))
    log(f"[design] {len(candidates)} node triples, {len(feasible)} feasible ({time.time() - t0:.0f}s)")
    if not feasible:
        raise SystemExit("no node triple gives a well-conditioned set of five equations")

    ranked = []
    for i, (nodes, kappa) in enumerate(feasible, 1):
        error = equation_error(S, geo, nodes, np.linalg.inv(geo.M_of(nodes)))
        fold_ratio = np.array([np.median(error[fold == f]) for f in range(N_FOLDS)]) / oracle_fold
        key = (float(fold_ratio.max()), float(np.median(error) / oracle_med),
               float(np.percentile(error, 90) / oracle_p90), float(kappa), list(nodes))
        ranked.append((key, fold_ratio.tolist()))
        if i % 2000 == 0:
            log(f"[design] scored {i}/{len(feasible)} ({time.time() - t0:.0f}s)")
    ranked.sort()                                                            # exact float comparison

    def describe(key, fold_ratio):
        return {"nodes": key[4], "r": [float(geo.tau[j]) for j in key[4]], "fold_median_ratio": fold_ratio,
                "max_fold_median_ratio": key[0], "pooled_median_ratio": key[1], "pooled_p90_ratio": key[2],
                "kappa2": key[3]}

    best = describe(*ranked[0])
    M = geo.M_of(best["nodes"])
    E = energies[geo.rows_of(best["nodes"])]
    c = conditioning(M, E)
    selected = {**best, "rank": c["rank"], "sigma": c["sigma"].tolist(), "M": M.tolist(),
                "M_inv": np.linalg.inv(M).tolist(), "E": E.tolist(), "W": c["W"].tolist()}
    design = {"selected": selected, "rule": RULE, "n_candidates": len(candidates), "n_feasible": len(feasible),
              "n_trajectories": len(sample_ids), "oracle_median_error": float(oracle_med),
              "energies_by_node": energies.tolist(), "top": [describe(*r) for r in ranked[:top]]}
    return design


# ====================================================================== entry
@hydra.main(version_base=None, config_path="configs", config_name="interval_design")
def main(cfg: DictConfig) -> None:
    cfg = freeze(cfg)
    basis_dir = Path(cfg.paths.basis_dir)
    basis_path = basis_dir / "pca_basis.npz"
    if not basis_path.is_file():
        raise SystemExit(f"no basis in {basis_dir}; run basis_extraction.py first (paths.basis_dir)")
    basis = np.load(basis_path, allow_pickle=False)
    sample_ids, grams, latent_dim = load_grams(basis_dir, basis)
    geo = Geometry(basis_path)
    design = select(sufficient_statistics(grams, geo), sample_ids, geo, latent_dim, top=int(cfg.top))
    design.update(backbone=str(cfg.backbone.name), basis_sha256=sha_file(basis_path))

    path = basis_dir / "interval_design.json"
    atomic_write_json(path, design)
    digest = sha_file(path)
    path.with_suffix(".sha256").write_text(f"{digest}  {path.name}\n")
    best = design["selected"]
    print(f"[design] nodes {best['nodes']}  r = {best['r']}\n"
          f"[design] five-equation / oracle velocity error: median x{best['pooled_median_ratio']:.4f}, "
          f"worst fold x{best['max_fold_median_ratio']:.4f}, cond {best['kappa2']:.2f}\n"
          f"[design] {path}\n"
          f"         to distil with it: paths.interval_design={path}", flush=True)


if __name__ == "__main__":
    main()
