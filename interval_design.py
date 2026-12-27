"""The choice of the intervals of the multi-interval equation loss.

    python interval_design.py                          # reads the results of basis_extraction.py

The equation loss compares M q, for the student's prediction q = (v0, a1..a4), with five velocities y of the teacher:
the one at the noise, the mean ones over three intervals (r_j, 1), and the mean one over the whole time
(``loss/multi_interval.py``).  Five equations determine q, and the r_j decide how well the solution M^-1 y represents
the velocity along the trajectory.  All triples of times on the sampler's grid are tried on the trajectories of the
basis fit:

    allowed    cond(W^1/2 M) <= 50, with W = diag(1 / E) and E_j the mean energy of y_j
    error      of a trajectory: relative time-weighted error of the velocity that M^-1 y represents
    ratio      its median over trajectories, divided by the median error of the best q, which is the projection of the
               trajectory on the basis
    chosen     the triple with the smallest (largest ratio in five folds of the trajectories, ratio over all of them,
               the same ratio of 90th percentiles, condition number)

Everything follows from the Gram matrices that ``basis_extraction.py step=collect`` has kept of every trajectory.
"""
import hashlib
import itertools
from pathlib import Path

import hydra
import numpy as np

from loss.multi_interval import EPS
from utils.basis import TemporalBasis
from utils.config import freeze
from utils.io import sha_file, write_json

MAX_CONDITION = 50.0
FOLDS = 5
GRAMS = ("velocity_gram", "state_gram", "cross_gram")


def load_grams(folder):
    """-> (sample ids, dimension of a latent, [V V^T, Y Y^T, V Y^T of all trajectories])"""
    paths = sorted((folder / "shards").glob("shard_*.npz"))
    if not paths:
        raise SystemExit(f"no shards in {folder}; run basis_extraction.py first")
    shards = [np.load(path) for path in paths]
    return ([sample for shard in shards for sample in shard["sample_ids"].tolist()], int(shards[0]["latent_dim"]),
            [np.concatenate([shard[name] for shard in shards]) for name in GRAMS])


def fold_of(samples):
    """The fold of every sample: its rank in the order of the hashes, modulo the number of folds."""
    order = sorted(samples, key=lambda s: hashlib.sha256(s.encode()).hexdigest())
    rank = {sample: i for i, sample in enumerate(order)}
    return np.array([rank[s] % FOLDS for s in samples])


def select(basis, samples, latent_dim, grams, top):
    """-> the design, with the ``top`` best triples"""
    A, T = basis.functions, len(basis.dt)                    # A[j] q is the velocity at tau_j
    B = basis.cumulative[1:] / (1.0 - basis.tau[1:])[:, None]          # B[j - 1] q is the mean velocity over (tau_j, 1)
    w = basis.dt / basis.dt.sum()
    VV, YY, VY = grams
    energies = np.einsum("njj->nj", YY).mean(0) / latent_dim
    AW = (A * w[:, None]).T
    AWA, AWVY, norm = A.T @ (w[:, None] * A), AW @ VY, np.einsum("j,njj->n", w, VV)

    def error(qq, qv):
        """Relative error of every trajectory from q q^T and q (A^T W V)^T, [n, 5, 5]"""
        squared = np.einsum("ij,nji->n", AWA, qq) - 2 * np.einsum("nii->n", qv) + norm
        return np.sqrt(np.maximum(squared / norm, 0.0))

    projection = np.zeros((5, T))                            # best q = (v_0, Phi^T W (V - v_0)) = projection V
    projection[0, 0] = 1.0
    projection[1:] = AW[1:]
    projection[1:, 0] -= AW[1:].T.sum(0)
    best = error(projection @ VV @ projection.T, projection @ VV @ AW.T)

    folds = [fold_of(samples) == f for f in range(FOLDS)]
    best_medians = np.array([np.median(best[fold]) for fold in folds])
    found = []
    for nodes in itertools.combinations(range(1, T), 3):
        rows = [0, *nodes, T]
        M = np.stack([A[0], *(B[j - 1] for j in rows[1:])])
        singular = np.linalg.svd(np.sqrt(1.0 / (energies[rows] + EPS))[:, None] * M, compute_uv=False)
        if singular[0] > MAX_CONDITION * singular[-1]:
            continue
        inverse = np.linalg.inv(M)
        e = error(inverse @ YY[:, rows][:, :, rows] @ inverse.T, inverse @ AWVY[:, :, rows].transpose(0, 2, 1))
        ratios = np.array([np.median(e[fold]) for fold in folds]) / best_medians
        found.append((float(ratios.max()), float(np.median(e) / np.median(best)),
                      float(np.percentile(e, 90) / np.percentile(best, 90)), float(singular[0] / singular[-1]),
                      nodes, M))
    if not found:
        raise SystemExit("no triple of times gives five well-conditioned equations")
    found.sort(key=lambda f: f[:5])

    def describe(largest_ratio, ratio, ratio_p90, condition, nodes, M):
        return {"nodes": nodes, "r": [float(basis.tau[j]) for j in nodes], "max_fold_median_ratio": largest_ratio,
                "pooled_median_ratio": ratio, "pooled_p90_ratio": ratio_p90, "kappa2": condition}
    *_, nodes, M = found[0]
    return {"selected": {**describe(*found[0]), "M": M.tolist(), "E": energies[[0, *nodes, T]].tolist()},
            "trajectories": len(samples), "allowed_triples": len(found), "top": [describe(*f) for f in found[:top]]}


@hydra.main(version_base=None, config_path="configs", config_name="interval_design")
def main(cfg):
    cfg = freeze(cfg)
    folder = Path(cfg.paths.basis_dir)
    basis, path = folder / "pca_basis.npz", folder / "interval_design.json"
    if not basis.is_file():
        raise SystemExit(f"no basis in {folder}; run basis_extraction.py first")
    design = select(TemporalBasis(basis), *load_grams(folder), cfg.top)
    write_json(path, {**design, "basis_sha256": sha_file(basis)})
    chosen = design["selected"]
    print(f"[design] r = {chosen['r']}, times {chosen['nodes']} of the grid; the error is "
          f"{chosen['pooled_median_ratio']:.4f} times the smallest possible one\n"
          f"[design] to train with it: paths.interval_design={path}", flush=True)


if __name__ == "__main__":
    main()
