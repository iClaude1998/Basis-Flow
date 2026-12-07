"""BasisFlow — extraction of the global temporal basis.

    python basis_extraction.py                         # the three steps below, for the default backbone
    python basis_extraction.py backbone=sana step=manifest
    python basis_extraction.py step=collect collect.device=cuda:0 collect.num_workers=2 collect.worker=0
    python basis_extraction.py step=collect collect.device=cuda:1 collect.num_workers=2 collect.worker=1
    python basis_extraction.py step=fit

The velocity of a teacher trajectory is written as  v(t) = v(t_0) + R(t), with R the residual to the
velocity at the noise end.  The basis is the set of time functions phi_1..phi_K, shared by ALL prompts
and noises, that best represents R in the time-weighted least-squares sense:

1. manifest   draw the fit prompts from the training caption table; one noise seed per prompt
2. collect    run the frozen, guided teacher's own Euler sampler for every prompt and keep, per
              trajectory, the T x T temporal Gram matrix  M = R R^T,  R_j = v(t_j) - v(t_0)
              (plus three more small Gram matrices that ``interval_design.py`` selects the loss's
              interval ends from, so the teacher runs once for both)
3. fit        sum the Gram matrices, weight every time node by the step it is held for
              (w_j = dt_j / sum dt), and take the leading eigenvectors:

                  G = W^1/2 (sum_i M_i) W^1/2 = U diag(lambda) U^T,     Phi = W^-1/2 U[:, :K]

              Phi is W-orthonormal (Phi^T W Phi = I), every phi_k vanishes at t_0, and nothing is
              centred: no mean over samples or latent coordinates is removed.

Only Gram matrices are stored (about T x T per trajectory), never the trajectories.  Collection is
resumable: a finished shard is never recomputed, and several processes can share the work.

Nothing in this file is model specific — the teacher is reached through ``models/backbones`` — so the
same three steps extract the basis of any registered backbone.

A basis is the root of a model's frozen artifacts: the interval design (``interval_design.py``) and the
teacher targets (``teacher_corpus.py``, or computed online during training) are computed FROM it.  A newly
extracted basis therefore cannot be combined with a corpus that was built on another one; the trainer
checks ``basis_sha256`` and refuses.
"""
from __future__ import annotations

import json
import os
import random
import sys
import time
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.config import freeze, register_resolvers
from utils.io import atomic_write_json, atomic_write_text, sha_file
from utils.prompts import canonical_json, noise_seed, prompt_group, read_prompts, sample_id, sha256_text

register_resolvers()
STEPS = ("manifest", "collect", "fit", "all")
TRAINER_RANKS = (4, 8)           # basis_K4: the student's basis; basis_K8: the corpus coefficients
DESIGN_GRAMS = ("velocity_gram", "state_gram", "cross_gram")      # read by interval_design.py


# ====================================================================== 1. manifest
def draw_manifest(rows, tag, seed, count):
    """Pick ``count`` distinct prompts.  Rows are grouped by normalised prompt first, so a prompt that
    occurs several times in the table is drawn at most once (its lowest row represents it)."""
    groups = {}
    for row_index, prompt in rows:
        groups.setdefault(prompt_group(prompt), []).append((row_index, prompt))
    if len(groups) < count:
        raise SystemExit(f"only {len(groups)} distinct prompts available, sampling.fit_count asks for {count}")
    keys = sorted(groups)                                   # order independent of the table's row order
    random.Random(f"{tag}|manifest|{seed}").shuffle(keys)
    records = []
    for uid, key in enumerate(keys[:count]):
        members = sorted(groups[key])
        row_index, prompt = members[0]
        sid = sample_id(row_index)
        records.append({"uid": uid, "sample_id": sid, "split": "fit", "row_index": row_index,
                        "prompt": prompt, "prompt_sha256": sha256_text(prompt), "prompt_norm_sha256": key,
                        "duplicate_rows_in_tsv": len(members),
                        "latent_seed": noise_seed(tag, seed, sid)})
    assert len({r["sample_id"] for r in records}) == count, "duplicate sample ids"
    assert len({r["latent_seed"] for r in records}) == count, "noise seed collision"
    return records, len(groups)


def build_manifest(cfg, out_dir: Path):
    prompts_path = Path(cfg.paths.prompts)
    if not prompts_path.is_file():
        raise SystemExit(f"caption table not found: {prompts_path} (paths.prompts)")
    rows = read_prompts(prompts_path, cfg.prompts)
    tag, seed = str(cfg.backbone.sample_tag), int(cfg.backbone.sample_seed)
    records, n_groups = draw_manifest(rows, tag, seed, int(cfg.sampling.fit_count))
    text = "".join(canonical_json(r) + "\n" for r in records)
    digest = sha256_text(text)
    stats_path = out_dir / "manifest_stats.json"
    if stats_path.exists():
        if json.loads(stats_path.read_text())["manifest_sha256"] != digest:
            raise SystemExit(f"{out_dir} already holds a different manifest; choose another paths.out_dir")
    else:
        atomic_write_text(out_dir / "manifest.jsonl", text)
        # the corpus keeps these prompts out of its validation split (teacher_corpus.py, paths.reserved_rows)
        atomic_write_json(out_dir / "reserved_rows.json", {"fit": [r["row_index"] for r in records]})
        atomic_write_json(stats_path, {
            "manifest_sha256": digest, "prompts": str(prompts_path), "prompts_sha256": sha_file(prompts_path),
            "valid_rows": len(rows), "distinct_prompts": n_groups, "fit_count": len(records),
            "sample_seed": seed, "sample_tag": tag})
    print(f"[manifest] {len(records)} prompts drawn from {n_groups:,} distinct ({len(rows):,} valid rows) "
          f"-> {out_dir / 'manifest.jsonl'}", flush=True)


def load_manifest(out_dir: Path):
    path = out_dir / "manifest.jsonl"
    if not path.is_file():
        raise SystemExit(f"no manifest in {out_dir}; run step=manifest first")
    text = path.read_text(encoding="utf-8")
    digest = json.loads((out_dir / "manifest_stats.json").read_text())["manifest_sha256"]
    if sha256_text(text) != digest:
        raise SystemExit(f"{path} does not match manifest_stats.json")
    return [json.loads(line) for line in text.splitlines() if line.strip()], digest


# ====================================================================== 2. collect
def shard_layout(records, shard_size):
    return [records[i:i + shard_size] for i in range(0, len(records), shard_size)]


def shard_path(out_dir: Path, index: int) -> Path:
    return out_dir / "shards" / f"shard_{index:05d}.npz"


def collection_binding(cfg, manifest_sha256) -> str:
    """Identity of what a shard holds: the manifest, the shard layout and the teacher definition."""
    teacher = {k: v for k, v in OmegaConf.to_container(cfg.backbone, resolve=True).items()
               if k != "lora_targets"}                      # student-only setting
    identity = {"manifest": manifest_sha256, "shard_size": int(cfg.collect.shard_size), "backbone": teacher}
    if cfg.collect.compile is not None:                      # a compiled teacher rounds differently
        identity["compile"] = str(cfg.collect.compile)
    return sha256_text(canonical_json(identity))


def read_shard(out_dir: Path, index: int, binding: str, expected_ids):
    """The arrays of a finished shard, or None if it has not been written yet."""
    path = shard_path(out_dir, index)
    if not path.is_file():
        return None
    z = np.load(path, allow_pickle=False)
    if str(z["binding"]) != binding or z["sample_ids"].tolist() != list(expected_ids):
        raise SystemExit(f"{path} was collected with another manifest or teacher configuration; "
                         "choose another paths.out_dir")
    return z


def residual_gram(velocities) -> np.ndarray:
    """[T, ...] velocities of one trajectory -> T x T Gram matrix of R_j = v_j - v_0 (fp64, unweighted;
    the time weights are applied at fit time)."""
    v = velocities.float().reshape(velocities.shape[0], -1).cpu().numpy().astype(np.float64)
    residual = v - v[0][None, :]
    return residual @ residual.T


def measurement_grams(velocities, states, tau) -> dict:
    """Per-trajectory statistics for the interval design (fp64).

    The equation loss compares the student with the teacher's mean velocity over (tau_j, tau_0),

        y_0 = v_0,      y_j = (x_0 - x_j) / (tau_0 - tau_j),   j = 1..T      (x_j: the sampler's states)

    Every candidate set of interval ends is scored from inner products of these rows and of the
    velocities, so three Gram matrices per trajectory are all that has to be kept:

        velocity_gram [T, T]      V V^T
        state_gram    [T+1, T+1]  Y Y^T
        cross_gram    [T, T+1]    V Y^T
    """
    V = velocities.double().reshape(velocities.shape[0], -1).cpu().numpy()
    X = states.double().reshape(states.shape[0], -1).cpu().numpy()
    Y = np.empty_like(X)
    Y[0] = V[0]
    Y[1:] = (X[0][None] - X[1:]) / (tau[0] - tau[1:])[:, None]
    return {"velocity_gram": V @ V.T, "state_gram": Y @ Y.T, "cross_gram": V @ Y.T}


def collect(cfg, out_dir: Path) -> bool:
    """Collect this worker's unfinished shards.  -> True if every shard of the manifest is finished."""
    records, manifest_sha256 = load_manifest(out_dir)
    binding = collection_binding(cfg, manifest_sha256)
    shards = shard_layout(records, int(cfg.collect.shard_size))
    workers, worker = int(cfg.collect.num_workers), int(cfg.collect.worker)
    if not 0 <= worker < workers:
        raise SystemExit("collect.worker must be in [0, collect.num_workers)")
    ids = [[r["sample_id"] for r in shard] for shard in shards]
    todo = [s for s in range(len(shards)) if s % workers == worker
            and read_shard(out_dir, s, binding, ids[s]) is None]
    print(f"[collect] worker {worker}/{workers}: {len(todo)} of {len(shards)} shards to do", flush=True)
    if todo:
        import torch
        from models.backbones import build_backbone
        from models.teacher import Teacher
        device = torch.device(str(cfg.collect.device))
        backbone = build_backbone(cfg)
        grid = backbone.time_grid()
        text = backbone.load_text_encoder(device, per_sample=True)
        os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(out_dir / "inductor_cache"))
        teacher = Teacher(backbone, device, compile_mode=cfg.collect.compile)
        if teacher.compile_mode:
            print(f"[collect] teacher compiled ({teacher.compile_mode}) in {teacher.warm_up(text):.0f}s", flush=True)
        (out_dir / "shards").mkdir(parents=True, exist_ok=True)
        t_begin = time.time()
        for done, s in enumerate(todo, 1):
            grams, design = [], {k: [] for k in DESIGN_GRAMS}
            for rec in shards[s]:
                velocities, states = teacher.rollout(text, rec["prompt"], rec["latent_seed"])
                grams.append(residual_gram(velocities))
                for k, v in measurement_grams(velocities, states, grid.tau).items():
                    design[k].append(v)
            path = shard_path(out_dir, s)
            tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
            np.savez(tmp, binding=np.array(binding), sample_ids=np.array(ids[s]), grams=np.stack(grams),
                     **{k: np.stack(v) for k, v in design.items()},
                     latent_dim=np.int64(np.prod(backbone.latent_shape)),
                     **{f"grid_{k}": np.asarray(v, dtype=np.float64) for k, v in grid.arrays().items()})
            os.replace(tmp, path)                           # the rename marks the shard as finished
            elapsed = time.time() - t_begin
            print(f"[collect] shard {s:05d} ({done}/{len(todo)}), {elapsed / 60:.1f} min elapsed, "
                  f"about {elapsed / done * (len(todo) - done) / 60:.1f} min left", flush=True)
    missing = sum(not shard_path(out_dir, s).is_file() for s in range(len(shards)))
    if missing:
        print(f"[collect] {missing} shards are still to be written by the other workers", flush=True)
    return not missing


# ====================================================================== 3. fit
def weight_gram(gram, weights) -> np.ndarray:
    """M = R R^T  ->  G = W^1/2 M W^1/2."""
    s = np.sqrt(np.asarray(weights, dtype=np.float64))
    return (s[:, None] * np.asarray(gram, dtype=np.float64)) * s[None, :]


def eigendecompose(gram):
    """Eigenvalues (descending) and eigenvectors of the symmetric T x T weighted Gram matrix.

    Sign convention: the entry of largest magnitude of every eigenvector is positive."""
    gram = np.asarray(gram, dtype=np.float64)
    evals, evecs = np.linalg.eigh(0.5 * (gram + gram.T))
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], np.array(evecs[:, order], dtype=np.float64, copy=True)
    for k in range(evecs.shape[1]):
        if evecs[int(np.argmax(np.abs(evecs[:, k]))), k] < 0:
            evecs[:, k] = -evecs[:, k]
    return evals, evecs


def basis_of_rank(evecs, weights, rank) -> np.ndarray:
    """Phi = W^-1/2 U[:, :K]  (so that Phi^T W Phi = I);  [T, 0] for K = 0."""
    if rank == 0:
        return np.zeros((evecs.shape[0], 0), dtype=np.float64)
    return evecs[:, :rank] / np.sqrt(np.asarray(weights, dtype=np.float64))[:, None]


def fit_basis(gram_unweighted, dt_actual, ranks):
    """The whole fit as a pure function.  -> dict of the arrays written to the basis file (minus grid)."""
    w = np.abs(np.asarray(dt_actual, dtype=np.float64))
    w = w / w.sum()
    gram_weighted = weight_gram(gram_unweighted, w)
    evals, evecs = eigendecompose(gram_weighted)
    return {"eigenvalues": evals, "eigenvectors": evecs, "gram_weighted": gram_weighted,
            "gram_unweighted": gram_unweighted, "weights": w,
            **{f"basis_K{k}": basis_of_rank(evecs, w, k) for k in ranks}}


def fit(cfg, out_dir: Path):
    ranks = [int(k) for k in cfg.fit.ranks]
    if not set(TRAINER_RANKS) <= set(ranks):
        raise SystemExit(f"fit.ranks must include {TRAINER_RANKS}: the trainer reads basis_K4 and basis_K8")
    records, manifest_sha256 = load_manifest(out_dir)
    binding = collection_binding(cfg, manifest_sha256)
    shards = shard_layout(records, int(cfg.collect.shard_size))
    grams, grid = [], None
    for s, shard in enumerate(shards):
        z = read_shard(out_dir, s, binding, [r["sample_id"] for r in shard])
        if z is None:
            raise SystemExit(f"shard {s} of {len(shards)} is missing; finish step=collect first")
        g = {k[len("grid_"):]: z[k] for k in z.files if k.startswith("grid_")}
        if grid is None:
            grid = g
        elif set(g) != set(grid) or not all(np.array_equal(g[k], grid[k]) for k in grid):
            raise SystemExit(f"time grid of shard {s} differs from the first shard")
        grams.extend(z["grams"])
    gram_unweighted = np.stack(grams).sum(axis=0)           # fp64, manifest order
    steps = len(grid["dt_actual"])
    if max(ranks) > steps:
        raise SystemExit(f"fit.ranks asks for rank {max(ranks)} but the sampler has only {steps} time nodes")
    assert np.abs(gram_unweighted[0]).max() == 0.0, "the residual is not anchored at the first time node"
    result = fit_basis(gram_unweighted, grid["dt_actual"], ranks)

    path = out_dir / "pca_basis.npz"
    tmp = path.with_name(f".pca_basis.{os.getpid()}.tmp.npz")
    arrays = {k: result[k] for k in ("eigenvalues", "eigenvectors", "gram_weighted", "gram_unweighted", "weights")}
    np.savez(tmp, **arrays, **grid, n_fit=len(grams), **{f"basis_K{k}": result[f"basis_K{k}"] for k in ranks})
    os.replace(tmp, path)

    evals, w = result["eigenvalues"], result["weights"]
    explained = np.cumsum(evals) / max(float(evals.sum()), 1e-300)
    whitened = {k: np.sqrt(w)[:, None] * result[f"basis_K{k}"] for k in ranks if k}
    summary = {
        "basis": str(path), "basis_sha256": sha_file(path), "backbone": str(cfg.backbone.name),
        "manifest_sha256": manifest_sha256, "n_fit": len(grams), "time_nodes": steps,
        "weights": {"rule": "w_j = dt_j / sum(dt), dt = the step the reference sampler really took",
                    "min": float(w.min()), "max": float(w.max())},
        "eigenvalues": evals.tolist(),
        "explained_energy": {str(k): float(explained[k - 1]) if k else 0.0 for k in ranks},
        "orthonormality_error": {str(k): float(np.abs(q.T @ q - np.eye(k)).max()) for k, q in whitened.items()},
        "anchor_max_abs": {str(k): float(np.abs(result[f"basis_K{k}"][0]).max()) for k in ranks if k},
        "centering": "none (uncentred weighted temporal PCA of the velocity residual)"}
    atomic_write_json(out_dir / "basis_summary.json", summary)
    print(f"[fit] {len(grams)} trajectories, {steps} time nodes -> {path}", flush=True)
    print("[fit] explained energy: " + ", ".join(f"K={k}: {summary['explained_energy'][str(k)]:.6f}"
                                                 for k in ranks if k), flush=True)
    print(f"[fit] sha256 {summary['basis_sha256']}\n"
          f"      next: python interval_design.py paths.basis_dir={out_dir}\n"
          f"      to distil with this basis: paths.basis={path} basis_sha256={summary['basis_sha256']}\n"
          "      (the interval design and the teacher targets must be built from the same basis)", flush=True)


# ====================================================================== entry
@hydra.main(version_base=None, config_path="configs", config_name="basis_extraction")
def main(cfg: DictConfig) -> None:
    if cfg.step not in STEPS:
        raise SystemExit(f"step must be one of {', '.join(STEPS)}")
    cfg = freeze(cfg)
    out_dir = Path(cfg.paths.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cfg.step in ("manifest", "all"):
        build_manifest(cfg, out_dir)
    complete = True
    if cfg.step in ("collect", "all"):
        complete = collect(cfg, out_dir)
    if cfg.step == "fit" or (cfg.step == "all" and complete):
        fit(cfg, out_dir)
    elif cfg.step == "all":
        print("[fit] skipped: run step=fit once every worker has finished", flush=True)


if __name__ == "__main__":
    main()
