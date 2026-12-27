"""Extraction of the global temporal basis from trajectories of the teacher.

    python basis_extraction.py                                    # the three steps
    python basis_extraction.py step=collect collect.num_workers=2 collect.worker=1 collect.device=cuda:1

Along a trajectory of the teacher the velocity is v(t) = v(1) + R(t).  The basis consists of the time functions
phi_1..phi_K, the same for all prompts and noises, that represent R best in the time-weighted least-squares sense:

    manifest   draws prompts from the caption table, each with its own start noise
    collect    samples the teacher and keeps the T x T Gram matrix R R^T of every trajectory, and three more Gram
               matrices from which interval_design.py chooses the intervals of the equation loss
    fit        sums the Gram matrices and takes the leading eigenvectors, with the length of the Euler step from
               t_j, divided by the total time, as the weight W_jj:

                   W^1/2 (sum_i R_i R_i^T) W^1/2 = U diag(lambda) U^T          Phi = W^-1/2 U[:, :K]

               so that Phi^T W Phi = I and phi_k(1) = 0.  Nothing is centred.

The interval design and the teacher targets belong to one basis; the trainer compares its SHA-256.
"""
import json
import random
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from models.backbones import build_backbone
from models.teacher import collect
from utils.config import freeze
from utils.io import sha_file, write_json, write_text
from utils.prompts import noise_seed, prompt_group, read_prompts, sample_id

SAVED_RANKS = (4, 8)             # the student uses 4 functions, the teacher targets 8


# ---------------------------------------------------------------------- manifest
def draw_prompts(rows, tag, seed, count):
    """Records of ``count`` different prompts; a prompt that is in several rows is drawn as its first row."""
    groups = {}
    for index, prompt in rows:
        groups.setdefault(prompt_group(prompt), (index, prompt))
    if len(groups) < count:
        raise SystemExit(f"sampling.fit_count={count}, but the table has {len(groups)} different prompts")
    keys = sorted(groups)                                    # independent of the order of the table
    random.Random(f"{tag}|manifest|{seed}").shuffle(keys)
    return [{"sample_id": sample_id(index), "row_index": index, "prompt": prompt,
             "latent_seed": noise_seed(tag, seed, sample_id(index))}
            for index, prompt in (groups[key] for key in keys[:count])]


def settings(cfg):
    """What the results in the output folder depend on."""
    backbone = {k: v for k, v in OmegaConf.to_container(cfg.backbone).items() if k != "lora_targets"}
    return {"backbone": backbone, "prompts": OmegaConf.to_container(cfg.prompts),
            "prompts_sha256": sha_file(cfg.paths.prompts), "fit_count": cfg.sampling.fit_count,
            "shard_size": cfg.collect.shard_size, "compile": cfg.collect.compile}


def write_manifest(cfg, out_dir):
    records = draw_prompts(read_prompts(cfg.paths.prompts, cfg.prompts), cfg.backbone.sample_tag,
                           cfg.backbone.sample_seed, cfg.sampling.fit_count)
    write_text(out_dir / "manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    # teacher_corpus.py keeps these prompts out of its validation split (paths.reserved_rows)
    write_json(out_dir / "reserved_rows.json", {"fit": [r["row_index"] for r in records]})
    print(f"[manifest] {len(records)} prompts in {out_dir / 'manifest.jsonl'}", flush=True)


def shards(cfg, out_dir):
    """[(file, its records)]"""
    path, size = out_dir / "manifest.jsonl", cfg.collect.shard_size
    if not path.is_file():
        raise SystemExit(f"no manifest in {out_dir}; run step=manifest first")
    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    return [(out_dir / "shards" / f"shard_{i // size:05d}.npz", records[i:i + size])
            for i in range(0, len(records), size)]


# ---------------------------------------------------------------------- collect
def gram_matrices(velocities, states, tau):
    """What is kept of a trajectory: the Gram matrices of three sets of vectors, in fp64.

    R_j = v_j - v_0 for the basis, the velocities V, and Y for the interval design: Y_0 = v_0 and the mean velocities
    Y_j = (x_0 - x_j) / (tau_0 - tau_j) from the noise to every state of the sampler."""
    V, X = (x.flatten(1).double().cpu().numpy() for x in (velocities, states))
    R = V - V[0]
    Y = np.concatenate([V[:1], (X[0] - X[1:]) / (tau[0] - tau[1:])[:, None]])
    return {"grams": R @ R.T, "velocity_gram": V @ V.T, "state_gram": Y @ Y.T, "cross_gram": V @ Y.T}


def collect_grams(cfg, out_dir):
    backbone = build_backbone(cfg)
    grid = backbone.time_grid()

    def save(path, records, trajectories):
        grams = [gram_matrices(*trajectory, grid.tau) for trajectory in trajectories]
        np.savez(path, sample_ids=[r["sample_id"] for r in records], latent_dim=np.prod(backbone.latent_shape),
                 **{name: np.stack([g[name] for g in grams]) for name in grams[0]}, **grid.arrays())
    return collect(cfg, backbone, shards(cfg, out_dir), save)


# ---------------------------------------------------------------------- fit
def fit_basis(gram, dt):
    """``gram``: sum of the R R^T, [T, T].  -> the arrays of the basis file"""
    weights = dt / dt.sum()
    s = np.sqrt(weights)
    weighted = s[:, None] * gram * s
    values, vectors = np.linalg.eigh(0.5 * (weighted + weighted.T))
    values, vectors = values[::-1], vectors[:, ::-1]
    largest = vectors[np.abs(vectors).argmax(0), np.arange(len(dt))]
    vectors = vectors * np.where(largest < 0, -1.0, 1.0)     # the entry of largest magnitude is positive
    return {"eigenvalues": values, "eigenvectors": vectors, "weights": weights, "gram_unweighted": gram,
            **{f"basis_K{k}": vectors[:, :k] / s[:, None] for k in SAVED_RANKS}}


def fit(cfg, out_dir):
    grams, grid = [], None
    for path, records in shards(cfg, out_dir):
        with np.load(path) as shard:
            if shard["sample_ids"].tolist() != [r["sample_id"] for r in records]:
                raise SystemExit(f"{path} holds other samples than the manifest")
            grams.extend(shard["grams"])
            grid = {name: shard[name] for name in ("t_vel", "t_states", "dt_actual")}
    basis, path = fit_basis(np.sum(grams, axis=0), grid["dt_actual"]), out_dir / "pca_basis.npz"
    np.savez(path, n_fit=len(grams), **grid, **basis)
    explained = np.cumsum(basis["eigenvalues"]) / basis["eigenvalues"].sum()
    print(f"[fit] {len(grams)} trajectories; explained energy of R: "
          + ", ".join(f"{explained[k - 1]:.4%} with {k} functions" for k in (1, 2, 3, 4, 8)) + "\n"
          f"[fit] next: python interval_design.py paths.basis_dir={out_dir}\n"
          f"[fit] to train with this basis: paths.basis={path} basis_sha256={sha_file(path)}", flush=True)


# ---------------------------------------------------------------------- entry
@hydra.main(version_base=None, config_path="configs", config_name="basis_extraction")
def main(cfg):
    if cfg.step not in ("manifest", "collect", "fit", "all"):
        raise SystemExit("step must be manifest, collect, fit or all")
    cfg = freeze(cfg)
    out_dir = Path(cfg.paths.out_dir)
    known, found = out_dir / "settings.json", settings(cfg)
    if not known.is_file():
        write_json(known, found)
    elif json.loads(known.read_text()) != found:
        raise SystemExit(f"{out_dir} holds results of other settings (settings.json); choose another paths.out_dir")
    if cfg.step in ("manifest", "all"):
        write_manifest(cfg, out_dir)
    complete = collect_grams(cfg, out_dir) if cfg.step in ("collect", "all") else True
    if cfg.step == "fit" or cfg.step == "all" and complete:
        fit(cfg, out_dir)


if __name__ == "__main__":
    main()
