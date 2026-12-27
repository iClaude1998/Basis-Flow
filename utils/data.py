"""The training samples, what the student learns from them, and which samples an update uses.

A sample is a prompt with its own start noise: a row of the corpus manifest, addressed by its position there (uid).  The
teacher's trajectory from that noise is summarised in a record of three tensors:

    v0       the guided velocity at the noise                                             bf16
    a_k8     the coefficients of v - v0 on eight functions of the temporal basis          fp32, [8, *latent]
    x_end    the endpoint                                                                 bf16

``corpus.mode`` says where records come from: they are stored (offline), or the teacher computes one when its sample
is drawn (online).
"""
import functools
import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from utils.io import retry
from utils.prompts import hash_ranked
from utils.rng import counter_rng

SHARD_SIZE = 128
RECORD = ("v0", "a_k8", "x_end")
# Streams of counter_rng.  These numbers address the data of every update: never change them.
ANCHOR_ORDER, SAMPLE_ORDER, GAN_SAMPLE, GAN_ANCHOR, GAN_AUGMENTATION = 1, 2, 11, 12, 13
WARMUP, JOINT = 0, 1
AUGMENTATION_OF = {"real": 0, "fake": 1, "generator": 2}
# Seeds the choice of the evaluation samples; historical, and kept so that evaluations stay comparable.
EVALUATION_TAG = "BASISFLOW_FOUR_STEP_MULTIANCHOR_ENDPOINT_ISG_TEACHER_VFM_ADV_30K_V1_SCRATCH"


# ---------------------------------------------------------------------- samples and records
def shard_path(corpus_dir, index):
    return Path(corpus_dir) / "shards" / f"shard_{index:06d}.safetensors"


class Corpus:
    """The samples of ``teacher_corpus.py`` by uid; ``train`` and ``val`` list the uids of the two splits."""

    def __init__(self, folder, basis_sha256, excluded_uids=None):
        self.folder = Path(folder)
        if json.loads((self.folder / "manifest_stats.json").read_text())["frozen_basis_sha256"] != basis_sha256:
            raise ValueError(f"the teacher targets of {folder} belong to another temporal basis")
        excluded = set(json.loads(Path(excluded_uids).read_text())) if excluded_uids else set()
        self.ids, self.prompts, self.seeds, self.train, self.val = [], [], [], [], []
        with open(self.folder / "manifest.jsonl", encoding="utf-8") as f:
            for uid, line in enumerate(f):
                row = json.loads(line)
                self.ids.append(row["sample_id"])
                self.prompts.append(row["prompt"])
                self.seeds.append(row["latent_seed"])
                if uid not in excluded:
                    (self.train if row["head_split"] == "train" else self.val).append(uid)

    def read(self, uid):
        """The stored record of a sample."""
        def load():
            with safe_open(shard_path(self.folder, uid // SHARD_SIZE), framework="pt") as f:
                return {name: f.get_tensor(f"{self.ids[uid]}/{name}") for name in RECORD}
        return retry(load)


class TrajectoryEncoder:
    """Teacher trajectory -> record.  The coefficients are the weighted least-squares fit a = Phi^T W (V - v0)."""

    def __init__(self, basis_path, grid):
        with np.load(basis_path) as basis:
            if not np.array_equal(basis["dt_actual"], grid.dt):
                raise ValueError("the basis was extracted from a teacher with another time grid")
            self.projector = basis["basis_K8"].T * basis["weights"]                     # [8, T]

    def __call__(self, velocities, states):
        """velocities [T, *latent] and states [T + 1, *latent] of ``Teacher.trajectory``"""
        if not (velocities.isfinite().all() and states[-1].isfinite().all()):
            raise RuntimeError("the teacher's trajectory is not finite")
        v = velocities.flatten(1).double().cpu().numpy()
        a = torch.from_numpy(self.projector @ (v - v[0])).float()
        return {"v0": velocities[0].cpu().contiguous(), "a_k8": a.unflatten(1, velocities.shape[1:]),
                "x_end": states[-1].cpu().contiguous()}


class TrainingData:
    """Batches of samples with the teacher's side of the losses."""

    def __init__(self, corpus, read, noise, basis_path, design):
        """``read``: uid -> record; ``noise``: seed -> start noise; ``design``: loss.multi_interval.IntervalDesign"""
        self.corpus, self.read, self.noise = corpus, read, noise
        with np.load(basis_path) as basis:
            phi, dt = basis["basis_K8"], basis["dt_actual"]
        # means of the functions (1, phi_1..phi_8) over the three intervals (r_j, 1), as in the teacher's Euler steps
        rows = np.stack([np.concatenate([[1.0], (dt[:j, None] * phi[:j]).sum(0) / dt[:j].sum()]) for j in design.nodes])
        self.rows = torch.tensor(rows, dtype=torch.float32)
        if not torch.allclose(self.rows[:, :5], design.M[1:4].cpu(), atol=1e-6):
            raise ValueError("the interval design was made for another temporal basis")

    def batch(self, uids):
        """-> prompts, noise x1 in bf16, the teacher's side y [n, 5, D] of the equations, endpoints x_end in fp32"""
        records = [self.read(u) for u in uids]
        v0, a, x_end = (torch.stack([r[name] for r in records]).float() for name in RECORD)
        x1 = torch.stack([self.noise(self.corpus.seeds[u]) for u in uids])
        means = torch.einsum("jk,nkd->njd", self.rows, torch.cat([v0[:, None], a], 1).flatten(2))
        y = torch.cat([v0.flatten(1)[:, None], means, (x1.float() - x_end).flatten(1)[:, None]], 1)
        return {"prompts": [self.corpus.prompts[u] for u in uids], "x1": x1, "y": y, "x_end": x_end}


# ---------------------------------------------------------------------- which samples
class SampleStream:
    """All training samples in a new random order every epoch, as one endless stream that is read by position."""

    def __init__(self, uids, seed):
        self.uids = uids
        self.order = functools.lru_cache(2)(
            lambda epoch: np.random.default_rng([seed, epoch]).permutation(len(uids)))

    def take(self, position, count):
        places = (divmod(p, len(self.uids)) for p in range(position, position + count))
        return [self.uids[self.order(epoch)[i]] for epoch, i in places]


def micro_batches(seed, nfe, rank, n, count, parts):
    """[(anchor, positions)]: which of a rank's ``count`` samples each micro-batch of update n takes, and the anchor it
    trains.  4 NFE: one micro-batch per anchor, both in random order.  1 NFE: the noise is the only anchor."""
    size = count // parts
    if nfe == 1:
        return [(0, list(range(m * size, (m + 1) * size))) for m in range(parts)]
    anchors = counter_rng(seed, ANCHOR_ORDER, rank, n).permutation(parts).tolist()
    positions = counter_rng(seed, SAMPLE_ORDER, rank, n).permutation(count).tolist()
    return [(anchor, sorted(positions[m * size:(m + 1) * size])) for m, anchor in enumerate(anchors)]


# An adversarial forward is addressed by ``draw``: (WARMUP, discriminator update, 0) or (JOINT, student update n, i),
# where i counts the discriminator updates that precede update n and then the student's own adversarial micro-batch.
def gan_anchor(seed, nfe, draw):
    """Position of the sampling anchor; the same on all ranks."""
    return 0 if nfe == 1 else int(counter_rng(seed, GAN_ANCHOR, *draw).integers(4))


def gan_uid(seed, uids, draw, rank):
    return uids[counter_rng(seed, GAN_SAMPLE, *draw, rank).integers(len(uids))]


def augmentation_seed(seed, draw, rank, image):
    return int(counter_rng(seed, GAN_AUGMENTATION, *draw, rank, AUGMENTATION_OF[image]).integers(1, 2 ** 62))


def evaluation_uids(corpus, seed, count=64):
    """The fixed samples of the evaluations during training: {split: uids}"""
    return {split: hash_ranked(uids, f"{EVALUATION_TAG}|eval_{split}", seed)[:count]
            for split, uids in (("val", corpus.val), ("train", corpus.train))}
