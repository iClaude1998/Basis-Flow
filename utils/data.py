"""Teacher targets of the training samples and deterministic batch assignment.

A training sample is one prompt with one noise seed (a row of the corpus manifest).  What the student is
supervised with is a summary of the teacher's trajectory from that noise: its guided initial velocity
``v0``, its K = 8 temporal-basis coefficients ``a_k8`` and its endpoint latent ``x_end``.  The noise
``x1`` is never stored: it is regenerated from ``latent_seed`` with the collector's rule, which belongs
to the backbone (``Backbone.noise``).

The summary comes from one of two interchangeable sources (``corpus.mode``):

  offline   CorpusReader   reads it from the safetensors shards written by ``teacher_corpus.py``
  online    OnlineReader   runs the frozen teacher for the sample when it is asked for; nothing on disk

Both go through the same ``TrajectoryEncoder``, so a sample has the same targets in either mode.

  CorpusIndex        manifest.jsonl -> uid-indexed arrays (seed, split, prompt)
  TrajectoryEncoder  teacher trajectory -> (v0, a_k8, x_end)
  IntervalTargets    the five targets of the multi-interval equation loss
  PairedSequence     deterministic, resumable stream over the training samples
  anchor_plan        which anchor every micro-batch of a four-anchor update trains
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from utils.basis import sample_intermediate_time
from utils.io import atomic_write_text, sha_file
from utils.prompts import sample_id
from utils.rng import counter_rng, counter_torch_generator
from utils.schedule import N_SEGMENTS, SEGMENTS

SHARD_SIZE = 128
K_STORE = 8                      # basis coefficients stored per sample (the student predicts the first 4)
READ_RETRIES = 5

# batch algebra of a four-anchor update, per rank: 4 micro-batches of 3 paired + 1 guidance sample
PER_RANK_PAIRED, PER_RANK_ISG = 12, 4
MICRO_PAIRED, MICRO_ISG = 3, 1
ISG_TIME_DRAWS = 64              # deterministic rejection pool for the intermediate time s

# counter-stream ids (never renumber: they address the data assignment of every update)
STREAMS = {"anchor_perm": 1, "paired_pos_perm": 2, "isg_s": 3, "isg_uid": 4, "isg_noise": 5}
GAN_STREAMS = {"gan_uid": 11, "gan_anchor": 12, "diffaug": 13}
GAN_PHASE = {"warmup": 0, "joint": 1}
GAN_ROLE = {"d_real": 0, "d_fake": 1, "g_fake": 2}

N_EVAL_VAL, N_EVAL_TRAIN, N_EVAL_NEWNOISE, N_EVAL_VAL_FULL = 64, 64, 64, 256
EVAL_SETS_TAG = "BASISFLOW_FOUR_STEP_MULTIANCHOR_ENDPOINT_ISG_TEACHER_VFM_ADV_30K_V1_SCRATCH"


# ------------------------------------------------------------------ index
class CorpusIndex:
    def __init__(self, corpus_dir, basis_sha256, cache_dir, excluded_uids=None, log=print):
        t0 = time.time()
        corpus_dir = Path(corpus_dir)
        stats = json.load(open(corpus_dir / "manifest_stats.json"))
        assert stats["frozen_basis_sha256"] == basis_sha256, stats["frozen_basis_sha256"]
        n = int(stats["tsv_valid_rows"])
        cache_npz, cache_txt = Path(cache_dir) / "corpus_index.npz", Path(cache_dir) / "corpus_index_text.json"
        cached = None
        if cache_npz.exists() and cache_txt.exists():
            z = np.load(cache_npz, allow_pickle=False)
            tx = json.load(open(cache_txt, encoding="utf-8"))
            if (str(z["manifest_sha256"]) == stats["manifest_sha256"] and "row_index" in z.files
                    and tx["manifest_sha256"] == stats["manifest_sha256"] and int(z["n"]) == n):
                cached = (z, tx)
        if cached is not None:
            z, tx = cached
            self.latent_seed = z["latent_seed"].astype(np.int64)
            self.row_index = z["row_index"].astype(np.int64)
            self.split = z["split"].astype(np.int8)
            self.prompt = tx["prompt"]
            self.group = tx["group"]
            assert len(self.prompt) == n and len(self.group) == n
        else:
            self.latent_seed = np.zeros(n, dtype=np.int64)
            self.row_index = np.zeros(n, dtype=np.int64)            # caption-table row; names the sample
            self.split = np.zeros(n, dtype=np.int8)                 # 0 train, 1 val
            self.prompt = [None] * n
            self.group = [None] * n
            with open(corpus_dir / "manifest.jsonl", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    d = json.loads(line)
                    assert d["uid"] == i and d["sample_id"] == sample_id(d["row_index"]), (i, d["uid"], d["sample_id"])
                    self.latent_seed[i] = int(d["latent_seed"])
                    self.row_index[i] = int(d["row_index"])
                    self.split[i] = 0 if d["head_split"] == "train" else 1
                    self.prompt[i] = d["prompt"]
                    self.group[i] = d["prompt_norm_sha256"]
                assert i + 1 == n, (i + 1, n)
            try:        # best-effort cache; the manifest stays the source of truth
                Path(cache_dir).mkdir(parents=True, exist_ok=True)
                tmp = cache_npz.with_name(f".corpus_index.{os.getpid()}.tmp.npz")
                np.savez(tmp, latent_seed=self.latent_seed, row_index=self.row_index, split=self.split,
                         n=np.int64(n), manifest_sha256=np.array(stats["manifest_sha256"]))
                tmp.replace(cache_npz)
                atomic_write_text(cache_txt, json.dumps({"manifest_sha256": stats["manifest_sha256"],
                                                         "prompt": self.prompt, "group": self.group},
                                                        ensure_ascii=False))
            except OSError:
                pass
        self.n = n
        self.train_uids = np.nonzero(self.split == 0)[0].astype(np.int64)
        self.val_uids = np.nonzero(self.split == 1)[0].astype(np.int64)
        assert len(self.val_uids) == stats["head_split"]["val_rows"]
        assert len(self.train_uids) + len(self.val_uids) == n
        vg = {self.group[u] for u in self.val_uids}
        tg = {self.group[u] for u in self.train_uids}
        assert not (vg & tg), "val prompt groups leak into train"
        assert len(vg) == stats["head_split"]["val_groups"]
        self.n_groups = len(vg | tg)
        assert self.n_groups == stats["distinct_normalized_prompts"]
        self.n_shards = (n + SHARD_SIZE - 1) // SHARD_SIZE
        assert self.n_shards == stats["num_shards"], (self.n_shards, stats["num_shards"])
        self.manifest_sha256 = stats["manifest_sha256"]
        self.excluded_uids = []
        if excluded_uids is not None:
            self.excluded_uids = sorted(set(int(u) for u in json.loads(Path(excluded_uids).read_text())))
            assert all(0 <= u < self.n for u in self.excluded_uids), "exclusion UID outside the corpus"
            omitted = np.asarray(self.excluded_uids, dtype=np.int64)
            self.train_uids = self.train_uids[~np.isin(self.train_uids, omitted)]
            self.val_uids = self.val_uids[~np.isin(self.val_uids, omitted)]
            assert len(self.train_uids) + len(self.val_uids) == self.n - len(omitted)
        self.selection_sha256 = hashlib.sha256(self.train_uids.tobytes() + self.val_uids.tobytes()).hexdigest()
        log(f"[index] {n:,} rows, train {len(self.train_uids):,} / val {len(self.val_uids):,}, "
            f"{self.n_groups:,} prompt groups, {self.n_shards} shards ({time.time()-t0:.1f}s)")


# ------------------------------------------------------------------ teacher trajectory -> stored record
class TrajectoryEncoder:
    """Summarise one teacher trajectory as the three tensors a training sample needs.

        v0     [*latent]     bf16   guided velocity at the noise end
        a_k8   [8, *latent]  fp32   a = Phi_K8^T W (V - v0): weighted least-squares coefficients of the
                                    velocity residual under the frozen basis (exact, since Phi^T W Phi = I;
                                    the first K rows are the solution for any K < 8)
        x_end  [*latent]     bf16   the teacher's endpoint state

    Used by the offline collector and by the online reader, so both produce the same record."""

    def __init__(self, basis_path, grid=None):
        z = np.load(basis_path, allow_pickle=False)
        w, dt = z["weights"].astype(np.float64), z["dt_actual"].astype(np.float64)
        if not np.array_equal(w, np.abs(dt) / np.abs(dt).sum()):
            raise ValueError("basis file: weights != |dt| / sum |dt|")
        if grid is not None and not np.array_equal(grid.dt_actual, dt):
            raise ValueError("the teacher's time grid differs from the basis file: the basis was extracted "
                             "from another teacher configuration")
        self.projector = z["basis_K8"].astype(np.float64).T * w[None, :]         # [8, T] fp64

    def __call__(self, velocities, states):
        """velocities [T, *latent], states [T+1, *latent] (``Teacher.trajectory``) -> record on CPU."""
        if not bool(torch.isfinite(velocities.float()).all()) or not bool(torch.isfinite(states[-1].float()).all()):
            raise RuntimeError("non-finite teacher trajectory")
        v = velocities.float().reshape(velocities.shape[0], -1).cpu().numpy().astype(np.float64)
        a = self.projector @ (v - v[0][None, :])                                  # [8, D] fp64
        return {"v0": velocities[0].contiguous().cpu(),
                "a_k8": torch.from_numpy(np.ascontiguousarray(
                    a.astype(np.float32).reshape(K_STORE, *velocities.shape[1:]))),
                "x_end": states[-1].contiguous().cpu()}


# ------------------------------------------------------------------ readers
class OnlineReader:
    """Online mode: the record of a sample is computed by the frozen teacher when it is first asked for.

    Each new sample costs one full teacher trajectory.  Records are a pure function of the sample, so a
    resumed run sees the same targets; a bounded cache avoids repeating a trajectory, and the fixed
    evaluation samples can be pinned so they are computed once per process.

    Same interface as ``CorpusReader``."""

    def __init__(self, backbone, index, encoder, cache_size=256):
        self.backbone, self.index, self.encoder = backbone, index, encoder
        self.noise = backbone.noise
        self.latent_shape = tuple(backbone.latent_shape)
        self.teacher = self.text = None
        self.cache_size = int(cache_size)
        self._cache = collections.OrderedDict()
        self._pinned, self._pin = {}, set()
        self.computed = 0

    def attach(self, teacher, text):
        """The frozen teacher and the backbone's text encoder of this process (built after the reader)."""
        self.teacher, self.text = teacher, text

    def pin(self, uids):
        self._pin.update(int(u) for u in uids)

    def read(self, uid, keys=("v0", "a_k8", "x_end")):
        uid = int(uid)
        record = self._pinned.get(uid)
        if record is None:
            record = self._cache.get(uid)
        if record is None:
            velocities, states = self.teacher.rollout(self.text, self.index.prompt[uid], self.index.latent_seed[uid])
            record = self.encoder(velocities, states)
            self.computed += 1
            if uid in self._pin:
                self._pinned[uid] = record
            elif self.cache_size > 0:
                self._cache[uid] = record
                while len(self._cache) > self.cache_size:
                    self._cache.popitem(last=False)
        elif uid in self._cache:
            self._cache.move_to_end(uid)
        return {k: record[k] for k in keys}

    def grid(self, sidx=0):
        grid = self.backbone.time_grid()
        return grid.t_vel, grid.dt_actual


class CorpusReader:
    """Offline mode: bounded LRU of open shard handles; reads exactly the tensors asked for.

    ``noise(seed)`` regenerates a sample's start noise the way the backbone's collector drew it."""

    def __init__(self, corpus_dir, backbone, index, max_handles=64):
        self.shards = Path(corpus_dir) / "shards"
        self.noise = backbone.noise
        self.latent_shape = tuple(backbone.latent_shape)
        self.row_index = index.row_index
        self.max_handles = max_handles
        self._h = collections.OrderedDict()
        self.lock = threading.Lock()

    def _handle(self, sidx):
        with self.lock:
            h = self._h.get(sidx)
            if h is not None:
                self._h.move_to_end(sidx)
                return h
            h = safe_open(str(self.shards / f"shard_{sidx:06d}.safetensors"), framework="pt")
            self._h[sidx] = h
            while len(self._h) > self.max_handles:
                self._h.popitem(last=False)
            return h

    def _drop(self, sidx):
        with self.lock:
            self._h.pop(sidx, None)

    def read(self, uid, keys=("v0", "a_k8", "x_end")):
        sidx, sid = int(uid) // SHARD_SIZE, sample_id(int(self.row_index[int(uid)]))
        for attempt in range(READ_RETRIES):
            try:
                h = self._handle(sidx)
                return {k: h.get_tensor(f"{sid}/{k}") for k in keys}
            except Exception:                       # network-filesystem hiccup or a garbled header: reopen
                self._drop(sidx)
                if attempt == READ_RETRIES - 1:
                    raise
                time.sleep(2.0 * (attempt + 1))

    def grid(self, sidx=0):
        h = self._handle(sidx)
        return h.get_tensor("grid/t_vel").numpy(), h.get_tensor("grid/dt_actual").numpy()


# ------------------------------------------------------------------ targets
class IntervalTargets:
    """Targets of the five equations for one teacher trajectory.

    The three interval mean velocities are read from the stored K = 8 representation under the
    piecewise-constant hold of the teacher grid:

        y_j = v0 + sum_{k<=8} Bbar_k(j) a_k,   Bbar_k(j) = sum_{m<j} dt_m phi_k[m] / sum_{m<j} dt_m

    The first five columns of these rows equal rows 1..3 of the student's K = 4 read-out matrix
    (asserted).  y_0 is the stored initial velocity and y_4 the stored true endpoint displacement."""

    def __init__(self, op, basis_path, basis_sha256, reader=None):
        z = np.load(basis_path, allow_pickle=False)
        assert sha_file(basis_path) == basis_sha256
        P8 = z["basis_K8"].astype(np.float64)
        dt = z["dt_actual"].astype(np.float64)
        assert np.array_equal(z["basis_K4"], P8[:, :4]), "K4 basis is not the nested prefix of K8"
        assert np.abs(P8[0]).max() == 0.0, "basis not anchored at node 0"
        w = np.abs(dt) / np.abs(dt).sum()
        assert np.abs(P8.T @ (P8 * w[:, None]) - np.eye(8)).max() < 1e-12, "basis_K8 not W-orthonormal"
        if reader is not None:
            tv, dtc = reader.grid(0)
            assert np.array_equal(dtc, dt) and np.array_equal(tv, z["t_vel"]), "corpus grid != basis grid"
        rows = []
        for j, r in zip(op.nodes, op.r):
            den = dt[:j].sum()
            assert abs((1.0 - r) - den) < 1e-12, (j, r, den)
            rows.append(np.concatenate([[1.0], (dt[:j, None] * P8[:j]).sum(0) / den]))
        self.R8 = np.stack(rows)                                            # [3, 9] fp64
        M = op.M64.numpy()
        assert np.abs(self.R8[:, :5] - M[1:4]).max() < 1e-12, "K8 read-out rows disagree with the design"
        self.R8_t = torch.tensor(self.R8, dtype=torch.float32)

    def targets(self, x1_f32, v0, a_k8, x_end):
        """x1 [n,D] fp32, v0 [n,D], a_k8 [n,8,D], x_end [n,D] -> y [n,5,D] fp32."""
        v0 = v0.float()
        a = a_k8.float()
        xe = x_end.float()
        va = torch.cat([v0[:, None], a], dim=1)                             # [n,9,D]
        y13 = torch.einsum("jk,nkd->njd", self.R8_t.to(va.device), va)        # [n,3,D]
        return torch.cat([v0[:, None], y13, (x1_f32 - xe)[:, None]], dim=1)   # [n,5,D]


def assemble_paired(index, reader, targets, uids):
    """x1 (bf16), the five targets y, the stored teacher endpoint, prompts, uids."""
    n = len(uids)
    x1 = torch.stack([reader.noise(index.latent_seed[u]) for u in uids])               # [n,*latent] bf16
    recs = [reader.read(u) for u in uids]
    v0 = torch.stack([r["v0"].reshape(-1) for r in recs])
    a = torch.stack([r["a_k8"].reshape(K_STORE, -1) for r in recs])
    xe = torch.stack([r["x_end"].reshape(-1) for r in recs])                            # bf16 [n,D]
    y = targets.targets(x1.reshape(n, -1).float(), v0, a, xe)
    return {"x1": x1, "y": y, "x_end": xe.float(), "prompts": [index.prompt[int(u)] for u in uids],
            "uids": np.asarray(uids, dtype=np.int64)}


# ------------------------------------------------------------------ paired stream
class PairedSequence:
    """Concatenation of per-epoch permutations of the training UIDs (epoch e: default_rng([seed, e])).

    Addressed by absolute stream position, so the cursor is a pure function of the update index; epoch
    tails are not dropped (a batch may straddle two epochs)."""

    def __init__(self, train_uids, seed):
        self.uids = np.asarray(train_uids, dtype=np.int64)
        self.N = len(self.uids)
        self.seed = int(seed)
        self._perm = {}

    def perm(self, epoch):
        p = self._perm.get(epoch)
        if p is None:
            p = np.random.default_rng([self.seed, int(epoch)]).permutation(self.N)
            self._perm = {k: v for k, v in self._perm.items() if k >= epoch - 1}
            self._perm[epoch] = p
        return p

    def take(self, start, count):
        positions = np.arange(start, start + count, dtype=np.int64)
        epochs, offsets = positions // self.N, positions % self.N
        out = np.empty(count, dtype=np.int64)
        for epoch in np.unique(epochs):
            mask = epochs == epoch
            out[mask] = self.uids[self.perm(int(epoch))[offsets[mask]]]
        return out

    def state(self):
        return {"seed": self.seed, "B": 1, "N": self.N,
                "uids_sha256": hashlib.sha256(self.uids.tobytes()).hexdigest()}

    def check_state(self, s):
        assert s == self.state(), "paired stream mismatch"


# ------------------------------------------------------------------ four-anchor assignment
def anchor_plan(run_seed, n_train, rank: int, step: int):
    """Assignment of one four-anchor update on one rank.

    -> {"anchor_order": [a_0..a_3]            anchor trained by micro-batch m
        "paired_groups": [[3 positions] x 4]  which of the rank's 12 paired slots go to that micro-batch
        "isg": [4 descriptors]}               one guidance sample per micro-batch, at the same anchor

    Both permutations are counter-based (seed, stream, rank, step): a data position never stays bound to
    one anchor, and a resume reproduces the assignment without stored generator state."""
    a_order = counter_rng(run_seed, STREAMS["anchor_perm"], rank, step).permutation(N_SEGMENTS).tolist()
    pos = counter_rng(run_seed, STREAMS["paired_pos_perm"], rank, step).permutation(PER_RANK_PAIRED).tolist()
    groups = [sorted(pos[m * MICRO_PAIRED:(m + 1) * MICRO_PAIRED]) for m in range(N_SEGMENTS)]
    g_s = counter_rng(run_seed, STREAMS["isg_s"], rank, step).random(size=(PER_RANK_ISG, ISG_TIME_DRAWS))
    g_u = counter_rng(run_seed, STREAMS["isg_uid"], rank, step).integers(0, n_train, size=PER_RANK_ISG).tolist()
    isg = []
    for m in range(PER_RANK_ISG):
        j = int(a_order[m])
        t, r = SEGMENTS[j]
        isg.append({"m": m, "anchor": j, "t": float(t), "r": float(r),
                    "s": sample_intermediate_time(t, r, g_s[m]), "train_index": int(g_u[m])})
    return {"anchor_order": [int(a) for a in a_order], "paired_groups": groups, "isg": isg}


def isg_noise(run_seed, rank, step, m, latent_shape):
    """Fresh Gaussian start noise of guidance sample m."""
    gen = counter_torch_generator(run_seed, STREAMS["isg_noise"], rank, step, m)
    return torch.randn((1, *latent_shape), generator=gen)[0]


# ------------------------------------------------------------------ adversarial sampling
# Separate counter streams, so the supervised batches stay identical with or without the adversarial term.
def gan_anchor(gan_seed, nfe, phase, step, sub):
    """Anchor of one adversarial sample; no rank in the key, so all ranks agree."""
    if nfe == 1:
        return 0
    return int(counter_rng(gan_seed, GAN_STREAMS["gan_anchor"], GAN_PHASE[phase], step, sub)
               .integers(0, N_SEGMENTS))


def gan_uids(gan_seed, train_uids, phase, step, sub, rank, B):
    idx = counter_rng(gan_seed, GAN_STREAMS["gan_uid"], GAN_PHASE[phase], step, sub, rank) \
        .integers(0, len(train_uids), size=B)
    return [int(train_uids[i]) for i in idx]


def diffaug_seed(gan_seed, phase, step, sub, rank, role):
    return int(counter_rng(gan_seed, GAN_STREAMS["diffaug"], GAN_PHASE[phase], step, sub, rank,
                           GAN_ROLE[role]).integers(1, 2 ** 62))


def assemble_gan(index, reader, uids):
    """Each UID's own noise x1 (bf16), its stored teacher endpoint latent (fp32) and its prompt."""
    x1 = torch.stack([reader.noise(index.latent_seed[u]) for u in uids])
    xe = torch.stack([reader.read(u, keys=("x_end",))["x_end"].reshape(*reader.latent_shape)
                      for u in uids]).float()
    prompts = [index.prompt[int(u)] for u in uids]
    return {"uids": [int(u) for u in uids], "x1": x1, "x_end": xe, "prompts": prompts}


# ------------------------------------------------------------------ fixed evaluation sets
def load_eval_sets(dest_dir, eval_seed, index=None, latent_shape=None):
    """Fixed validation / training / fresh-noise sets, frozen before the first update.

    If ``<dest_dir>/eval_sets.pt`` does not exist it is created deterministically (hash-ranked UIDs
    within the prompt-group split).  Only rank 0 calls this with an index; the other ranks read the
    file after a barrier."""
    dest = Path(dest_dir) / "eval_sets.pt"
    if not dest.exists():
        if index is None:
            raise RuntimeError("evaluation sets must be frozen with the corpus index before use")
        Path(dest_dir).mkdir(parents=True, exist_ok=True)

        def ranked(uids, group):
            return sorted((int(u) for u in uids), key=lambda u: hashlib.sha256(
                f"{EVAL_SETS_TAG}|{group}|{eval_seed}|{u}".encode()).digest())
        val = ranked(index.val_uids, "eval_val")[:N_EVAL_VAL_FULL]
        tr = ranked(index.train_uids, "eval_train")[:N_EVAL_TRAIN]
        assert len(val) == N_EVAL_VAL_FULL and len(tr) == N_EVAL_TRAIN
        assert not ({index.group[u] for u in val} & {index.group[u] for u in tr})
        generator = torch.Generator().manual_seed(eval_seed + 1)
        ev = {"val_uids": val, "val_light_n": N_EVAL_VAL, "train_uids": tr,
              "newnoise": {"uids": val[:N_EVAL_NEWNOISE],
                           "x1": torch.randn(N_EVAL_NEWNOISE, *latent_shape, generator=generator),
                           "seed": eval_seed + 1},
              "eval_seed": eval_seed, "experiment": EVAL_SETS_TAG,
              "rule": "sha256 rank by experiment/role/seed/UID; original prompt-group split",
              "manifest_sha256": index.manifest_sha256,
              "selection_sha256": index.selection_sha256}
        tmp = dest.with_name(f".eval_sets.{os.getpid()}.tmp")
        torch.save(ev, tmp)
        os.replace(tmp, dest)
    ev = torch.load(dest, map_location="cpu", weights_only=False)
    assert ev["experiment"].endswith("_SCRATCH") and ev["eval_seed"] == eval_seed
    if index is not None:
        assert ev["manifest_sha256"] == index.manifest_sha256, "evaluation sets belong to another corpus"
        assert ev.get("selection_sha256") == index.selection_sha256, "evaluation selection changed"
    return ev
