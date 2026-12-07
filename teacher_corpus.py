"""BasisFlow — the training samples and their teacher targets (the "teacher corpus").

A training sample is a caption-table row with its own start noise.  The student is supervised with a
summary of the teacher's trajectory from that noise — initial velocity ``v0``, temporal-basis
coefficients ``a_k8`` and endpoint ``x_end`` (``utils/data.py``, ``TrajectoryEncoder``).  There are two
ways to provide it, chosen by ``corpus.mode`` of the training run:

  offline   the summaries of ALL samples are computed once and stored (this script, ``step=collect``);
            training only reads them.  One teacher trajectory per caption row up front — days of GPU
            time and about 1.2 MB of disk per sample for SANA — then any number of runs reuse it.

                python teacher_corpus.py                              # manifest + collect
                python main.py task=sana_4step corpus.mode=offline

  online    nothing is stored: the frozen teacher computes the summary of a sample when the training
            loop draws it.  No preparation and no disk, but every paired sample of every update costs a
            teacher trajectory during training.

                python teacher_corpus.py step=manifest                # CPU, seconds
                python main.py task=sana_4step corpus.mode=online

Both modes share the manifest (which samples exist, their noise seeds, the train / validation split) and
the same encoder, so a sample has the same targets either way and a run may switch between them.

Steps
  manifest   one record per valid caption row: prompt, noise seed, train / validation split.  The split
             is by groups of identical prompts; validation groups are hash-ranked and never include a
             prompt listed in ``paths.reserved_rows`` (the basis-fit prompts).
  collect    offline mode only: teacher trajectory -> (v0, a_k8, x_end) for every record, in shards of
             128 samples.  Resumable — a finished shard is never recomputed — and several processes can
             share the work:

                python teacher_corpus.py step=collect collect.num_workers=2 collect.worker=0 collect.device=cuda:0
                python teacher_corpus.py step=collect collect.num_workers=2 collect.worker=1 collect.device=cuda:1

The targets are coefficients under ONE basis: the corpus is bound to ``basis_sha256`` and the trainer
refuses a corpus built on another basis.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import hydra
from omegaconf import DictConfig

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from utils.config import freeze, register_resolvers
from utils.data import SHARD_SIZE
from utils.io import atomic_write_json, sha_file
from utils.prompts import hash_ranked, noise_seed, prompt_group, read_prompts, sample_id, sha256_text

register_resolvers()
STEPS = ("manifest", "collect", "all")


def check_basis(cfg):
    basis = Path(cfg.paths.basis)
    if not basis.is_file():
        raise SystemExit(f"basis file not found: {basis} (paths.basis)")
    if sha_file(basis) != cfg.basis_sha256:
        raise SystemExit(f"{basis} does not have the configured basis_sha256; pass the basis this corpus is for")


# ====================================================================== manifest
def manifest_records(rows, reserved, sample_tag, sample_seed, corpus_tag, split_seed, n_val_groups):
    """-> (records, number of prompt groups).  ``rows``: [(row index, prompt)] of the caption table;
    ``reserved``: {name: [row indices]} of prompts that must stay in the training split."""
    groups, group_of = {}, {}
    for row_index, prompt in rows:
        key = prompt_group(prompt)
        groups.setdefault(key, []).append(row_index)
        group_of[row_index] = key
    missing = [r for part in reserved.values() for r in part if r not in group_of]
    if missing:
        raise SystemExit(f"paths.reserved_rows lists rows that are not valid caption rows, e.g. {missing[:5]}")
    in_set = {name: set(part) for name, part in reserved.items()}
    reserved_groups = {group_of[r] for part in reserved.values() for r in part}
    eligible = sorted(k for k in groups if k not in reserved_groups)
    val_groups = set(hash_ranked(eligible, f"{corpus_tag}|head_val_groups", split_seed)[:n_val_groups])
    if len(val_groups) < n_val_groups:
        raise SystemExit(f"only {len(val_groups)} prompt groups are available for validation, split.val_groups asks for {n_val_groups}")
    records = []
    for uid, (row_index, prompt) in enumerate(rows):
        key = group_of[row_index]
        sid = sample_id(row_index)
        # The last four fields record membership in the reserved sets.  Their names (and the plain
        # json.dumps layout below) are those of the released SANA corpus, whose manifest this
        # reproduces byte for byte.
        records.append({
            "uid": uid, "sample_id": sid, "row_index": row_index, "prompt": prompt,
            "prompt_sha256": sha256_text(prompt), "prompt_norm_sha256": key,
            "duplicate_rows_in_tsv": len(groups[key]),
            "latent_seed": noise_seed(sample_tag, sample_seed, sid),
            "head_split": "val" if key in val_groups else "train",
            "in_audit_full_fit": row_index in in_set.get("fit", ()),
            "in_audit_full_heldout": row_index in in_set.get("heldout", ()),
            "in_audit_confirmatory": row_index in in_set.get("confirmatory", ()),
            "prompt_in_audit_corpus": key in reserved_groups})
    assert len({r["latent_seed"] for r in records}) == len(records), "noise seed collision"
    assert not any(r["head_split"] == "val" and r["prompt_in_audit_corpus"] for r in records)
    return records, len(groups)


def build_manifest(cfg, corpus_dir: Path):
    check_basis(cfg)
    prompts_path = Path(cfg.paths.prompts)
    if not prompts_path.is_file():
        raise SystemExit(f"caption table not found: {prompts_path} (paths.prompts)")
    reserved = {}
    if cfg.paths.get("reserved_rows"):
        reserved = {k: [int(r) for r in v] for k, v in json.loads(Path(cfg.paths.reserved_rows).read_text()).items()}
    bb, split = cfg.backbone, cfg.split
    rows = read_prompts(prompts_path, cfg.prompts)
    records, n_groups = manifest_records(rows, reserved, str(bb.sample_tag), int(bb.sample_seed), str(bb.corpus_tag),
                                         int(split.seed), int(split.val_groups))
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    digest = sha256_text(text)
    path, stats_path = corpus_dir / "manifest.jsonl", corpus_dir / "manifest_stats.json"
    if stats_path.exists():
        old = json.loads(stats_path.read_text())
        if old["manifest_sha256"] != digest or old["frozen_basis_sha256"] != cfg.basis_sha256:
            raise SystemExit(f"{corpus_dir} already holds a different manifest or a corpus of another basis; "
                             "choose another paths.corpus")
    else:
        tmp = path.with_name(f"manifest.jsonl.tmp{os.getpid()}")
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
        # the keys the trainer's CorpusIndex reads keep the names of the released corpus
        atomic_write_json(stats_path, {
            "manifest_sha256": digest, "frozen_basis_sha256": str(cfg.basis_sha256),
            "tsv_valid_rows": len(rows), "distinct_normalized_prompts": n_groups,
            "head_split": {"seed": int(split.seed), "val_groups": int(split.val_groups),
                           "val_rows": sum(r["head_split"] == "val" for r in records),
                           "rule": "validation = hash-ranked groups of identical prompts, never a reserved prompt"},
            "reserved_rows": {k: len(v) for k, v in reserved.items()},
            "shard_size": SHARD_SIZE, "num_shards": (len(records) + SHARD_SIZE - 1) // SHARD_SIZE,
            "prompts": str(prompts_path), "prompts_sha256": sha_file(prompts_path),
            "sample_tag": str(bb.sample_tag), "sample_seed": int(bb.sample_seed), "corpus_tag": str(bb.corpus_tag),
            "backbone": str(bb.name)})
    n_val = sum(r["head_split"] == "val" for r in records)
    print(f"[manifest] {len(records):,} samples ({n_groups:,} distinct prompts), {n_val:,} for validation "
          f"-> {path}\n[manifest] sha256 {digest}", flush=True)


def load_manifest(cfg, corpus_dir: Path):
    path, stats_path = corpus_dir / "manifest.jsonl", corpus_dir / "manifest_stats.json"
    if not (path.is_file() and stats_path.is_file()):
        raise SystemExit(f"no manifest in {corpus_dir}; run step=manifest first")
    stats = json.loads(stats_path.read_text())
    if stats["frozen_basis_sha256"] != cfg.basis_sha256:
        raise SystemExit(f"{corpus_dir} belongs to another basis ({stats['frozen_basis_sha256'][:12]}…)")
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()], stats


# ====================================================================== collect (offline mode)
def shard_file(corpus_dir: Path, index: int) -> Path:
    return corpus_dir / "shards" / f"shard_{index:06d}.safetensors"


def collect(cfg, corpus_dir: Path):
    check_basis(cfg)
    records, _ = load_manifest(cfg, corpus_dir)
    n_shards = (len(records) + SHARD_SIZE - 1) // SHARD_SIZE
    workers, worker, limit = int(cfg.collect.num_workers), int(cfg.collect.worker), int(cfg.collect.limit_shards)
    if not 0 <= worker < workers:
        raise SystemExit("collect.worker must be in [0, collect.num_workers)")
    mine = [s for s in range(n_shards) if s % workers == worker]
    todo = [s for s in mine if not shard_file(corpus_dir, s).is_file()]
    if limit:
        todo = todo[:limit]
    print(f"[collect] worker {worker}/{workers}: {len(mine)} shards owned, {len(todo)} to do", flush=True)
    if not todo:
        return
    import torch
    from safetensors.torch import save_file
    from models.backbones import build_backbone
    from models.teacher import Teacher
    from utils.data import TrajectoryEncoder
    device = torch.device(str(cfg.collect.device))
    backbone = build_backbone(cfg)
    grid = backbone.time_grid()
    encoder = TrajectoryEncoder(cfg.paths.basis, grid)
    text = backbone.load_text_encoder(device, per_sample=True)
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(corpus_dir / "inductor_cache"))
    teacher = Teacher(backbone, device, compile_mode=cfg.collect.compile)
    if teacher.compile_mode:
        print(f"[collect] teacher compiled ({teacher.compile_mode}) in {teacher.warm_up(text):.0f}s", flush=True)
    (corpus_dir / "shards").mkdir(parents=True, exist_ok=True)
    t_begin, n_done = time.time(), 0
    for done, s in enumerate(todo, 1):
        tensors = {}
        for rec in records[s * SHARD_SIZE:(s + 1) * SHARD_SIZE]:
            record = encoder(*teacher.rollout(text, rec["prompt"], rec["latent_seed"]))
            for key, value in record.items():
                tensors[f"{rec['sample_id']}/{key}"] = value
            n_done += 1
        tensors["grid/t_vel"] = torch.tensor(grid.t_vel, dtype=torch.float64)
        tensors["grid/dt_actual"] = torch.from_numpy(grid.dt_actual)
        path = shard_file(corpus_dir, s)
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        save_file(tensors, str(tmp))
        os.replace(tmp, path)                               # the rename marks the shard as finished
        elapsed = time.time() - t_begin
        print(f"[collect] shard {s:06d} ({done}/{len(todo)}), {elapsed / n_done:.2f} s/sample, "
              f"about {elapsed / done * (len(todo) - done) / 3600:.1f} h left for this worker", flush=True)
    print(f"[collect] worker {worker} done", flush=True)


# ====================================================================== entry
@hydra.main(version_base=None, config_path="configs", config_name="teacher_corpus")
def main(cfg: DictConfig) -> None:
    if cfg.step not in STEPS:
        raise SystemExit(f"step must be one of {', '.join(STEPS)}")
    cfg = freeze(cfg)
    corpus_dir = Path(cfg.paths.corpus)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    if cfg.step in ("manifest", "all"):
        build_manifest(cfg, corpus_dir)
    if cfg.step in ("collect", "all"):
        collect(cfg, corpus_dir)


if __name__ == "__main__":
    main()
