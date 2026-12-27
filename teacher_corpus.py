"""The training samples and the teacher's side of them.

    python teacher_corpus.py step=manifest       # which samples there are; enough for corpus.mode=online
    python teacher_corpus.py                     # and the teacher targets of all of them, for corpus.mode=offline
    python teacher_corpus.py step=collect collect.num_workers=2 collect.worker=1 collect.device=cuda:1

A training sample is a row of the caption table with its own start noise.  Its targets summarise the teacher's
trajectory from that noise in the velocity v0, the basis coefficients a_k8 and the endpoint x_end
(``TrajectoryEncoder`` in utils/data.py).  Offline training reads them from ``paths.corpus``: for SANA 1.2 MB per
sample and, once, one trajectory of the teacher per sample.  Online training computes them whenever a sample is drawn,
with the same encoder.

The split into training and validation samples is by prompt, so no validation prompt is trained on, and the prompts of
``paths.reserved_rows``, on which the basis was fitted, are not used for validation.  The targets are coefficients of
one basis; the trainer compares its SHA-256.
"""
import json
from pathlib import Path

import hydra
from safetensors.torch import save_file

from models.backbones import build_backbone
from models.teacher import collect
from utils.config import freeze
from utils.data import SHARD_SIZE, TrajectoryEncoder, shard_path
from utils.io import sha_file, write_json, write_text
from utils.prompts import hash_ranked, noise_seed, prompt_group, read_prompts, sample_id, sha256_text


def manifest_records(rows, reserved, backbone, split):
    """``rows``: [(row index, prompt)] of the caption table; ``reserved``: {name of a set: its row indices}.

    The names of the fields and their order are those of the released SANA corpus."""
    group_of = {index: prompt_group(prompt) for index, prompt in rows}
    sizes = {}
    for group in group_of.values():
        sizes[group] = sizes.get(group, 0) + 1
    reserved = {name: set(indices) for name, indices in reserved.items()}
    try:
        known = {group_of[index] for indices in reserved.values() for index in indices}
    except KeyError as row:
        raise SystemExit(f"paths.reserved_rows lists row {row}, which has no prompt in paths.prompts") from None
    ranked = hash_ranked(sorted(set(sizes) - known), f"{backbone.corpus_tag}|head_val_groups", split.seed)
    if len(ranked) <= split.val_groups:
        raise SystemExit(f"split.val_groups={split.val_groups} would leave nothing to train on: the table has "
                         f"{len(ranked)} different prompts outside paths.reserved_rows")
    validation = set(ranked[:split.val_groups])
    return [{"uid": uid, "sample_id": sample_id(index), "row_index": index, "prompt": prompt,
             "prompt_sha256": sha256_text(prompt), "prompt_norm_sha256": group_of[index],
             "duplicate_rows_in_tsv": sizes[group_of[index]],
             "latent_seed": noise_seed(backbone.sample_tag, backbone.sample_seed, sample_id(index)),
             "head_split": "val" if group_of[index] in validation else "train",
             "in_audit_full_fit": index in reserved.get("fit", ()),
             "in_audit_full_heldout": index in reserved.get("heldout", ()),
             "in_audit_confirmatory": index in reserved.get("confirmatory", ()),
             "prompt_in_audit_corpus": group_of[index] in known} for uid, (index, prompt) in enumerate(rows)]


def write_manifest(cfg, corpus):
    reserved = json.loads(Path(cfg.paths.reserved_rows).read_text()) if cfg.paths.reserved_rows else {}
    records = manifest_records(read_prompts(cfg.paths.prompts, cfg.prompts), reserved, cfg.backbone, cfg.split)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    about = {"manifest_sha256": sha256_text(text), "frozen_basis_sha256": cfg.basis_sha256}
    path = corpus / "manifest_stats.json"
    if path.is_file():
        found = json.loads(path.read_text())
        if any(found[name] != value for name, value in about.items()):
            raise SystemExit(f"{corpus} holds other samples, or targets of another basis; choose another paths.corpus")
    else:
        write_text(corpus / "manifest.jsonl", text)
        write_json(path, about)
    print(f"[manifest] {len(records):,} samples, {sum(r['head_split'] == 'val' for r in records):,} of them for "
          f"validation, in {corpus / 'manifest.jsonl'}", flush=True)


def collect_targets(cfg, corpus):
    backbone = build_backbone(cfg)
    encoder = TrajectoryEncoder(cfg.paths.basis, backbone.time_grid())

    def save(path, records, trajectories):
        save_file({f"{record['sample_id']}/{name}": tensor for record, trajectory in zip(records, trajectories)
                   for name, tensor in encoder(*trajectory).items()}, path)
    with open(corpus / "manifest.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    shards = [(shard_path(corpus, i // SHARD_SIZE), records[i:i + SHARD_SIZE])
              for i in range(0, len(records), SHARD_SIZE)]
    collect(cfg, backbone, shards[:cfg.collect.limit_shards or None], save)


@hydra.main(version_base=None, config_path="configs", config_name="teacher_corpus")
def main(cfg):
    if cfg.step not in ("manifest", "collect", "all"):
        raise SystemExit("step must be manifest, collect or all")
    cfg = freeze(cfg)
    if sha_file(cfg.paths.basis) != cfg.basis_sha256:
        raise SystemExit(f"{cfg.paths.basis} is not the basis with the configured basis_sha256")
    corpus = Path(cfg.paths.corpus)
    if cfg.step != "collect":
        write_manifest(cfg, corpus)
    elif not (corpus / "manifest.jsonl").is_file():
        raise SystemExit(f"no manifest in {corpus}; run step=manifest first")
    if cfg.step != "manifest":
        collect_targets(cfg, corpus)


if __name__ == "__main__":
    main()
