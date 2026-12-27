"""Caption-table helpers shared by the preparation scripts (basis extraction, teacher corpus).

A caption table is a text file with one record per line and tab-separated fields.  Samples are
identified by the row they come from (``r<row index>``), and every sample's start noise is seeded from
that identifier alone — so the basis-fit trajectories and the corpus trajectories of the same row are the
same (prompt, noise) pair, and nothing depends on processing order.
"""
from __future__ import annotations

import hashlib
import json
import unicodedata


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_prompt(prompt: str) -> str:
    """Unicode NFKC, collapsed whitespace, case-folded: to recognise duplicates, and for the noise seeds of the
    held-out evaluation prompts (benchmark.py)."""
    return " ".join(unicodedata.normalize("NFKC", prompt).split()).casefold()


def prompt_group(prompt: str) -> str:
    """Identifier of a prompt's duplicate group (all rows whose normalised text is equal)."""
    return sha256_text(normalize_prompt(prompt))


def sample_id(row_index: int) -> str:
    return f"r{row_index:08d}"


def read_prompts(path, table):
    """-> [(row index, prompt)] of the valid rows of the caption table.

    ``table`` holds ``column`` (field with the caption), ``min_fields`` (shorter lines are skipped) and
    ``number_column`` (a field that must parse as a number, or None)."""
    column, min_fields = int(table.column), int(table.min_fields)
    number_column = None if table.number_column is None else int(table.number_column)
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for row_index, line in enumerate(f):
            parts = line.strip().split("\t")
            if len(parts) < min_fields or not parts[column]:
                continue
            if number_column is not None:
                try:
                    float(parts[number_column])
                except ValueError:
                    continue
            rows.append((row_index, parts[column]))
    return rows


def noise_seed(tag: str, seed: int, sid: str) -> int:
    """Per-sample noise seed: a function of the sample only, never of rank, order or resume position."""
    digest = hashlib.sha256(f"{tag}|{seed}|{sid}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def hash_ranked(keys, namespace: str, seed: int):
    """Deterministic pseudo-random order of string keys without a random generator."""
    return sorted(keys, key=lambda k: (hashlib.sha256(f"{namespace}|{seed}|{k}".encode("utf-8")).digest(), str(k)))
