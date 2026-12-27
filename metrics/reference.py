"""The teacher's Inception statistics: all that FID-T needs to know about the teacher's images.

FID-T compares two Gaussians, so the mean and the covariance of the teacher's features replace its images.  They do
for FID-T only: KID-T needs the features of every image, CMMD-T other features, LPIPS-T the images themselves.

The published statistics are files with the arrays ``mu`` and ``sigma``, as pytorch-fid writes them.
``assets/benchmark/<dataset>/metadata.json`` says where a file is, its SHA-256, and what it describes: which prompts and
noise seeds, which teacher and sampler, which feature extractor.  ``check`` compares all of this with a run, because
statistics of other prompts, of another teacher or of another number of images would give a number that means nothing.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from metrics.assets import fetch
from metrics.common import identity
from metrics.identity import differences, manifest

BENCHMARK = Path(__file__).resolve().parents[1] / "assets" / "benchmark"
FOLDERS = {"heldout": "laion_5k", "coco": "coco_30k"}
DIMENSION = 2048


def gaussian(features):
    """(mean, covariance) of features [n, d]: float64, divided by n - 1."""
    x = np.asarray(features).astype(np.float64)
    return x.mean(0), np.cov(x, rowvar=False)


def save(path, mu, sigma):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}.npz")
    np.savez(tmp, mu=mu, sigma=sigma)
    os.replace(tmp, path)


def load(path):
    """(mean, covariance) from a statistics file; stops if it is damaged."""
    import zipfile
    try:
        with np.load(path, allow_pickle=False) as f:
            mu, sigma = f["mu"], f["sigma"]
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        raise SystemExit(f"{path} is not a statistics file with the arrays mu and sigma ({error})") from None
    if mu.shape != (DIMENSION,) or sigma.shape != (DIMENSION, DIMENSION) or {mu.dtype, sigma.dtype} != {np.dtype("f8")}:
        raise SystemExit(f"{path}: expected float64 arrays mu [{DIMENSION}] and sigma [{DIMENSION}, {DIMENSION}], "
                         f"found {mu.dtype} {list(mu.shape)} and {sigma.dtype} {list(sigma.shape)}")
    if not (np.isfinite(mu).all() and np.isfinite(sigma).all()):
        raise SystemExit(f"{path} holds NaN or infinite values")
    if not np.allclose(sigma, sigma.T, rtol=0, atol=1e-10) or sigma.diagonal().min() < 0:
        raise SystemExit(f"{path}: sigma is not a covariance matrix")
    return mu, sigma


def metadata(dataset) -> dict:
    """What the published statistics of a dataset describe."""
    return json.loads((BENCHMARK / FOLDERS[dataset] / "metadata.json").read_text(encoding="utf-8"))


def check(dataset, records, teacher=None):
    """Stop unless the published statistics describe the teacher's images of this run.

    ``records``: the run's prompts and seeds; ``teacher``: the identity its teacher images would have (None: this
    has been checked already)."""
    published = metadata(dataset)
    described = {"images": published["dataset"]["samples"], "prompts and seeds": published["manifest"]["sha256"],
                 "inception": published["inception"]["identity"]}
    needed = {"images": len(records), "prompts and seeds": hashlib.sha256(manifest(records).encode()).hexdigest(),
              "inception": identity("inception")}
    if teacher is not None:
        described["teacher"], needed["teacher"] = published["teacher"]["identity"], teacher
    different = differences(described, needed)
    if different:
        raise SystemExit(f"the published teacher statistics of {dataset} do not describe this run:\n  "
                         + "\n  ".join(different) + "\nUse teacher_reference=generate: the teacher then makes its own "
                         "images with these settings")


def provide(dataset, folder) -> Path:
    """The published statistics below the asset folder; downloaded if missing, SHA-256 checked every time."""
    published = metadata(dataset)["statistics"]
    return fetch(published["url"], Path(folder) / FOLDERS[dataset] / "teacher_inception_stats.npz", published["sha256"])
