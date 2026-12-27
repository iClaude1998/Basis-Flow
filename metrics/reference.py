"""The teacher's Inception statistics: all that FID-T needs to know about the teacher's images.

FID-T compares two Gaussians, so the mean and the covariance of the teacher's features replace its images.  They do for
FID-T only: KID-T needs the features of every image, CMMD-T other features, LPIPS-T the images themselves.

The published statistics are files with the arrays ``mu`` and ``sigma``, as pytorch-fid writes them.
``assets/benchmark/<dataset>/metadata.json`` says where a file is, its SHA-256, and what it describes: which prompts and
noise seeds, which teacher and sampler, which feature extractor.  ``check`` compares all of this with a run, because
statistics of other prompts, of another teacher or of another number of images would give a number that means nothing.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from metrics import datasets, identity
from metrics.assets import fetch
from utils.io import atomic

FOLDERS = {"heldout": "laion_5k", "coco": "coco_30k"}


def gaussian(features):
    """(mean, covariance) of features [n, d]: float64, divided by n - 1."""
    x = np.asarray(features).astype(np.float64)
    return x.mean(0), np.cov(x, rowvar=False)


def save(path, mu, sigma):
    with atomic(path) as tmp:
        np.savez(tmp, mu=mu, sigma=sigma)


def load(path):
    with np.load(path) as f:
        return f["mu"], f["sigma"]


def metadata(dataset):
    """What the published statistics of a dataset describe."""
    return json.loads((datasets.FOLDER / FOLDERS[dataset] / "metadata.json").read_text(encoding="utf-8"))


def check(dataset, records, teacher):
    """Stop unless the published statistics describe the teacher's images of this run.

    ``records``: the run's prompts and seeds; ``teacher``: the identity its teacher images would have."""
    published = metadata(dataset)
    described = {"images": published["dataset"]["samples"], "prompts and seeds": published["manifest"]["sha256"],
                 "teacher": published["teacher"]["identity"], "inception": published["inception"]["identity"]}
    needed = {"images": len(records),
              "prompts and seeds": hashlib.sha256(identity.manifest(records).encode()).hexdigest(),
              "teacher": teacher, "inception": identity.metric("inception")}
    different = identity.differences(described, needed)
    if different:
        raise SystemExit(f"the published teacher statistics of {dataset} do not describe this run:\n  "
                         + "\n  ".join(different) + "\nUse teacher_reference=generate: the teacher then makes its own "
                         "images with these settings")


def provide(dataset, folder):
    """The published statistics below the asset folder; downloaded if missing, SHA-256 checked every time."""
    published = metadata(dataset)["statistics"]
    return fetch(published["url"], Path(folder) / FOLDERS[dataset] / "teacher_inception_stats.npz", published["sha256"])
