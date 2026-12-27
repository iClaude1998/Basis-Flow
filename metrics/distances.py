"""FID, KID and CMMD between the finished features of image sets.  Runs in the main environment.

    python -m metrics.distances <student set> --distances fid_t --published heldout --assets <dir>
    python -m metrics.distances <student set> --distances fid_t kid_t cmmd_t fid --teacher <teacher set> \
        --real <photograph set>

    fid_t    Frechet distance of Inception features to the teacher's images of the same prompts and noise, or to the
             published statistics of such images (metrics/reference.py)
    kid_t, cmmd_t    kernel distances of Inception and CLIP features to the teacher's images
    fid      Frechet distance of Inception features to photographs

Every distance is a file of its own, <student set>/metrics/<distance>/<key>.json, with <key> a hash of its definition,
of the features and of the reference.  All arithmetic is float64.
"""
from __future__ import annotations

import argparse
import functools
import json

import numpy as np

from metrics import reference
from metrics.common import ImageSet, check_paired, identity, torch_device, write
from metrics.identity import key
from utils.io import sha_file

FRECHET = {"distance": "Frechet distance between Gaussians", "covariance": "divided by n - 1", "precision": "float64"}
DEFINITIONS = {              # distance: (the features it compares, its definition)
    "fid_t": ("inception", FRECHET),
    "kid_t": ("inception", {"distance": "unbiased MMD^2, kernel (a.b / d + 1)^3", "subsets": 100, "subset_size": 1000,
                            "seed": 42}),
    "cmmd_t": ("clip", {"distance": "MMD^2 over all pairs, Gaussian kernel", "sigma": 10, "scale": 1000}),
    "fid": ("inception", FRECHET)}


def frechet(a, b):
    """Frechet distance between two Gaussians, each (mean, covariance)."""
    (mean_a, a), (mean_b, b) = a, b
    # tr (ab)^1/2 through the symmetric product a^1/2 b a^1/2: real and free of sqrtm's failure cases
    values, vectors = np.linalg.eigh(a)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    product = root @ b @ root
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh((product + product.T) / 2), 0)).sum()
    return max(float(np.square(mean_a - mean_b).sum() + np.trace(a) + np.trace(b) - 2 * cross), 0.0)


def kid(x, y, subsets=100, subset_size=1000, seed=42):
    """Mean over random subsets of the unbiased MMD^2 with the kernel (a.b / d + 1)^3."""
    n, d, rng, values = min(subset_size, len(x), len(y)), x.shape[1], np.random.default_rng(seed), []
    for _ in range(subsets):
        a, b = (z[rng.choice(len(z), n, replace=False)] for z in (x, y))
        aa, bb, ab = ((u @ v.T / d + 1) ** 3 for u, v in ((a, a), (b, b), (a, b)))
        values.append((aa.sum() - aa.trace() + bb.sum() - bb.trace()) / (n * (n - 1)) - 2 * ab.mean())
    return sum(map(float, values)) / subsets


def cmmd(x, y, sigma=10.0, scale=1000.0, block=1024):
    """MMD^2 with a Gaussian kernel over all pairs, as defined by the CMMD paper."""
    import torch

    def mean_kernel(a, b):
        total = 0.0
        for u in a.split(block):
            for v in b.split(block):
                squared = (u * u).sum(1)[:, None] + (v * v).sum(1)[None] - 2 * u @ v.T
                total += float(torch.exp(-squared.clamp_min(0) / (2 * sigma ** 2)).sum())
        return total / (len(a) * len(b))
    return scale * (mean_kernel(x, x) + mean_kernel(y, y) - 2 * mean_kernel(x, y))


def result_file(student, distance, compared_with):
    """``compared_with``: the key of an image set, or the SHA-256 of the published statistics."""
    return student.folder / "metrics" / distance / f"{key(result_identity(distance, compared_with))}.json"


def result_identity(distance, compared_with):
    features, definition = DEFINITIONS[distance]
    return {"definition": definition, "features": identity(features), "reference": compared_with}


def teacher_statistics(teacher):
    """(mean, covariance) of a teacher image set, kept beside its features in the format of the published ones."""
    path = teacher.results("inception") / "teacher_inception_stats.npz"
    if not path.is_file():
        reference.save(path, *reference.gaussian(teacher.features("inception")))
        print(f"[distances] statistics of {len(teacher.records)} teacher images: {path}", flush=True)
    return reference.load(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("student")
    p.add_argument("--distances", nargs="+", required=True, choices=list(DEFINITIONS))
    p.add_argument("--teacher", help="the teacher's image set, or ...")
    p.add_argument("--published", choices=list(reference.FOLDERS),
                   help="... the published statistics of this dataset (fid_t only)")
    p.add_argument("--assets", help="folder of the published statistics")
    p.add_argument("--real", help="the photographs' image set")
    args = p.parse_args()
    if args.published and args.distances != ["fid_t"]:
        raise SystemExit("the published statistics are enough for fid_t only")
    student = ImageSet(args.student)
    others = {name: ImageSet(folder) for name, folder in (("teacher", args.teacher), ("real", args.real)) if folder}
    if "teacher" in others:
        check_paired(student, others["teacher"])
    if args.published:
        reference.check(args.published, student.records)
        statistics = reference.provide(args.published, args.assets)
    features = functools.cache(lambda images, kind: images.features(kind))
    gaussian = functools.cache(lambda images: reference.gaussian(features(images, "inception")))

    def on_gpu(images, kind):
        import torch
        return torch.from_numpy(features(images, kind)).to(torch_device(), torch.float64)

    for distance in args.distances:
        kind, _ = DEFINITIONS[distance]
        other = others.get("real" if distance == "fid" else "teacher")
        compared_with = sha_file(statistics) if args.published else other.key
        if distance == "fid_t":
            value = frechet(gaussian(student), reference.load(statistics) if args.published
                            else teacher_statistics(other))
        elif distance == "fid":
            value = frechet(gaussian(student), gaussian(other))
        else:
            value = {"kid_t": kid, "cmmd_t": cmmd}[distance](on_gpu(student, kind), on_gpu(other, kind))
        if not np.isfinite(value):
            raise SystemExit(f"{distance} of {student.folder} is not a finite number")
        path = result_file(student, distance, compared_with)
        path.parent.mkdir(parents=True, exist_ok=True)
        write(path, (json.dumps({"value": value, "images": len(student.records),
                                 "identity": result_identity(distance, compared_with)}, indent=2) + "\n").encode())
        print(f"[distances] {student.folder}: {distance} {value:.6g}", flush=True)


if __name__ == "__main__":
    main()
