"""A distance between the finished features of two image sets.  Runs in the main environment.

    python -m metrics.distances <student set> <distance> --images <teacher set, or photographs for fid>
    python -m metrics.distances <student set> fid_t --published heldout --assets <dir>

    fid_t            Frechet distance of Inception features to the teacher's images of the same prompts and noise, or to
                     the published statistics of such images (metrics/reference.py)
    kid_t, cmmd_t    kernel distances of Inception and CLIP features to the teacher's images
    fid              Frechet distance of Inception features to photographs

The result is <student set>/metrics/<distance>/<key>.json, with <key> a hash of the definition, of the features and of
the reference.  All arithmetic is float64.
"""
import argparse

import numpy as np

from metrics import identity, reference
from metrics.common import ImageSet, check_paired, torch_device
from utils.io import sha_file, write_json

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


def result_identity(distance, compared_with):
    """``compared_with``: the key of an image set, or the SHA-256 of the published statistics."""
    features, definition = DEFINITIONS[distance]
    return {"definition": definition, "features": identity.metric(features), "reference": compared_with}


def result_file(student, distance, compared_with):
    """``student``: folder of the image set"""
    return student / "metrics" / distance / f"{identity.key(result_identity(distance, compared_with))}.json"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("student")
    p.add_argument("distance", choices=list(DEFINITIONS))
    p.add_argument("--images", help="the image set to compare with, or ...")
    p.add_argument("--published", choices=list(reference.FOLDERS),
                   help="... for fid_t the published statistics of this dataset; benchmark.py checks that they apply")
    p.add_argument("--assets", help="folder of the published statistics")
    args = p.parse_args()
    if args.published and args.distance != "fid_t":
        p.error(f"the published statistics are enough for fid_t only, not for {args.distance}")
    student, features = ImageSet(args.student), DEFINITIONS[args.distance][0]
    x = student.features(features)
    if args.published:
        path = reference.provide(args.published, args.assets)
        compared_with, value = sha_file(path), frechet(reference.gaussian(x), reference.load(path))
    else:
        other = ImageSet(args.images)
        if args.distance != "fid":
            check_paired(student, other)
        compared_with, y = other.key, other.features(features)
        if args.distance in ("fid_t", "fid"):
            theirs = reference.gaussian(y)
            value = frechet(reference.gaussian(x), theirs)
            if args.distance == "fid_t":                  # keep the statistics, in the format of the published ones
                reference.save(other.results(features) / "teacher_inception_stats.npz", *theirs)
        else:
            import torch
            on_gpu = [torch.from_numpy(z).to(torch_device(), torch.float64) for z in (x, y)]
            value = {"kid_t": kid, "cmmd_t": cmmd}[args.distance](*on_gpu)
    if not np.isfinite(value):
        raise SystemExit(f"{args.distance} of {student.folder} is not a finite number")
    write_json(result_file(student.folder, args.distance, compared_with),
               {"value": value, "images": len(x), "identity": result_identity(args.distance, compared_with)})
    print(f"[distances] {student.folder}: {args.distance} {value:.6g}", flush=True)


if __name__ == "__main__":
    main()
