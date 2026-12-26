"""FID, KID and CMMD between the finished features of image sets.

    python -m metrics.distances <student set> --teacher <teacher set> [--real <photograph set>]

writes fid_t, kid_t and cmmd_t (reference: the teacher's images of the same prompts and noise) and fid
(reference: photographs) to <student set>/metrics/distances.json, as far as the features are finished.  All
arithmetic is float64.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from metrics.common import ImageSet, check_paired, torch_device


def frechet(x, y):
    """Frechet distance between Gaussians fitted to two feature sets."""
    x, y = x.astype(np.float64), y.astype(np.float64)
    a, b = np.cov(x, rowvar=False), np.cov(y, rowvar=False)
    # tr (ab)^1/2 through the symmetric product a^1/2 b a^1/2: real and free of sqrtm's failure cases
    values, vectors = np.linalg.eigh(a)
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    product = root @ b @ root
    cross = np.sqrt(np.maximum(np.linalg.eigvalsh((product + product.T) / 2), 0)).sum()
    return max(float(np.square(x.mean(0) - y.mean(0)).sum() + np.trace(a) + np.trace(b) - 2 * cross), 0.0)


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


def main():
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("student")
    p.add_argument("--teacher", required=True)
    p.add_argument("--real")
    args = p.parse_args()
    device = torch_device()
    student, teacher = ImageSet(args.student), ImageSet(args.teacher)
    check_paired(student, teacher)

    def features(kind, reference):
        pair = (student, reference)
        return None if any(s.unfinished(kind) for s in pair) else [s.features(kind) for s in pair]

    def on_gpu(arrays):
        return [torch.from_numpy(z).to(device, torch.float64) for z in arrays]
    result = {}
    if pair := features("inception", teacher):
        result.update(fid_t=frechet(*pair), kid_t=kid(*on_gpu(pair)))
    if pair := features("clip", teacher):
        result.update(cmmd_t=cmmd(*on_gpu(pair)))
    if args.real and (pair := features("inception", ImageSet(args.real))):
        result.update(fid=frechet(*pair))
    (student.folder / "metrics" / "distances.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"[distances] {student.folder}: " + ", ".join(f"{k} {v:.6g}" for k, v in result.items()), flush=True)


if __name__ == "__main__":
    main()
