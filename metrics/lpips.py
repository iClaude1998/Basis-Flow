"""LPIPS (AlexNet, v0.1) between every image and the teacher's image of the same prompt and noise.

    python -m metrics.lpips <student set> --teacher <teacher set>
"""
from __future__ import annotations

import numpy as np

from metrics.common import ImageSet, batches, check_paired, run, torch_device

BATCH = 8
SETTINGS = {"network": "LPIPS v0.1, AlexNet", "input": "RGB scaled to [-1, 1], full resolution", "batch": BATCH}
PACKAGES = {"lpips": "0.1.4"}


def load_model(args):
    import lpips
    import torch
    device = torch_device()
    network = lpips.LPIPS(net="alex", version="0.1").to(device).eval()
    teacher = ImageSet(args.teacher)
    reference = {r["uid"]: r for r in teacher.records}

    def score(images, records):
        def pair(r):
            return np.stack([np.array(images.image(r)), np.array(teacher.image(reference[r["uid"]]))])
        check_paired(images, teacher)
        results = []
        for _, pairs in batches(records, pair, BATCH):
            x = torch.from_numpy(np.stack(pairs)).to(device).permute(1, 0, 4, 2, 3).float() / 127.5 - 1
            results += [{"lpips_t": v} for v in network(x[0], x[1]).flatten().tolist()]
        return results
    return score


if __name__ == "__main__":
    run("lpips", __doc__, load_model, ("--teacher", {"required": True, "help": "the teacher's image set"}),
        reference=lambda args: ImageSet(args.teacher).key)
