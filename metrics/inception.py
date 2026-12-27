"""Inception features for FID and KID: 2048-d pool3 activations of the FID InceptionV3 (pytorch-fid).

Runs in the main environment.

    python -m metrics.inception --assets <dir> <image set> ...

Every image is resized to 299 x 299 on its own with the network's own (bilinear, not antialiased) resize,
so photographs of any size and generated images are treated alike.
"""
from __future__ import annotations

import numpy as np

from metrics.common import batches, run, torch_device

BATCH = 16                   # as for the paper; the last bits of a feature depend on it
SETTINGS = {"network": "InceptionV3 for FID, pool3", "dimension": 2048, "batch": BATCH,
            "input": "RGB / 255, bilinear to 299 x 299 (align_corners=False, no antialiasing), scaled to [-1, 1]"}
PACKAGES = {"pytorch-fid": "0.3.0"}


def load_model(args):
    import torch
    from pytorch_fid.inception import InceptionV3
    device = torch_device()
    network = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()

    def score(images, records):
        features = []
        for _, arrays in batches(records, lambda r: np.array(images.image(r)), BATCH):
            x = [torch.from_numpy(a).to(device).permute(2, 0, 1)[None].float() / 255 for a in arrays]
            x = torch.cat([torch.nn.functional.interpolate(i, (299, 299), mode="bilinear", align_corners=False)
                           for i in x])
            features.append(network(x)[0].flatten(1).cpu().numpy())
        return np.concatenate(features)
    return score


if __name__ == "__main__":
    run("inception", __doc__, load_model)
