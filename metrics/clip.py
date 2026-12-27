"""CLIP features for CMMD: normalised image embeddings of OpenAI CLIP ViT-L/14 at 336 pixels.

    python -m metrics.clip --assets <dir> <image set> ...

Preprocessing is that of the official CMMD code (centre square, PIL bicubic resize to 336).  That code runs
the same weights in JAX; its features and this file's differ by rounding only, which moves the CMMD of 5,000
images by about 1e-5.
"""
from __future__ import annotations

import numpy as np

from metrics.common import batches, model, run, torch_device

BATCH = 8
SETTINGS = {"network": "CLIP ViT-L/14 at 336 px, normalised image embedding", "dimension": 768, "batch": BATCH,
            "input": "centre square, PIL bicubic to 336 x 336"}
PACKAGES = {"transformers": "4.40.2"}
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)


def preprocess(image):
    from PIL import Image
    w, h = image.size
    side = min(w, h)
    left, top = (w - side) // 2, (h - side) // 2
    square = image.crop((left, top, left + side, top + side)).resize((336, 336), Image.Resampling.BICUBIC)
    return (np.asarray(square, dtype=np.float32) / 255 - np.float32(MEAN)) / np.float32(STD)


def load_model(args):
    import torch
    from transformers import CLIPVisionModelWithProjection
    device = torch_device()
    clip = CLIPVisionModelWithProjection.from_pretrained(model("openai/clip-vit-large-patch14-336"))
    clip.to(device, torch.float32).eval()

    def score(images, records):
        features = []
        for _, arrays in batches(records, lambda r: preprocess(images.image(r)), BATCH):
            z = clip(torch.from_numpy(np.stack(arrays)).to(device).permute(0, 3, 1, 2)).image_embeds
            features.append((z / z.norm(dim=-1, keepdim=True)).cpu().numpy())
        return np.concatenate(features)
    return score


if __name__ == "__main__":
    run("clip", __doc__, load_model)
