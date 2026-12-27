"""VQAScore: the probability with which CLIP-FlanT5-XXL answers "Yes" to 'Does this figure show "<prompt>"?'

    python -m metrics.vqascore --assets <dir> <image set> ...

Runs the official model code (linzhiqiu/t2v_metrics).
"""
from __future__ import annotations

from pathlib import Path

from metrics.common import import_module_only, model, run, torch_device

BATCH = 4
SOURCE = ("https://github.com/linzhiqiu/t2v_metrics", "8deb4e0bbab983654e1f3c3c3de394c5e3f14d25")
SETTINGS = {"network": "CLIP-FlanT5-XXL, probability of the answer Yes", "source": SOURCE[1], "batch": BATCH}
PACKAGES = {"transformers": "4.40.2", "sentencepiece": "0.2.1", "opencv-python-headless": "4.10.0.84"}


def load_model(args):
    import torch
    device = torch_device()
    package, checkout = "t2v_metrics.models.vqascore_models", Path(args.assets) / "t2v_metrics"
    t5 = import_module_only(f"{package}.clip_t5_model", checkout)
    vision = import_module_only(f"{package}.clip_t5.model.multimodal_encoder.builder", checkout)
    # load the pinned revisions instead of whatever the Hub serves under these names
    t5.CLIP_T5_MODELS["clip-flant5-xxl"]["model"]["path"] = model("zhiqiulin/clip-flant5-xxl")
    t5.CLIP_T5_MODELS["clip-flant5-xxl"]["tokenizer"]["path"] = model("google/flan-t5-xxl")
    vision.CLIPVisionTower = lambda name, args, tower=vision.CLIPVisionTower, **kw: tower(model(name), args, **kw)
    vqa = t5.CLIPT5Model("clip-flant5-xxl", device=str(device), cache_dir=args.assets)    # nothing is cached
    # the vision encoder runs image by image, only the language model is batched
    encode = vqa.model.encode_images
    vqa.model.encode_images = lambda x: torch.cat([encode(x[i:i + 1]) for i in range(len(x))])

    def score(images, records):
        results = []
        for start in range(0, len(records), BATCH):
            chunk = records[start:start + BATCH]
            values = vqa.forward([str(images.path(r)) for r in chunk], [r["prompt"] for r in chunk])
            results += [{"vqascore": v} for v in values.tolist()]
        return results
    return score


if __name__ == "__main__":
    run("vqascore", __doc__, load_model)
