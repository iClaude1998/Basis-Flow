"""Five image scores that take one forward pass each.

    python -m metrics.scores --assets <dir> <image set> ...

    aesthetic       LAION aesthetic predictor V2 on the normalised CLIP ViT-L/14 image embedding
    clip_score      CLIPScore: cosine of the CLIP ViT-L/14 image and text embeddings
    pick_score      PickScore V1: scaled cosine of its CLIP ViT-H/14
    hps_v2          HPS V2.0: cosine of its CLIP ViT-H/14 (the tables print it times 100)
    image_reward    ImageReward V1.0
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from metrics.common import batches, import_module_only, model, run, torch_device

BATCH = 16
AESTHETIC_HEAD = "sac+logos+ava1-l14-linearMSE.pth"
SETTINGS = {"scores": "LAION aesthetic predictor V2, CLIPScore, PickScore V1, HPS V2.0, ImageReward V1.0",
            "batch": BATCH}
PACKAGES = {"transformers": "4.40.2", "open_clip_torch": "2.32.0", "image-reward": "1.5", "timm": "1.0.20",
            "fairscale": "0.4.13"}


def unit(x):
    return x / x.norm(p=2, dim=-1, keepdim=True)


def aesthetic_and_clip_score(device, assets):
    import torch
    from torch.nn import Dropout, Linear, Sequential
    from transformers import CLIPModel, CLIPProcessor
    folder = model("openai/clip-vit-large-patch14")
    clip, processor = CLIPModel.from_pretrained(folder).to(device).eval(), CLIPProcessor.from_pretrained(folder)
    head = Sequential(Linear(768, 1024), Dropout(0.2), Linear(1024, 128), Dropout(0.2), Linear(128, 64),
                      Dropout(0.1), Linear(64, 16), Linear(16, 1))
    weights = torch.load(Path(assets) / AESTHETIC_HEAD, map_location="cpu", weights_only=True)
    head.load_state_dict({k.removeprefix("layers."): v for k, v in weights.items()})
    head.to(device).eval()

    def score(images, prompts):
        image = unit(clip.get_image_features(**processor(images=images, return_tensors="pt").to(device)))
        text = unit(clip.get_text_features(**processor(text=prompts, padding=True, truncation=True, max_length=77,
                                                       return_tensors="pt").to(device)))
        return {"aesthetic": head(image)[:, 0], "clip_score": (image * text).sum(-1)}
    return score


def pick_score(device):
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained(model("yuvalkirstain/PickScore_v1")).to(device).eval()
    processor = CLIPProcessor.from_pretrained(model("laion/CLIP-ViT-H-14-laion2B-s32B-b79K"))

    def score(images, prompts):
        image = unit(clip.get_image_features(**processor(images=images, return_tensors="pt").to(device)))
        text = unit(clip.get_text_features(**processor(text=prompts, padding=True, truncation=True, max_length=77,
                                                       return_tensors="pt").to(device)))
        return {"pick_score": clip.logit_scale.exp() * (image * text).sum(-1)}
    return score


def hps_v2(device):
    import open_clip
    import torch
    from torchvision.transforms.functional import InterpolationMode, normalize, resize
    clip = open_clip.create_model("ViT-H-14")
    weights = torch.load(Path(model("xswu/HPSv2")) / "HPS_v2_compressed.pt", map_location="cpu", weights_only=True)
    clip.load_state_dict(weights["state_dict"])
    clip.to(device).eval()
    tokenize = open_clip.get_tokenizer("ViT-H-14")

    def score(images, prompts):
        # the official transform: resize the float tensor, without clamping the bicubic overshoot
        x = torch.from_numpy(np.stack([np.asarray(im) for im in images])).to(device).permute(0, 3, 1, 2) / 255
        x = normalize(resize(x, [224, 224], InterpolationMode.BICUBIC), open_clip.OPENAI_DATASET_MEAN,
                      open_clip.OPENAI_DATASET_STD)
        with torch.autocast("cuda"):
            image, text = clip.encode_image(x, normalize=True), clip.encode_text(tokenize(prompts).to(device), True)
            return {"hps_v2": (image @ text.T).diagonal()}
    return score


def image_reward(device):
    import torch
    from transformers import BertTokenizer
    blip = import_module_only("ImageReward.models.BLIP.blip")
    blip.BertTokenizer.from_pretrained = lambda name, load=BertTokenizer.from_pretrained: load(model(name))
    folder = Path(model("THUDM/ImageReward"))
    reward = import_module_only("ImageReward.ImageReward").ImageReward(str(folder / "med_config.json"), device)
    reward.load_state_dict(torch.load(folder / "ImageReward.pt", map_location="cpu", weights_only=True), strict=False)
    reward.to(device).eval()

    def score(images, prompts):                          # the package's score(), batched
        x = torch.stack([reward.preprocess(im) for im in images]).to(device)
        t = reward.blip.tokenizer(prompts, padding="max_length", truncation=True, max_length=35,
                                  return_tensors="pt").to(device)
        image = reward.blip.visual_encoder(x)
        text = reward.blip.text_encoder(
            t.input_ids, attention_mask=t.attention_mask, encoder_hidden_states=image, return_dict=True,
            encoder_attention_mask=torch.ones(image.shape[:-1], dtype=torch.long, device=device))
        value = reward.mlp(text.last_hidden_state[:, 0].float())[:, 0]
        return {"image_reward": (value - reward.mean) / reward.std}
    return score


def load_model(args):
    device = torch_device()
    scorers = [aesthetic_and_clip_score(device, args.assets), pick_score(device), hps_v2(device),
               image_reward(device)]

    def score(images, records):
        results = []
        for chunk, pil in batches(records, images.image, BATCH):
            prompts, columns = [r["prompt"] for r in chunk], {}
            for scorer in scorers:
                columns.update({k: v.float().tolist() for k, v in scorer(pil, prompts).items()})
            results += [dict(zip(columns, row)) for row in zip(*columns.values())]
        return results
    return score


if __name__ == "__main__":
    run("scores", __doc__, load_model)
