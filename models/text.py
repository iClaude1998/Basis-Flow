"""Frozen CLIP text embedding that conditions the discriminator.

The text encoder of the generative model itself belongs to its backbone (``models/backbones``)."""
from __future__ import annotations

import torch
import torch.nn.functional as Fn


class ClipTextEncoder:
    """Frozen CLIP ViT-L/14 text tower with projection, L2-normalised, 77 tokens, one prompt at a time."""

    def __init__(self, clip_dir, device):
        from transformers import CLIPTextModelWithProjection, CLIPTokenizer
        self.dev = device
        self.tok = CLIPTokenizer.from_pretrained(str(clip_dir), local_files_only=True)
        self.m = CLIPTextModelWithProjection.from_pretrained(
            str(clip_dir), local_files_only=True).to(device, torch.float32).eval()
        self.m.requires_grad_(False)

    @torch.no_grad()
    def encode(self, prompts):
        outs = []
        for p in prompts:
            t = self.tok([p], padding=True, truncation=True, max_length=77, return_tensors="pt").to(self.dev)
            o = self.m(input_ids=t["input_ids"], attention_mask=t["attention_mask"])
            outs.append(Fn.normalize(o.text_embeds.float(), dim=-1))
        return torch.cat(outs)
