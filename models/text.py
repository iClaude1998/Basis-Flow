"""The text condition of the discriminator: CLIP ViT-L/14 embeddings of the prompts."""
import torch
import torch.nn.functional as F
from transformers import CLIPTextModelWithProjection, CLIPTokenizer


class ClipTextEncoder:
    def __init__(self, folder, device):
        self.device, self.tokenizer = device, CLIPTokenizer.from_pretrained(folder)
        self.model = CLIPTextModelWithProjection.from_pretrained(folder).to(device, torch.float32).eval()
        self.model.requires_grad_(False)

    @torch.no_grad()
    def encode(self, prompts):
        """-> [n, 768], unit length"""
        tokens = self.tokenizer(prompts, padding=True, truncation=True, max_length=77, return_tensors="pt")
        return F.normalize(self.model(**tokens.to(self.device)).text_embeds, dim=-1)
