"""SANA-1.6B at 1024 px: a linear-attention transformer on the DC-AE latent, with Gemma-2 as text encoder.

The teacher samples as the released basis and targets were collected: 50 uniform Euler steps without the scheduler's
flow shift, guidance 4.5, one sample per forward.  All of it is computed in bf16, also the times and the updates.  The
lengths of the steps are therefore not exactly 0.02, and ``TimeGrid.tau`` holds the times the sampler really uses.
"""
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from models.backbones.base import Backbone, Cond, TimeGrid


class SanaTextEncoder:
    """Prompt embeddings through ``encode_prompt`` of the SANA pipeline."""

    def __init__(self, model_dir, device, cfg):
        from diffusers import SanaPipeline
        from transformers import AutoTokenizer, Gemma2Model
        encoder = Gemma2Model.from_pretrained(model_dir, subfolder="text_encoder").requires_grad_(False)
        self.pipeline = SanaPipeline.from_pretrained(
            model_dir, vae=None, transformer=None, text_encoder=encoder.to(device, dtype=torch.bfloat16),
            tokenizer=AutoTokenizer.from_pretrained(model_dir, subfolder="tokenizer")).to(device)
        self.max_length = cfg.max_sequence_length
        self.uncond = self.encode([cfg.uncond_prompt])

    @torch.no_grad()
    def encode(self, prompts):
        embeddings, mask, _, _ = self.pipeline.encode_prompt(prompts, max_sequence_length=self.max_length,
                                                             do_classifier_free_guidance=False)
        return Cond(embeddings.to(torch.bfloat16), mask)


class Checkpointed(nn.Module):
    """A block that is computed again in the backward pass instead of keeping its activations."""

    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, x):
        return checkpoint(self.block, x, use_reentrant=False) if x.requires_grad else self.block(x)


class SanaDecoder:
    """The DC-AE decoder in fp32.  -> images in about [-1, 1], not clamped"""

    def __init__(self, model_dir, device):
        from diffusers import AutoencoderDC
        self.vae = AutoencoderDC.from_pretrained(model_dir, subfolder="vae").to(device, torch.float32)
        self.vae.requires_grad_(False).eval()
        # Block by block: recomputing a whole stage at 1024 px would need too much memory.
        for stage in self.vae.decoder.up_blocks:
            for i, block in enumerate(stage):
                stage[i] = Checkpointed(block)

    def __call__(self, z):
        return self.vae.decode(z.float() / self.vae.config.scaling_factor, return_dict=False)[0]


class SanaBackbone(Backbone):
    def __init__(self, cfg, model_dir):
        super().__init__(cfg, model_dir)
        transformer, vae = (json.loads((self.model_dir / part / "config.json").read_text())
                            for part in ("transformer", "vae"))
        side = cfg.resolution // 2 ** (len(vae["encoder_block_out_channels"]) - 1)
        self.latent_shape = (transformer["in_channels"], side, side)                            # (32, 32, 32)
        self.feature_dim = transformer["num_attention_heads"] * transformer["attention_head_dim"]       # 2240

    def feature_module(self, transformer):
        return transformer.proj_out

    def load_transformer(self, device):
        from diffusers import SanaTransformer2DModel
        transformer = SanaTransformer2DModel.from_pretrained(self.model_dir, subfolder="transformer")
        return transformer.requires_grad_(False).eval().to(device, dtype=torch.bfloat16)

    def load_text_encoder(self, device):
        return SanaTextEncoder(self.model_dir, device, self.cfg.text)

    def load_decoder(self, device):
        return SanaDecoder(self.model_dir, device)

    def timestep(self, t, device, n):
        """t * 1000 in bf16, which rounds: 0.75 becomes 752.  Teacher and student share this."""
        return torch.as_tensor(t, dtype=torch.float64).expand(n).to(torch.bfloat16).to(device) * 1000.0

    def predict(self, transformer, x, timestep, cond):
        embeddings, mask = cond
        return transformer(hidden_states=x, timestep=timestep, encoder_hidden_states=embeddings,
                           encoder_attention_mask=mask, return_dict=False)[0]

    def noise(self, seed):
        """Drawn in fp32 on the CPU, then rounded to bf16."""
        generator = torch.Generator().manual_seed(seed % (2 ** 63 - 1))
        return torch.randn((1, *self.latent_shape), generator=generator, dtype=torch.float32)[0].to(torch.bfloat16)

    def time_grid(self):
        t_states = np.linspace(1.0, 0.0, self.cfg.teacher.steps + 1).round(6)
        return TimeGrid(t_states, torch.tensor(t_states, dtype=torch.float32).to(torch.bfloat16).double().numpy())

    @torch.no_grad()
    def guided_velocity(self, transformer, x, t, cond, uncond):
        """The unconditional and the conditional branch share a forward."""
        n = len(x)
        u, c = self.predict(transformer, torch.cat([x, x]), self.timestep(t, x.device, 2 * n),
                            Cond.cat([uncond.expand(n), cond])).chunk(2)
        return u + self.guidance_scale * (c - u)

    def euler_step(self, x, v, t, r):
        t, r = (torch.tensor([time], dtype=torch.bfloat16, device=x.device) for time in (t, r))
        return x - (t - r) * v
