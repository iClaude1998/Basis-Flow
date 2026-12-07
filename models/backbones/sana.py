"""SANA-1.6B (1024 px): linear-attention DiT on the 32x-compressed DC-AE latent, Gemma-2 text encoder.

Teacher recipe (the one the released basis and teacher targets were collected with)

* 50 Euler steps on the uniform grid t_j = 1 - 0.02 j, without the scheduler's flow shift;
* one sample per forward, as a 2-row batch [unconditional; conditional], guidance 4.5;
* everything in bf16: the step boundaries are rounded to bf16, the network receives bf16(t) * 1000, the
  guidance combination and the update x <- x - (t_j - t_{j+1}) v are evaluated in bf16.  The realised
  step lengths are therefore not exactly 0.02; they are what ``TimeGrid.dt_actual`` records.
"""
from __future__ import annotations

import json
import math

import numpy as np
import torch
import torch.nn as nn
import torch.utils.checkpoint as tckpt

from models.backbones import register
from models.backbones.base import Backbone, Cond, TimeGrid


# ---------------------------------------------------------------------- text encoder
class SanaTextEncoder:
    """Gemma-2 prompt embeddings through the SANA pipeline's own ``encode_prompt``.

    ``per_sample=False`` encodes a list of prompts in one batch (training); ``per_sample=True`` encodes
    each prompt alone, which is the teacher-collection recipe and is used at inference.  The two differ
    slightly because bf16 kernels depend on batch composition."""

    def __init__(self, model_dir, device, max_sequence_length, uncond_prompt="", per_sample=False):
        from diffusers import SanaPipeline
        from transformers import AutoTokenizer, Gemma2Model
        tok = AutoTokenizer.from_pretrained(str(model_dir), subfolder="tokenizer")
        te = Gemma2Model.from_pretrained(str(model_dir), subfolder="text_encoder")
        te.requires_grad_(False)
        te.to(device, dtype=torch.bfloat16)
        self.pipe = SanaPipeline.from_pretrained(str(model_dir), vae=None, transformer=None,
                                                 text_encoder=te, tokenizer=tok).to(device)
        self.dev = device
        self.per_sample = per_sample
        self.max_sequence_length = int(max_sequence_length)
        # the unconditional branch of the teacher's guidance: the prompt encoded as a positive prompt
        eu, mu = self._encode([str(uncond_prompt)])
        self.uncond = Cond(eu.to(device), mu.to(device))

    @torch.no_grad()
    def _encode(self, prompts):
        pe, pm, _, _ = self.pipe.encode_prompt(list(prompts), max_sequence_length=self.max_sequence_length,
                                               do_classifier_free_guidance=False)
        return pe.to(torch.bfloat16), pm

    @torch.no_grad()
    def encode(self, prompts) -> Cond:
        """-> Cond(prompt embeddings bf16, attention mask), on the encoder's device."""
        if self.per_sample:
            outs = [self._encode([p]) for p in prompts]
            pe = torch.cat([o[0] for o in outs])
            pm = torch.cat([o[1] for o in outs])
        else:
            pe, pm = self._encode(list(prompts))
        return Cond(pe.to(self.dev), pm.to(self.dev))


# ---------------------------------------------------------------------- latent decoder
class _Ckpt(nn.Module):
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, x):
        if torch.is_grad_enabled() and x.requires_grad:
            return tckpt.checkpoint(self.blk, x, use_reentrant=False)
        return self.blk(x)


class SanaDecoder:
    """Frozen DC-AE decoder.

    ``decode_raw`` runs in fp32 with TF32 matmul off and returns the VAE's native (about) [-1, 1] range
    without clamping, so that (a) gradients reach the latent when it requires grad — the student's
    adversarial step — and (b) real and fake images enter the discriminator through the same call.
    diffusers has no gradient checkpointing for AutoencoderDC, so every decoder up-stage sub-block is
    wrapped in a non-reentrant activation checkpoint; under no_grad the wrapper is a plain call."""

    def __init__(self, model_dir, device, checkpoint_upblocks=True):
        from diffusers import AutoencoderDC
        self.dev = device
        self.vae = AutoencoderDC.from_pretrained(str(model_dir), subfolder="vae").to(device, torch.float32)
        self.vae.requires_grad_(False)
        self.vae.eval()
        self.sf = float(self.vae.config.scaling_factor)
        assert abs(self.sf - 0.41407) < 1e-9 and getattr(self.vae.config, "shift_factor", None) is None
        if checkpoint_upblocks:
            # one checkpoint per sub-block: recomputing a whole 1024^2 up-stage at once exhausts memory
            dec = self.vae.decoder
            for i in range(len(dec.up_blocks)):
                for j in range(len(dec.up_blocks[i])):
                    if not isinstance(dec.up_blocks[i][j], _Ckpt):
                        dec.up_blocks[i][j] = _Ckpt(dec.up_blocks[i][j])

    def parameters(self):
        return self.vae.parameters()

    def decode_raw(self, z):
        """z [n,32,32,32] (diffusion latent scale) -> [n,3,1024,1024] fp32 in about [-1,1], unclamped."""
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            out = self.vae.decode(z.to(self.dev, torch.float32) / self.sf, return_dict=False)[0]
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        return out

    @torch.no_grad()
    def decode01_cpu(self, z):
        """Images in [0,1] on CPU, from the same decode."""
        return ((self.decode_raw(z) / 2 + 0.5).clamp(0, 1)).cpu()


# ---------------------------------------------------------------------- backbone
@register("sana")
class SanaBackbone(Backbone):

    def __init__(self, cfg, model_dir):
        super().__init__(cfg, model_dir)
        try:
            tcfg = json.loads((self.model_dir / "transformer" / "config.json").read_text())
            vcfg = json.loads((self.model_dir / "vae" / "config.json").read_text())
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"no SANA diffusers checkpoint at {self.model_dir} (paths.model)") from exc
        if int(tcfg["patch_size"]) != 1:
            raise ValueError("the SANA backbone expects one token per latent position (patch_size 1)")
        side = int(cfg.resolution) // 2 ** (len(vcfg["encoder_block_out_channels"]) - 1)
        self._latent_shape = (int(tcfg["in_channels"]), side, side)
        self._feature_dim = int(tcfg["num_attention_heads"]) * int(tcfg["attention_head_dim"])
        self._grid = None

    # ---- geometry
    @property
    def latent_shape(self):
        return self._latent_shape                     # (32, 32, 32) at 1024 px

    @property
    def feature_dim(self):
        return self._feature_dim                      # 2240

    # ---- frozen components
    def load_transformer(self, device):
        from diffusers import SanaTransformer2DModel
        tr = SanaTransformer2DModel.from_pretrained(str(self.model_dir), subfolder="transformer")
        tr.requires_grad_(False)
        tr.eval()
        tr.to(device, dtype=self.dtype)
        return tr

    def load_text_encoder(self, device, per_sample=False):
        text = self.cfg.text
        return SanaTextEncoder(self.model_dir, device, text.max_sequence_length, text.uncond_prompt,
                               per_sample=per_sample)

    def load_decoder(self, device):
        return SanaDecoder(self.model_dir, device)

    # ---- calling convention
    def timestep(self, t, device, n=None):
        """bf16(t) * 1000, evaluated in bf16 (the teacher-collection convention).

        Note that bf16 cannot represent every product exactly (0.75 -> 752.0).  Teacher trajectories were
        collected under the same rule, so student and teacher share the realisation."""
        t = torch.as_tensor(t, dtype=torch.float64)
        if t.dim() == 0:
            t = t.repeat(n)
        return (t.to(torch.bfloat16) * 1000.0).to(device)

    def predict(self, transformer, x, timestep, cond):
        embeddings, mask = cond
        return transformer(hidden_states=x, timestep=timestep, encoder_hidden_states=embeddings,
                           encoder_attention_mask=mask, return_dict=False)[0]

    def feature_module(self, transformer):
        return transformer.proj_out

    # ---- teacher
    def noise(self, seed):
        """The collector's rule: CPU generator, fp32 normal, cast to bf16 (what the teacher consumed)."""
        g = torch.Generator(device="cpu").manual_seed(int(seed) % (2 ** 63 - 1))
        return torch.randn((1, *self.latent_shape), generator=g, dtype=torch.float32).to(torch.bfloat16)[0]

    @torch.no_grad()
    def guided_velocity(self, transformer, x, t, cond, uncond):
        """One 2-row forward [unconditional; conditional] per call; the combination stays in bf16.

        Callers pass one sample at a time: batching several changes the bf16 kernel reductions and
        would no longer match the collected trajectories."""
        n = x.shape[0]
        tb = torch.full((n,), float(t), device=x.device, dtype=torch.float64).to(torch.bfloat16)
        out = self.predict(transformer, torch.cat([x, x], 0), torch.cat([tb, tb], 0) * 1000.0,
                           Cond.cat([uncond.expand(n), cond]))
        u, c = out[:n].to(torch.bfloat16), out[n:].to(torch.bfloat16)
        return u + self.guidance_scale * (c - u)

    def time_grid(self) -> TimeGrid:
        if self._grid is None:
            t = self.cfg.teacher
            decimals = int(t.round_decimals)
            steps = math.ceil((float(t.t_start) - float(t.t_end)) / float(t.step_size))
            nodes = torch.linspace(float(t.t_start), float(t.t_end), steps + 1)          # fp32
            nodes = (nodes * float(10 ** decimals)).round() / float(10 ** decimals)
            # snap to clean decimals in fp64 (the fp32 grid leaves e.g. 0.9800000190734863)
            t_states = [round(float(v), decimals) for v in nodes.to(torch.float64).tolist()]
            nodes32 = torch.tensor(t_states, dtype=torch.float32)
            start, end, dt = [], [], []
            for a, b in zip(nodes32[:-1], nodes32[1:]):
                ta = torch.tensor([a], dtype=self.dtype)
                tb = torch.tensor([b], dtype=self.dtype)
                start.append(float(ta))
                end.append(float(tb))
                dt.append(float(ta - tb))                 # the bf16 difference the update multiplies by
            f64 = lambda values: np.asarray(values, dtype=np.float64)
            self._grid = TimeGrid(t_states=f64(t_states), t_vel=f64(t_states[:-1]), t_start=f64(start),
                                  t_end=f64(end), dt_actual=f64(dt))
        return self._grid

    def sampler_step(self, x, v, j):
        grid = self.time_grid()
        t_start = torch.tensor([grid.t_start[j]], dtype=self.dtype, device=x.device)
        t_end = torch.tensor([grid.t_end[j]], dtype=self.dtype, device=x.device)
        return x - (t_start - t_end) * v
