"""The student: frozen backbone (bf16) + LoRA (fp32 parameters) + trajectory-parameter head (fp32).

One forward maps ``(x_t, t, prompt)`` to ``q = (v0, a1..a4)``.  Only the LoRA matrices and the head are
trained; an EMA of both is kept and is the default set of weights at inference.  The backbone decides
which network is loaded, how it is called and where the head reads its features.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from models.head import build_head

# The adapter name is part of every LoRA parameter name, hence of checkpoint keys and of the EMA
# parameter order.  Changing it makes existing checkpoints unreadable.
LORA_ADAPTER = "stage1"


class Student(nn.Module):
    """DDP-wrappable: transformer(+LoRA) -> features entering its output layer -> head."""

    def __init__(self, backbone, transformer, head):
        super().__init__()
        self.backbone = backbone               # plain attribute: it holds no parameters
        self.transformer = transformer
        self.head = head
        self._grab = {}
        backbone.feature_module(transformer).register_forward_pre_hook(
            lambda mod, inputs: self._grab.__setitem__("F", inputs[0]))

    def forward(self, x, ts, *cond):
        """x [B, *latent] in the backbone's dtype, ts its timestep input, cond the conditioning tensors."""
        self.backbone.predict(self.transformer, x, ts, cond)
        h = self._grab.pop("F").float()                    # [B, tokens, feature_dim]
        return self.backbone.fields_to_latent(self.head(h))   # [B, 5, *latent]


def build_transformer(backbone, student_cfg, device, grad_ckpt=True):
    from peft import LoraConfig
    tr = backbone.load_transformer(device)
    torch.manual_seed(int(student_cfg.lora_init_seed))
    tr.add_adapter(LoraConfig(r=int(student_cfg.lora_rank), lora_alpha=int(student_cfg.lora_alpha),
                              lora_dropout=float(student_cfg.lora_dropout), bias="none",
                              init_lora_weights="gaussian",
                              target_modules=list(backbone.lora_targets)),
                   adapter_name=LORA_ADAPTER)
    for n, p in tr.named_parameters():
        if "lora_" in n:
            p.data = p.data.float()
    if grad_ckpt:
        tr.enable_gradient_checkpointing()
    return tr


def build_student(backbone, student_cfg, device, grad_ckpt=True):
    """Pretrained backbone with freshly initialised LoRA and head (deterministic given the two seeds)."""
    tr = build_transformer(backbone, student_cfg, device, grad_ckpt)
    torch.manual_seed(int(student_cfg.head_init_seed))
    head = build_head(student_cfg.head, backbone.feature_dim, backbone.field_channels,
                      backbone.feature_grid).to(device=device, dtype=torch.float32)
    return Student(backbone, tr, head).to(device)


# ------------------------------------------------------------------ trainable parameters
def lora_named(student):
    tag = f".{LORA_ADAPTER}."
    return sorted(((n, p) for n, p in student.transformer.named_parameters() if tag in n),
                  key=lambda t: t[0])


def head_named(student):
    return sorted(student.head.named_parameters(), key=lambda t: t[0])


def param_groups(student):
    """(head parameters, LoRA parameters), each in name order."""
    return [p for _, p in head_named(student)], [p for _, p in lora_named(student)]


def lora_state(student):
    return {n: p.detach().cpu().clone() for n, p in lora_named(student)}


def load_lora_state(student, sd):
    own = dict(lora_named(student))
    assert set(own) == set(sd), (len(own), len(sd))
    for n, p in own.items():
        p.data.copy_(sd[n].to(p.device, p.dtype))


def make_optimizer(head_p, lora_p, opt_cfg):
    return torch.optim.AdamW([{"params": head_p, "lr": float(opt_cfg.head_lr)},
                              {"params": lora_p, "lr": float(opt_cfg.lora_lr)}],
                             betas=tuple(float(b) for b in opt_cfg.betas), eps=float(opt_cfg.eps),
                             weight_decay=float(opt_cfg.weight_decay))


# ------------------------------------------------------------------ EMA
class EMA:
    """fp32 shadow copies of head + LoRA on the same device, updated after every optimizer step."""

    def __init__(self, student, decay):
        self.decay = decay
        self.names = [n for n, _ in head_named(student)] + [n for n, _ in lora_named(student)]
        self._params = [p for _, p in head_named(student)] + [p for _, p in lora_named(student)]
        self.shadow = [p.detach().clone() for p in self._params]

    @torch.no_grad()
    def update(self):
        d = self.decay
        for s, p in zip(self.shadow, self._params):
            s.mul_(d).add_(p.detach(), alpha=1.0 - d)

    def state_dict(self):
        return {"decay": self.decay, "names": self.names,
                "shadow": [s.cpu().clone() for s in self.shadow]}

    def load_state_dict(self, sd):
        assert sd["names"] == self.names
        for s, v in zip(self.shadow, sd["shadow"]):
            s.copy_(v.to(s.device, s.dtype))


def _trainable(student):
    return [p for _, p in head_named(student)] + [p for _, p in lora_named(student)]


class EmaSwap:
    """Temporarily install the EMA weights, then restore the raw weights and assert bitwise equality.

    Only entered between updates, with no live backward graph."""

    def __init__(self, student, ema):
        self.student, self.ema = student, ema

    def __enter__(self):
        self.saved = [p.detach().clone() for p in _trainable(self.student)]
        with torch.no_grad():
            for p, s in zip(_trainable(self.student), self.ema.shadow):
                p.data.copy_(s.to(p.device, p.dtype))
        return self

    def __exit__(self, *a):
        with torch.no_grad():
            for p, s in zip(_trainable(self.student), self.saved):
                p.data.copy_(s)
        assert all(torch.equal(p.detach(), s) for p, s in zip(_trainable(self.student), self.saved)), \
            "raw weights were not restored bitwise after the EMA evaluation"
        del self.saved
        return False


@torch.no_grad()
def load_weights(student, state, weights="ema"):
    """Install checkpoint weights for inference: the EMA (default) or the raw trained parameters."""
    if weights == "ema":
        named = list(head_named(student)) + list(lora_named(student))
        ema = state["ema"]
        if [n for n, _ in named] != ema["names"]:
            raise ValueError("EMA parameter names/order differ from this architecture")
        for (_, p), v in zip(named, ema["shadow"]):
            if p.shape != v.shape or p.dtype != v.dtype:
                raise ValueError("EMA shape/dtype mismatch")
            p.copy_(v.to(p.device))
    elif weights == "raw":
        student.head.load_state_dict(state["head"], strict=True)
        load_lora_state(student, state["lora"])
    else:
        raise ValueError("weights must be 'ema' or 'raw'")
