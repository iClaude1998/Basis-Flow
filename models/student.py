"""The student: the frozen backbone with LoRA adapters and the trajectory-parameter head.

One evaluation maps (x_t, t, prompt) to q = (v0, a1..a4).  The backbone runs in bf16; the adapters and the head are the
trained parameters and are kept in fp32.  Their moving average (EMA) is what the student is sampled with.
"""
import contextlib

import torch
import torch.nn as nn

from models.head import TrajectoryHead

LORA_ADAPTER = "stage1"          # part of the parameter names in checkpoints and released weights: never change it


class Student(nn.Module):
    def __init__(self, backbone, transformer, head):
        super().__init__()
        self.backbone, self.transformer, self.head = backbone, transformer, head
        self.features = []
        backbone.feature_module(transformer).register_forward_pre_hook(
            lambda module, inputs: self.features.append(inputs[0]))

    def forward(self, x, t, cond):
        """x [n, *latent] in bf16; t: one time, or a list of n times.  -> q [n, 5, *latent] in fp32"""
        self.backbone.predict(self.transformer, x, self.backbone.timestep(t, x.device, len(x)), cond)
        return self.backbone.fields_to_latent(self.head(self.features.pop().float()))


def build_student(backbone, cfg, device, checkpointing=True):
    """The pretrained backbone with new adapters and a new head, each initialised from its own seed."""
    from peft import LoraConfig
    transformer = backbone.load_transformer(device)
    torch.manual_seed(cfg.lora_init_seed)
    transformer.add_adapter(LoraConfig(r=cfg.lora_rank, lora_alpha=cfg.lora_alpha, init_lora_weights="gaussian",
                                       target_modules=backbone.lora_targets), adapter_name=LORA_ADAPTER)
    for name, p in transformer.named_parameters():
        if "lora_" in name:
            p.data = p.data.float()
    if checkpointing:
        transformer.enable_gradient_checkpointing()
    torch.manual_seed(cfg.head_init_seed)
    head = TrajectoryHead(backbone.feature_dim, backbone.field_channels, backbone.feature_grid, **cfg.head)
    return Student(backbone, transformer, head).to(device).eval()        # no part of it behaves differently in training


def trainable(student):
    """({name: parameter} of the head, {name: parameter} of the adapters), each in the order of the names"""
    lora = ((n, p) for n, p in student.transformer.named_parameters() if f".{LORA_ADAPTER}." in n)
    return dict(sorted(student.head.named_parameters())), dict(sorted(lora))


def make_optimizer(student, cfg):
    head, lora = trainable(student)
    return torch.optim.AdamW([{"params": list(head.values()), "lr": cfg.head_lr},
                              {"params": list(lora.values()), "lr": cfg.lora_lr}],
                             betas=tuple(cfg.betas), eps=cfg.eps, weight_decay=cfg.weight_decay)


@torch.no_grad()
def load_weights(student, state, weights="ema"):
    """Install the weights of a checkpoint: ``ema``, or ``raw`` for the trained parameters themselves."""
    if weights == "raw" and "head" not in state:
        raise ValueError("a released weights file holds the EMA weights only")
    head, lora = trainable(student)
    parameters = {**head, **lora}
    values = ({**state["head"], **state["lora"]} if weights == "raw"
              else dict(zip(state["ema"]["names"], state["ema"]["shadow"])))
    if parameters.keys() != values.keys():
        raise ValueError("the checkpoint belongs to a student with other parameters")
    for name, p in parameters.items():
        p.copy_(values[name])


class EMA:
    """Moving average of the trained parameters, updated after every optimizer step."""

    def __init__(self, student, decay):
        head, lora = trainable(student)
        self.decay, self.names = decay, [*head, *lora]
        self.parameters = [*head.values(), *lora.values()]
        self.shadow = [p.detach().clone() for p in self.parameters]

    @torch.no_grad()
    def update(self):
        for s, p in zip(self.shadow, self.parameters):
            s.mul_(self.decay).add_(p, alpha=1.0 - self.decay)

    @contextlib.contextmanager
    def installed(self):
        """The student with the averaged weights; afterwards it has its own ones back."""
        own = [p.detach().clone() for p in self.parameters]
        with torch.no_grad():
            torch._foreach_copy_(self.parameters, self.shadow)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.parameters, own)

    def state_dict(self):
        return {"decay": self.decay, "names": self.names, "shadow": self.shadow}

    def load_state_dict(self, state):
        for s, value in zip(self.shadow, state["shadow"], strict=True):
            s.copy_(value)
