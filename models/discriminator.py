"""SenseFlow VFM discriminator (``ProjectedDiscriminatorPlus``) on a frozen DINOv2 backbone.

Upstream: https://github.com/XingtongGe/SenseFlow @ fafc81b7334eaf7ccf4ced296c25faa412b477ea, vendored
unmodified in ``third_party/SenseFlow``.  The discriminator class is the upstream class, instantiated
with the arguments of the upstream FLUX trainer: DINOv2 ViT-L/14 (pretrained, frozen), hooks
[2,5,8,10,14,19,23] (+ pos_drop -> 8 heads), c_dim 768, conv2d heads, downsample 3, DiffAugment.

Loading adaptations (none changes the architecture or the mathematics):
  * ``senseflow/models/__init__.py`` imports ``clip.py`` (open_clip); the package is registered as a
    stub so that only ``vfmgan.py``, ``vfmgan_utils.py`` and ``diffaug.py`` execute.
  * ``torch_utils.ops.bias_act`` (needs a compiled CUDA plugin) is replaced by a stub that raises if
    called.  It is never called: every FullyConnectedLayer used here is linear.
  * ``senseflow.utils.checkpoint`` is replaced by a non-reentrant activation checkpoint, see below.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import torch
import torch.distributed as dist

SENSEFLOW = Path(__file__).resolve().parents[1] / "third_party" / "SenseFlow"
DINO_NAME = "vit_large_patch14_dinov2.lvd142m"
HOOKS = [2, 5, 8, 10, 14, 19, 23]
C_DIM = 768
DIFFAUG_POLICY = "color,translation,cutout"


def _install_stubs():
    if str(SENSEFLOW) not in sys.path:
        sys.path.append(str(SENSEFLOW))                 # appended: never shadows an installed package
    sf_models = SENSEFLOW / "senseflow" / "models"
    if "senseflow.models" not in sys.modules or not getattr(sys.modules["senseflow.models"], "_stub", False):
        import senseflow  # noqa: F401  (trivial __init__: __version__ only)
        pkg = types.ModuleType("senseflow.models")
        pkg.__path__ = [str(sf_models)]
        pkg._stub = True
        sys.modules["senseflow.models"] = pkg
    for name in ("torch_utils", "torch_utils.ops"):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = []
            sys.modules[name] = m
    if "torch_utils.ops.bias_act" not in sys.modules:
        ba = types.ModuleType("torch_utils.ops.bias_act")

        def bias_act(*a, **k):
            raise RuntimeError("bias_act stub called: a non-linear FullyConnectedLayer was used (not expected)")
        ba.bias_act = bias_act
        sys.modules["torch_utils.ops.bias_act"] = ba
        sys.modules["torch_utils.ops"].bias_act = ba


def _math_attention(func):
    def run(*a):
        from torch.nn.attention import sdpa_kernel, SDPBackend
        with sdpa_kernel(SDPBackend.MATH):
            return func(*a)
    return run


def _checkpoint_nonreentrant(func, inputs, params, flag):
    """Replacement for ``senseflow.utils.checkpoint`` (used by every ViT block of the DINO forward).

    Two changes, neither altering the mathematics of the forward:
      * non-reentrant activation checkpointing (the reentrant default is incompatible with
        torch.autograd.grad under recent torch);
      * on the gradient path only — the student's adversarial step — the block runs under the MATH
        scaled-dot-product-attention backend, in the forward and in the checkpoint recomputation.  The
        fused attention backward kernels are non-deterministic, which breaks bitwise resume equivalence.
    Discriminator updates (no input gradient) keep the fused kernel, whose forward is deterministic."""
    inputs = tuple(inputs)
    needs_grad = torch.is_grad_enabled() and any(torch.is_tensor(t) and t.requires_grad for t in inputs)
    f = _math_attention(func) if needs_grad else func
    if flag:
        return torch.utils.checkpoint.checkpoint(f, *inputs, use_reentrant=False)
    return f(*inputs)


def load_upstream():
    _install_stubs()
    vfm = importlib.import_module("senseflow.models.vfmgan")
    vfu = importlib.import_module("senseflow.models.vfmgan_utils")
    dfa = importlib.import_module("senseflow.models.diffaug")
    vfm.checkpoint = _checkpoint_nonreentrant
    vfu.checkpoint = _checkpoint_nonreentrant
    return vfm, vfu, dfa


def build_discriminator(dino_weights, dev):
    """dino_weights: local ``model.safetensors`` of timm's vit_large_patch14_dinov2.lvd142m."""
    vfm, _, _ = load_upstream()
    import timm
    original = timm.create_model

    def create(name, pretrained=False, **kwargs):
        if pretrained:
            kwargs.setdefault("pretrained_cfg_overlay", {"file": str(dino_weights)})
        return original(name, pretrained=pretrained, **kwargs)
    timm.create_model = create
    try:
        D = vfm.ProjectedDiscriminatorPlus(
            c_dim=C_DIM, diffaug=True, p_crop=0.5, dino_name=DINO_NAME, hooks=list(HOOKS), crop_plan="none",
            use_checkpoint=False, fix_res_dino=False, useatt=False, ret_cls=False, conv2d=True, downsample=3,
            dino_pretrain=True)
    finally:
        timm.create_model = original
    D = D.to(dev)
    D.dino.requires_grad_(False)
    D.train()                                          # upstream train(): DINO forced to eval, heads train
    assert not any(p.requires_grad for p in D.dino.parameters())
    assert all(p.requires_grad for p in D.heads.parameters())
    return D


def head_params(D):
    return [p for _, p in sorted(D.heads.named_parameters(), key=lambda t: t[0])]


def sn_buffers(D):
    return [b for n, b in sorted(D.heads.named_buffers(), key=lambda t: t[0])]


# ------------------------------------------------------------------ forward pieces
def dino_features(D, img01):
    """DINO hooked features of an image in [0,1] (no augmentation), reshaped for the conv2d heads exactly
    as upstream (patch 14)."""
    feats = D.dino(img01)
    _, _, HH, WW = img01.shape
    hh, ww = HH // 14, WW // 14
    return {k: v.reshape(v.shape[0], v.shape[1], hh, ww) for k, v in feats.items()}


def augment(x_pm1, seed, dev):
    """Upstream DiffAugment on x in [-1,1] with a counter-derived seed, in an isolated RNG context (it
    neither consumes nor perturbs the global CPU/CUDA streams)."""
    _, _, dfa = load_upstream()
    with torch.random.fork_rng(devices=[dev]):
        torch.manual_seed(int(seed))
        return dfa.DiffAugment(x_pm1, policy=DIFFAUG_POLICY)


def logits(D, x_pm1, c, ref_feats, aug_seed, dev):
    """Upstream ``ProjectedDiscriminatorPlus.forward(x, c, ref)`` with crop_plan 'none', except that the
    reference features psi(ref) are passed in (computed once per call, without augmentation, exactly as
    upstream computes them).  -> [B, concatenated per-head logits]."""
    x = augment(x_pm1, aug_seed, dev) if (D.diffaug and aug_seed is not None) else x_pm1
    x01 = x.add(1).div(2)
    feats = dino_features(D, x01)
    out = [head(feats[k], c, ref_feats[k]).view(x.size(0), -1) for k, head in D.heads.items()]
    return torch.cat(out, dim=1)


def ref_features(D, ref_pm1):
    with torch.no_grad():
        return dino_features(D, ref_pm1.add(1).div(2))


# ------------------------------------------------------------------ multi-GPU helpers
# The discriminator is not wrapped in DDP (its forward is a loop over heads): spectral-norm buffers are
# broadcast and head gradients averaged by hand.
def broadcast_sn_buffers(D, src=0):
    if dist.is_initialized():
        for b in sn_buffers(D):
            dist.broadcast(b, src=src)


def allreduce_head_grads(D, bucket_mb=256):
    if not dist.is_initialized():
        return
    world = dist.get_world_size()
    params = [p for p in head_params(D) if p.grad is not None]
    bucket, size, cap = [], 0, bucket_mb * 2 ** 20

    def flush(bk):
        if not bk:
            return
        flat = torch.cat([p.grad.reshape(-1) for p in bk])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        flat.div_(world)
        o = 0
        for p in bk:
            n = p.grad.numel()
            p.grad.copy_(flat[o:o + n].view_as(p.grad))
            o += n
    for p in params:
        bucket.append(p)
        size += p.grad.numel() * p.grad.element_size()
        if size >= cap:
            flush(bucket)
            bucket, size = [], 0
    flush(bucket)
