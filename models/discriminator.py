"""The discriminator: trainable heads on the features of a frozen DINOv2 ViT-L/14.

Adapted from SenseFlow (https://github.com/XingtongGe/SenseFlow, commit fafc81b, Apache-2.0) with the settings of its
FLUX trainer, reduced to the parts that run here.  Its feature extraction derives from DPT (MIT) and its augmentation
from data-efficient-gans (BSD-2-Clause); the licenses are in ``third_party/``.

A head judges the features of an image given the prompt's CLIP embedding and the features of the teacher's image.
There are eight heads: one on the patch embedding and one on the output of each block in ``BLOCKS``.
"""
import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.utils import spectral_norm
from torch.utils.checkpoint import checkpoint
from torchvision.transforms.functional import normalize

DINO = "vit_large_patch14_dinov2.lvd142m"
PATCH = 14
BLOCKS = (2, 5, 8, 10, 14, 19, 23)
TEXT_DIM = 768                   # CLIP ViT-L/14


# ------------------------------------------------------------------ heads
class EqualizedLinear(nn.Module):
    """Linear layer whose weight has unit variance and is scaled when it is used."""

    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(outputs, inputs))
        self.bias = nn.Parameter(torch.zeros(outputs))
        self.gain = 1 / math.sqrt(inputs)

    def forward(self, x):
        return torch.addmm(self.bias[None], x, (self.weight * self.gain).t())


class LocalBatchNorm(nn.Module):
    """Batch normalisation with the statistics of the present batch, in training and in evaluation."""

    def __init__(self, channels):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        y = x.reshape(1, *x.shape[:2], -1)                   # [1, batch, channels, positions]
        mean, var = y.mean([1, 3], keepdim=True), y.var([1, 3], keepdim=True, unbiased=False)
        y = (y - mean) / torch.sqrt(var + 1e-5)
        return (y * self.weight[None, :, None] + self.bias[None, :, None]).view(x.shape)


class Residual(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return (self.fn(x) + x) / math.sqrt(2)


def conv(channels, outputs, kernel, stride=1):
    """Convolution with spectral normalisation, which makes one power iteration per forward in train mode."""
    return spectral_norm(nn.Conv2d(channels, outputs, kernel, stride, padding=kernel // 2, padding_mode="circular"))


def block(channels, kernel):
    return nn.Sequential(conv(channels, channels, kernel), LocalBatchNorm(channels), nn.LeakyReLU(0.2, inplace=True))


def trunk(channels):
    """Three convolution blocks, each followed by a downsampling by two."""
    return [block(channels, 1), conv(channels, channels, 3, stride=2),
            Residual(block(channels, 3)), conv(channels, channels, 3, stride=2),
            Residual(block(channels, 3)), conv(channels, channels, 3, stride=2)]


class Head(nn.Module):
    def __init__(self, channels, width=64):
        super().__init__()
        self.main = nn.Sequential(*trunk(channels))
        self.cmapper = EqualizedLinear(TEXT_DIM, width)
        self.refmapper = nn.Sequential(*trunk(channels), conv(channels, width, 1))
        self.cls = conv(channels, width, 1)

    def forward(self, x, text, reference):
        """Projection of the image on the condition.  x, reference [B, C, h, w], text [B, 768] -> [B, 1, h', w']"""
        x = self.cls(self.main(x))
        condition = self.cmapper(text)[:, :, None, None] + self.refmapper(reference)
        return (x * condition).sum(1, keepdim=True) / math.sqrt(x.shape[1])


# ------------------------------------------------------------------ the discriminator
def run_block(vit_block, x):
    """One transformer block.  Where a gradient flows back to the image (the student's adversarial step), attention
    uses the MATH kernel: the backward of the fused kernels is not deterministic."""
    if not x.requires_grad:
        return vit_block(x)
    with sdpa_kernel(SDPBackend.MATH):
        return vit_block(x)


class Discriminator(nn.Module):
    def __init__(self, dino_weights):
        """``dino_weights``: local ``model.safetensors`` of timm's vit_large_patch14_dinov2.lvd142m."""
        super().__init__()
        self.dino = timm.create_model(DINO, pretrained=True, pretrained_cfg_overlay={"file": str(dino_weights)})
        self.dino.eval().requires_grad_(False)
        self.heads = nn.ModuleDict({str(i): Head(self.dino.embed_dim) for i in range(len(BLOCKS) + 1)})

    def head_parameters(self):
        """Everything that is trained."""
        return [p for _, p in sorted(self.heads.named_parameters())]

    def features(self, image):
        """image [B, 3, H, W] in about [-1, 1] -> the eight feature maps [B, C, H // 14, W // 14]"""
        vit, h, w = self.dino, image.shape[2] // PATCH, image.shape[3] // PATCH
        x = normalize(image.add(1).div(2), IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)
        x = torch.cat([vit.cls_token.expand(len(x), -1, -1), vit.patch_embed.proj(x).flatten(2).transpose(1, 2)], 1)
        # the position embedding, resized from its 37 x 37 patches
        grid = vit.pos_embed[:, 1:].unflatten(1, vit.patch_embed.grid_size).permute(0, 3, 1, 2)
        grid = F.interpolate(grid, size=(h, w), mode="bilinear", align_corners=False)
        embedded = x = x + torch.cat([vit.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)], 1)
        outputs = []
        for vit_block in vit.blocks:
            x = checkpoint(run_block, vit_block, x, use_reentrant=False)
            outputs.append(x)
        # every patch token plus the class token, as a map
        return [(y[:, 1:] + y[:, :1]).transpose(1, 2).reshape(len(y), -1, h, w)
                for y in (*(outputs[i] for i in BLOCKS), embedded)]

    def forward(self, image, text, reference, seed):
        """Logits [B, n] of all heads.  ``reference``: features of the teacher's image; ``seed`` of the augmentation."""
        features = self.features(diffaugment(image, seed))
        return torch.cat([head(x, text, r).flatten(1)
                          for head, x, r in zip(self.heads.values(), features, reference)], 1)


# ------------------------------------------------------------------ DiffAugment
def diffaugment(x, seed):
    """Random brightness, saturation, contrast, translation and cutout."""
    n, _, H, W = x.shape
    generator = torch.Generator(x.device).manual_seed(seed)

    def uniform():
        return torch.rand(n, 1, 1, 1, dtype=x.dtype, device=x.device, generator=generator)

    def integers(low, high):
        return torch.randint(low, high + 1, [n, 1, 1], device=x.device, generator=generator)

    def indices(h, w):
        return torch.meshgrid(*(torch.arange(size, device=x.device) for size in (n, h, w)), indexing="ij")

    x = x + (uniform() - 0.5)
    mean = x.mean(1, keepdim=True)
    x = (x - mean) * (uniform() * 2) + mean
    mean = x.mean([1, 2, 3], keepdim=True)
    x = (x - mean) * (uniform() + 0.5) + mean

    # translation by up to an eighth of the side; what comes in at the border is 0
    down, right = (integers(-shift, shift) for shift in (int(H * 0.125 + 0.5), int(W * 0.125 + 0.5)))
    b, i, j = indices(H, W)
    i, j = (i + down + 1).clamp(0, H + 1), (j + right + 1).clamp(0, W + 1)
    x = F.pad(x, [1, 1, 1, 1]).permute(0, 2, 3, 1).contiguous()[b, i, j].permute(0, 3, 1, 2)

    # a window with a fifth of the side is cut out
    h, w = int(H * 0.2 + 0.5), int(W * 0.2 + 0.5)
    top, left = integers(0, H - h % 2), integers(0, W - w % 2)
    b, i, j = indices(h, w)
    mask = torch.ones(n, H, W, dtype=x.dtype, device=x.device)
    mask[b, (i + top - h // 2).clamp(0, H - 1), (j + left - w // 2).clamp(0, W - 1)] = 0
    return (x * mask[:, None]).contiguous()
