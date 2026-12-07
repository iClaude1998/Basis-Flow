"""Trajectory-parameter head.

Reads the backbone's final token features and predicts the five fields ``q = (v0, a1, a2, a3, a4)``:
the coordinate on the constant basis function and the four temporal-basis coefficients.  Together with
the frozen global basis they define the velocity along the whole trajectory, so one evaluation of the
student can be integrated analytically to any later time.

Input   [B, h * w tokens, feature_dim]   fp32; the input of the backbone's own output layer
Output  [B, 5, channels, h, w]

For SANA at 1024 px: 1024 tokens of width 2240 -> [B, 5, 32, 32, 32].
"""
from __future__ import annotations

import torch
import torch.nn as nn

GN_GROUPS = 32
N_FIELDS = 5                    # v0 + four basis coefficients


class ResNeXtBottleneck(nn.Module):
    """1x1 -> grouped 3x3 -> 1x1 with GroupNorm, residual add, SiLU."""

    def __init__(self, outer, bottleneck, groups, last_gamma=0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(outer, bottleneck, 1, bias=False)
        self.gn1 = nn.GroupNorm(GN_GROUPS, bottleneck)
        self.conv2 = nn.Conv2d(bottleneck, bottleneck, 3, stride=1, padding=1,
                               groups=groups, bias=False)
        self.gn2 = nn.GroupNorm(GN_GROUPS, bottleneck)
        self.conv3 = nn.Conv2d(bottleneck, outer, 1, bias=False)
        self.gn3 = nn.GroupNorm(GN_GROUPS, outer)
        self.act = nn.SiLU()
        for conv in (self.conv1, self.conv2, self.conv3):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.gn3.weight, last_gamma)     # 0.1, never 0
        nn.init.zeros_(self.gn3.bias)

    def forward(self, x):
        out = self.act(self.gn1(self.conv1(x)))
        out = self.act(self.gn2(self.conv2(out)))
        out = self.gn3(self.conv3(out))
        return self.act(out + x)


class TrajectoryHead(nn.Module):
    """Stem -> shared blocks -> {v0 blocks -> conv3x3 -> v0}
                                {coefficient blocks -> 4 x conv3x3 -> a1..a4}"""

    def __init__(self, feature_dim, channels, grid, outer=512, bottleneck=128, groups=1, n_shared=6,
                 n_v=2, n_coef=6, final_std=1e-3):
        super().__init__()
        self.cfg = dict(outer=outer, bottleneck=bottleneck, groups=groups,
                        n_shared=n_shared, n_v=n_v, n_coef=n_coef)
        self.grid = tuple(int(g) for g in grid)              # (h, w) layout of the tokens
        self.stem_lin = nn.Linear(feature_dim, outer)
        self.stem_gn = nn.GroupNorm(GN_GROUPS, outer)
        self.act = nn.SiLU()
        mk = lambda n: nn.Sequential(*[ResNeXtBottleneck(outer, bottleneck, groups)
                                       for _ in range(n)])
        self.shared = mk(n_shared)
        self.v_trunk = mk(n_v)
        self.coef_trunk = mk(n_coef)
        self.out_v = nn.Conv2d(outer, channels, 3, padding=1)
        self.out_a = nn.ModuleList([nn.Conv2d(outer, channels, 3, padding=1) for _ in range(4)])
        nn.init.kaiming_normal_(self.stem_lin.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.stem_lin.bias)
        for conv in [self.out_v, *self.out_a]:
            nn.init.normal_(conv.weight, mean=0.0, std=final_std)
            nn.init.zeros_(conv.bias)

    def forward(self, features):                             # [B, h*w, feature_dim]
        B = features.shape[0]
        x = self.stem_lin(features).transpose(1, 2).reshape(B, -1, *self.grid)
        x = self.act(self.stem_gn(x))
        x = self.shared(x)
        v = self.out_v(self.v_trunk(x))
        c = self.coef_trunk(x)
        a = [conv(c) for conv in self.out_a]
        return torch.stack([v, *a], dim=1)                   # [B,5,channels,h,w]


def build_head(head_cfg, feature_dim, channels, grid):
    """``feature_dim``, ``channels`` and ``grid`` come from the backbone; the rest is the recipe."""
    return TrajectoryHead(int(feature_dim), int(channels), grid,
                          outer=int(head_cfg.outer), bottleneck=int(head_cfg.bottleneck),
                          groups=int(head_cfg.groups), n_shared=int(head_cfg.n_shared),
                          n_v=int(head_cfg.n_v), n_coef=int(head_cfg.n_coef))
