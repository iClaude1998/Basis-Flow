"""The trajectory-parameter head.

It reads the token features that enter the backbone's own output layer and predicts the five fields q = (v0, a1..a4):
the velocity at the current time and the coefficients of the four temporal basis functions.  For SANA at 1024 px, 1024
tokens of width 2240 become q [n, 5, 32, 32, 32].
"""
import torch
import torch.nn as nn


def norm(channels):
    return nn.GroupNorm(32, channels)


class Bottleneck(nn.Module):
    def __init__(self, outer, bottleneck, groups):
        super().__init__()
        self.conv1 = nn.Conv2d(outer, bottleneck, 1, bias=False)
        self.gn1 = norm(bottleneck)
        self.conv2 = nn.Conv2d(bottleneck, bottleneck, 3, padding=1, groups=groups, bias=False)
        self.gn2 = norm(bottleneck)
        self.conv3 = nn.Conv2d(bottleneck, outer, 1, bias=False)
        self.gn3 = norm(outer)
        self.act = nn.SiLU()
        for conv in (self.conv1, self.conv2, self.conv3):
            nn.init.kaiming_normal_(conv.weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.gn3.weight, 0.1)

    def forward(self, x):
        y = self.act(self.gn1(self.conv1(x)))
        y = self.act(self.gn2(self.conv2(y)))
        return self.act(self.gn3(self.conv3(y)) + x)


class TrajectoryHead(nn.Module):
    """stem -> shared blocks -> blocks of v0 -> v0
                             -> blocks of the coefficients -> a1, a2, a3, a4"""

    def __init__(self, feature_dim, channels, grid, outer, bottleneck, groups, n_shared, n_v, n_coef):
        super().__init__()

        def blocks(n):
            return nn.Sequential(*(Bottleneck(outer, bottleneck, groups) for _ in range(n)))
        self.grid = grid                                     # (h, w) of the tokens
        self.stem_lin = nn.Linear(feature_dim, outer)
        self.stem_gn = norm(outer)
        self.act = nn.SiLU()
        self.shared = blocks(n_shared)
        self.v_trunk = blocks(n_v)
        self.coef_trunk = blocks(n_coef)
        self.out_v = nn.Conv2d(outer, channels, 3, padding=1)
        self.out_a = nn.ModuleList(nn.Conv2d(outer, channels, 3, padding=1) for _ in range(4))
        nn.init.kaiming_normal_(self.stem_lin.weight, mode="fan_in", nonlinearity="relu")
        nn.init.zeros_(self.stem_lin.bias)
        for conv in (self.out_v, *self.out_a):
            nn.init.normal_(conv.weight, std=1e-3)
            nn.init.zeros_(conv.bias)

    def forward(self, features):
        """[n, h * w, feature_dim] -> [n, 5, channels, h, w]"""
        x = self.stem_lin(features).transpose(1, 2).unflatten(2, self.grid)
        x = self.shared(self.act(self.stem_gn(x)))
        v0, coefficients = self.out_v(self.v_trunk(x)), self.coef_trunk(x)
        return torch.stack([v0, *(conv(coefficients) for conv in self.out_a)], dim=1)
