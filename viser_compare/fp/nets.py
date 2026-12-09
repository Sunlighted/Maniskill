"""Networks shared by every flow-policy method (PyTorch ports of ocbench/impls/utils/{encoders,networks}.py)."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class ResnetStack(nn.Module):
    def __init__(self, cin, cout, num_blocks):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(), nn.Conv2d(cout, cout, 3, padding=1))
            for _ in range(num_blocks))

    def forward(self, x):
        x = F.max_pool2d(self.conv(x), 3, stride=2, padding=1)
        for b in self.blocks:
            x = x + b(x)
        return x


class ImpalaEncoder(nn.Module):
    """IMPALA CNN + LayerNorm + MLP, one per camera; returns the concatenated camera features."""

    def __init__(self, num_cams=2, res=128, stack_sizes=(16, 32, 32), num_blocks=2, out_dim=256):
        super().__init__()
        self.cams = nn.ModuleList()
        for _ in range(num_cams):
            layers, c = [], 3
            for s in stack_sizes:
                layers.append(ResnetStack(c, s, num_blocks))
                c = s
            flat = c * math.ceil(res / 2 ** len(stack_sizes)) ** 2
            self.cams.append(nn.Sequential(*layers, nn.ReLU(), nn.Flatten(), nn.LayerNorm(flat),
                                           nn.Linear(flat, out_dim), nn.GELU(), nn.LayerNorm(out_dim)))
        self.out_dim = num_cams * out_dim

    def forward(self, imgs):
        """imgs: list of (B, H, W, 3) uint8 tensors, one per camera."""
        return torch.cat([enc(im.permute(0, 3, 1, 2).float() / 255) for enc, im in zip(self.cams, imgs)], -1)


class ResMLP(nn.Module):
    """Residual MLP (pre-LayerNorm blocks)."""

    def __init__(self, din, dout, width=1024, depth=4):
        super().__init__()
        self.inp = nn.Linear(din, width)
        self.blocks = nn.ModuleList(nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.GELU(),
                                                  nn.Linear(4 * width, width)) for _ in range(depth))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dout))

    def forward(self, x):
        x = self.inp(x)
        for b in self.blocks:
            x = x + b(x)
        return self.out(x)


def time_features(t):
    """OCBench's flow-time embedding: sin / cos at frequencies 1..32."""
    f = torch.arange(1, 33, device=t.device, dtype=t.dtype)
    return torch.cat([torch.sin(t * f * math.pi), torch.cos(t * f * math.pi)], -1)


class VectorField(nn.Module):
    """v(obs features, noisy action chunk, t[, condition embedding])."""

    def __init__(self, obs_dim, act_dim, cond_dim=0, width=1024, depth=4):
        super().__init__()
        self.net = ResMLP(obs_dim + act_dim + 64 + cond_dim, act_dim, width, depth)

    def forward(self, feat, x, t, cond=None):
        inp = [feat, x, time_features(t)] + ([cond] if cond is not None else [])
        return self.net(torch.cat(inp, -1))


class ValueNet(nn.Module):
    """MLP head for critics: V(s) or Q(s, a); ensembles via n."""

    def __init__(self, din, n=2, width=512, depth=3, dout=1):
        super().__init__()
        self.nets = nn.ModuleList(ResMLP(din, dout, width, depth) for _ in range(n))

    def forward(self, x):
        return torch.stack([net(x) for net in self.nets])
