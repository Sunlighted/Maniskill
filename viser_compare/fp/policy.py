"""Flow-matching action-chunk policy (PyTorch port of ocbench/impls/agents/{fbc,history_fbc,binary_advc}.py).

Observation: two 128 px cameras (IMPALA encoders) + normalized proprio [+ proprio history]. Optional condition input
(binary advantage indicator for RECAP-style training; index 2 = unconditional, for classifier-free guidance).
"""
import copy

import torch
from torch import nn

from .data import random_shift
from .nets import ImpalaEncoder, VectorField


class FlowPolicy(nn.Module):
    def __init__(self, prop_dim, act_dim, history_dim=0, num_conditions=0, width=1024, depth=4, flow_steps=10,
                 betas=(1.0, 1.5)):
        super().__init__()
        self.enc = ImpalaEncoder()
        self.cond = nn.Embedding(num_conditions + 1, 64) if num_conditions else None
        self.field = VectorField(self.enc.out_dim + prop_dim + history_dim, act_dim, 64 if num_conditions else 0,
                                 width, depth)
        self.act_dim, self.flow_steps, self.betas = act_dim, flow_steps, betas
        self.hparams = dict(prop_dim=prop_dim, act_dim=act_dim, history_dim=history_dim,
                            num_conditions=num_conditions, width=width, depth=depth, flow_steps=flow_steps,
                            betas=betas)

    def features(self, batch, augment=False):
        imgs = random_shift(batch["imgs"]) if augment else batch["imgs"]
        parts = [self.enc(imgs), batch["proprio"]] + ([batch["history"]] if "history" in batch else [])
        return torch.cat(parts, -1)

    def _cond(self, c, n, device):
        if self.cond is None:
            return None
        if c is None:
            c = torch.full((n,), self.cond.num_embeddings - 1, device=device)  # unconditional
        return self.cond(c)

    def sample_t(self, n, device):
        u = torch.rand(n, 1, device=device)
        return 1 - (1 - u) ** (1 / self.betas[1])  # Beta(1, b) by inverse CDF

    def loss(self, batch, cond=None, weights=None, augment=True):
        """Flow-matching BC loss; cond: (B,) long condition ids (or None); weights: (B,) per-sample weights."""
        x1 = batch["actions"]
        feat = self.features(batch, augment)
        x0 = torch.randn_like(x1)
        t = self.sample_t(len(x1), x1.device)
        xt = (1 - t) * x0 + t * x1
        pred = self.field(feat, xt, t, self._cond(cond, len(x1), x1.device))
        err = ((pred - (x1 - x0)) ** 2).mean(-1)
        return (err * weights).sum() / weights.sum().clamp(min=1e-6) if weights is not None else err.mean()

    @torch.no_grad()
    def sample(self, batch, noise=None, cond=None, cfg=None, feat=None):
        """Euler integration of the flow from noise (B, act_dim) to normalized action chunks.

        cfg: classifier-free guidance weight w (v = v_uncond + w (v_cond - v_uncond)); needs cond.
        """
        feat = self.features(batch) if feat is None else feat
        n = len(feat)
        x = torch.randn(n, self.act_dim, device=feat.device) if noise is None else noise
        c = self._cond(cond, n, feat.device)
        cu = self._cond(None, n, feat.device) if cfg is not None else None
        for i in range(self.flow_steps):
            t = torch.full((n, 1), i / self.flow_steps, device=feat.device)
            v = self.field(feat, x, t, c)
            if cfg is not None:
                vu = self.field(feat, x, t, cu)
                v = vu + cfg * (v - vu)
            x = x + v / self.flow_steps
        return x


class EMA:
    def __init__(self, model, decay=0.999):
        self.model, self.decay = copy.deepcopy(model).eval(), decay
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for pe, p in zip(self.model.parameters(), model.parameters()):
            pe.lerp_(p, 1 - self.decay)
        for be, b in zip(self.model.buffers(), model.buffers()):
            be.copy_(b)
