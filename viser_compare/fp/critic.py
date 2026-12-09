"""Privileged critics (they read the simulator state, never the cameras) and chunk-level replay for the methods built
on the flow policy.

Reward is sparse: 1 at the first success step, where episodes end (demos and rollouts are cut there); failed
episodes end by the time limit and are bootstrapped. Per-step discount GAMMA; a chunk transition (EXEC_STEPS control
steps) is discounted by GAMMA ** EXEC_STEPS.
"""
import copy

import numpy as np
import torch
from torch.nn import functional as F

from .agent import ACT_DIM, EXEC_STEPS
from .nets import ValueNet

GAMMA = 0.99


def mc_returns(traj, gamma=GAMMA):
    """Per-step discounted return of a trajectory cut at its first success: gamma ** (steps to success) or 0."""
    T = len(traj["actions"])
    if not traj["success"].any():
        return np.zeros(T, np.float32)
    return (gamma ** np.arange(T - 1, -1, -1)).astype(np.float32)


class ValueModel(torch.nn.Module):
    """V(privileged state), regressed on Monte-Carlo returns of all data (the RECAP value function)."""

    def __init__(self, priv_dim, n=2, width=512, depth=3):
        super().__init__()
        self.net = ValueNet(priv_dim, n, width, depth)

    def forward(self, s):
        return self.net(s)[..., 0].mean(0)

    def fit(self, priv, returns, steps=20_000, batch=1024, lr=3e-4, log=None):
        opt = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=1e-4)
        for k in range(steps):
            i = torch.randint(len(priv), (batch,), device=priv.device)
            loss = F.mse_loss(self.net(priv[i])[..., 0], returns[i].expand(len(self.net.nets), -1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if log and (k + 1) % 5000 == 0:
                log(f"value step {k + 1}: mse {loss.item():.4f}")
        return self


@torch.no_grad()
def nstep_advantages(value, traj, priv_norm, n=16, gamma=GAMMA):
    """A_t = sum_{k<n} gamma^k r_{t+k} + gamma^n V(s_{t+n}) - V(s_t), with V(s) of the success state = 0 (terminal)
    and time-limit truncation bootstrapped from the last frame."""
    dev = next(value.parameters()).device
    v = value(priv_norm(torch.as_tensor(traj["priv"], device=dev))).cpu().numpy()  # (T+1,)
    T, succ = len(traj["actions"]), bool(traj["success"].any())
    t = np.arange(T)
    end = np.minimum(t + n, T)
    if succ:
        v[T] = 0.0
    ret = np.where(succ & (end == T), gamma ** (T - 1 - t), 0.0) + np.where(succ & (end == T), 0.0,
                                                                              gamma ** (end - t) * v[end])
    return (ret - v[:T]).astype(np.float32)


class QModel(torch.nn.Module):
    """Q(privileged state, input) ensemble with a Polyak target; the input is an executed action chunk (or, for DSRL,
    the policy's noise)."""

    def __init__(self, priv_dim, in_dim, n=2, width=512, depth=3, tau=0.005):
        super().__init__()
        self.net = ValueNet(priv_dim + in_dim, n, width, depth)
        self.target = copy.deepcopy(self.net).requires_grad_(False)
        self.tau = tau

    def forward(self, s, a, target=False):
        """(n, B) ensemble values."""
        return (self.target if target else self.net)(torch.cat([s, a], -1))[..., 0]

    @torch.no_grad()
    def update_target(self):
        for pt, p in zip(self.target.parameters(), self.net.parameters()):
            pt.lerp_(p, self.tau)

    def td_loss(self, b, next_in, gamma=GAMMA ** EXEC_STEPS, reduce="min"):
        """b: priv, inp, reward, done, next_priv; next_in: input chosen at the next state by the current actor."""
        with torch.no_grad():
            qn = self(b["next_priv"], next_in, target=True)
            qn = qn.min(0).values if reduce == "min" else qn.mean(0)
            y = b["reward"] + gamma * (1 - b["done"]) * qn
        return F.mse_loss(self(b["priv"], b["inp"]), y.expand(len(self.net.nets), -1))


def hold_pad(a, n):
    """Pad an action sequence (k, 7) to n steps with zero arm motion and the last gripper command."""
    if len(a) >= n:
        return a[:n]
    h = np.zeros((n - len(a), a.shape[1]), a.dtype)
    h[:, -1] = a[-1, -1]
    return np.concatenate([a, h])


def chunk_transitions(traj, exec_steps=EXEC_STEPS, shaping=0.0):
    """Chunk-level transitions of a trajectory: one per policy decision t = 0, exec_steps, ...

    Returns dict of numpy arrays (K, ...): t, priv, act (K, exec_steps * 7, executed actions, hold-padded),
    next_priv, reward, done (+ extra rows if the trajectory recorded them).
    shaping: add potential-based shaping shaping * (gamma^exec_steps phi(s') - phi(s)) with the recorded dense reward
    phi (traj["phi"]) as potential and phi = 0 at the episode's last state, so the optimal policy is unchanged.
    """
    T = len(traj["actions"])
    succ = bool(traj["success"].any())
    ts = np.arange(0, T, exec_steps)
    nxt = np.minimum(ts + exec_steps, T)
    last = nxt == T
    out = dict(t=ts, priv=traj["priv"][ts], next_priv=traj["priv"][nxt],
               act=np.stack([hold_pad(traj["actions"][t:t + exec_steps], exec_steps).reshape(-1) for t in ts]),
               reward=(last & succ).astype(np.float32), done=(last & succ).astype(np.float32))
    if shaping:
        phi = traj["phi"]
        out["reward"] = out["reward"] + shaping * (
            GAMMA ** exec_steps * phi[nxt] * (1 - last) - phi[ts]).astype(np.float32)
    if "extra" in traj:
        out["extra"] = traj["extra"][:len(ts)]
    return out


class Replay:
    """FIFO buffer of named tensors; big ones (images) in pinned CPU memory, sampled batches moved to `device`."""

    def __init__(self, capacity, device="cuda"):
        self.capacity, self.device = capacity, device
        self.data, self.size, self.ptr = {}, 0, 0

    def add(self, **batch):
        n = len(next(iter(batch.values())))
        if not self.data:
            for k, v in batch.items():
                v = torch.as_tensor(v)
                big = v[0].numel() * v.element_size() * self.capacity > 2 ** 31
                buf = torch.zeros((self.capacity, *v.shape[1:]), dtype=v.dtype)
                self.data[k] = buf.pin_memory() if big else buf.to(self.device)
        idx = (self.ptr + torch.arange(n)) % self.capacity
        for k, v in batch.items():
            d = self.data[k]
            d[idx.to(d.device)] = torch.as_tensor(v).to(d.device, d.dtype)
        self.ptr = (self.ptr + n) % self.capacity
        self.size = min(self.size + n, self.capacity)

    def sample(self, batch_size):
        i = torch.randint(self.size, (batch_size,))
        return {k: v[i.to(v.device)].to(self.device, non_blocking=True) for k, v in self.data.items()}


def act_norm_chunk(act_norm, a):
    """Normalize a flat (B, k * 7) executed chunk with the policy's per-dimension action normalizer."""
    return act_norm(a.view(len(a), -1, ACT_DIM)).flatten(1)
