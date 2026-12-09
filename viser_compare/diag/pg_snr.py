"""Signal-to-noise of the on-policy policy gradient around the SFT policy, as a function of the exploration std.

For each sigma: the SFT chunk plus Gaussian noise of std sigma on the executed part (= train_resppo.py at its zero
init). V(s_priv) is fitted on one batch of episodes; two further batches give advantages (Monte-Carlo return - V, and
GAE lambda 0.5) and, per batch, the action-space policy gradient direction at each decision, A eps / sigma. Reported:
  cos_halves  cosine between the two batches' gradients of the residual head's last layer (1 = no noise, 0 = noise)
  t_td3       t-statistic of mean(A (eps . d_td3 / |d_td3|)): does the PG agree with the trained TD3 residual's
              correction d_td3(s)? (|t| > 2: the batch resolves the direction)
Usage: diag/pg_snr.py <Task> <D> [sigmas...]
"""
import argparse
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import GAMMA, ValueModel, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.rollout import Rollout  # noqa: E402
from train_rl import Actor, Residual  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("demos")
ap.add_argument("sigmas", nargs="*", type=float, default=[0.03, 0.1, 0.3])
ap.add_argument("--episodes", type=int, default=200)
ap.add_argument("--dense-shaping", type=float, default=0.0)
ap.add_argument("--lams", type=float, nargs="+", default=[1.0, 0.5])
a = ap.parse_args()
R = ROOT / "rl_runs" / "fp"
base, _ = PolicyAgent.load(R / f"{a.task}_bc_d{a.demos}_h0_s0/ckpt_50000.pt")
base.policy.eval().requires_grad_(False)
policy, E = base.policy, EXEC_STEPS * ACT_DIM
feat_dim = policy.field.net.inp.in_features - policy.act_dim - 64
res_ck = torch.load(R / f"{a.task}_residual_d{a.demos}_h0_s0/last.pt", weights_only=False)
td3 = Residual(base, base.norms["priv"]["lo"].shape[0], Namespace(**res_ck["args"]))
td3.actor.load_state_dict(res_ck["actor"])
priv_norm = Normalizer.from_state_dict(base.norms["priv"])
rollout = Rollout(f"{a.task}-v1", 50, dense=a.dense_shaping > 0)
g = GAMMA ** EXEC_STEPS


def collect(sigma, seed):
    @torch.no_grad()
    def act(raw, t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = policy.features(base.obs_batch(raw)).float()
            x = policy.sample(None, feat=f).float()
        eps = torch.randn(len(f), E, device="cuda")
        y = torch.cat([x[:, :E] + sigma * eps, x[:, E:]], -1)
        return base.act_norm.inv(y.view(len(y), -1, ACT_DIM)).clamp(-1, 1), torch.cat([f, x[:, :E], eps], -1)

    res = rollout.run(act, a.episodes, seed=seed, exec_steps=EXEC_STEPS, record=True, record_images=False)
    ex, priv, mc, r, done = [], [], [], [], []
    for tr in res["trajs"]:
        c = chunk_transitions(tr, shaping=a.dense_shaping)
        ex.append(torch.as_tensor(tr["extra"]))
        priv.append(torch.as_tensor(c["priv"]))
        rr = c["reward"]
        ret = np.zeros_like(rr)
        acc = 0.0
        for i in range(len(rr) - 1, -1, -1):
            acc = rr[i] + g * acc
            ret[i] = acc
        mc.append(torch.as_tensor(ret))
        r.append(torch.as_tensor(rr))
        d = torch.zeros(len(rr))
        d[-1] = 1
        done.append(d)
    ex, mc, r, done = (torch.cat(v).cuda() for v in (ex, mc, r, done))
    return dict(feat=ex[:, :feat_dim], base=ex[:, feat_dim:feat_dim + E], eps=ex[:, -E:],
                priv=priv_norm(torch.cat(priv).cuda()), mc=mc, r=r, done=done, succ=float(res["success"].mean()))


def advantages(b, value, lam):
    with torch.no_grad():
        v = value(b["priv"])
        if lam == 1.0:
            return b["mc"] - v
        vn = torch.cat([v[1:], v[-1:]])
        delta = b["r"] + g * (1 - b["done"]) * vn - v
        adv, last = torch.zeros_like(delta), 0.0
        for i in range(len(delta) - 1, -1, -1):
            last = delta[i] + g * lam * (1 - b["done"][i]) * last
            adv[i] = last
        return adv


def head_grad(b, A, sigma):
    """Gradient of mean(A logp) w.r.t. the last layer of a zero-initialized residual head (mean 0 = SFT)."""
    head = Actor(feat_dim + E, E, 0.1, stochastic=False).cuda()
    inp = torch.cat([b["feat"], b["base"]], -1)
    mu = head(inp)[0]
    d = sigma * b["eps"]
    lp = (-0.5 * ((d - mu) / sigma) ** 2).sum(-1)
    (A * lp).mean().backward()
    return torch.cat([p.grad.flatten() for p in head.net.out.parameters() if p.grad is not None])


for sigma in a.sigmas:
    torch.manual_seed(1)
    bc, b1, b2 = (collect(sigma, 9 * 10 ** 7 + k * 10 ** 5 + int(sigma * 1000) * 10 ** 3) for k in range(3))
    value = ValueModel(bc["priv"].shape[1]).cuda()
    value.fit(bc["priv"], bc["mc"], steps=3000)
    for lam in a.lams:
        A1, A2 = advantages(b1, value, lam), advantages(b2, value, lam)
        torch.manual_seed(0)
        g1 = head_grad(b1, (A1 - A1.mean()) / A1.std(), sigma)
        torch.manual_seed(0)
        g2 = head_grad(b2, (A2 - A2.mean()) / A2.std(), sigma)
        cos = torch.nn.functional.cosine_similarity(g1, g2, 0).item()
        ts = []
        for b, A in ((b1, A1), (b2, A2)):
            with torch.no_grad():
                dt = td3.actor(torch.cat([b["feat"], b["base"]], -1))[0]
                proj = (b["eps"] * dt).sum(-1) / dt.norm(dim=-1).clamp(min=1e-8)
                s = (A - A.mean()) / A.std() * proj
                ts.append((s.mean() / (s.std() / len(s) ** 0.5)).item())
        ev = 1 - (b1["mc"] - value(b1["priv"]).detach()).var().item() / b1["mc"].var().item()
        print(f"dense {a.dense_shaping} sigma {sigma:.3f} lam {lam}: collect_success {np.mean([b1['succ'], b2['succ']]):.3f}  "
              f"decisions {len(A1)}  value_ev {ev:.3f}  cos_halves {cos:+.3f}  t_td3 {ts[0]:+.2f} / {ts[1]:+.2f}",
              flush=True)
