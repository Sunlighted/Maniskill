"""Online RL on top of a frozen SFT flow policy in variant A, with an asymmetric (privileged-state) critic (4a):

  dsrl      DSRL: a SAC actor picks the flow policy's initial noise w; Q(s_priv, w)
  residual  residual RL (also our RL-Token analogue): a TD3 actor adds a bounded correction to the executed chunk;
            Q(s_priv, a)

The actors read the frozen SFT features (camera encoder + proprio [+ history]) and are deployed without the critic.

Usage: train_rl.py <Task>-v1 --method dsrl --sft rl_runs/fp/<run>/ckpt_50000.pt [--iters 200]
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import QModel, Replay, act_norm_chunk, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.nets import ResMLP  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402

COLLECT_SEED = 3 * 10 ** 7


class Actor(nn.Module):
    """Tanh-squashed Gaussian (or deterministic) head on frozen features; zero-initialized mean."""

    def __init__(self, din, dout, bound, width=512, depth=2, stochastic=True):
        super().__init__()
        self.net = ResMLP(din, 2 * dout if stochastic else dout, width, depth)
        nn.init.zeros_(self.net.out[1].weight)
        nn.init.zeros_(self.net.out[1].bias)
        self.bound, self.stochastic, self.dout = bound, stochastic, dout

    def forward(self, x, deterministic=False):
        """Returns (sample in [-bound, bound], log-prob or None)."""
        h = self.net(x)
        if not self.stochastic:
            return self.bound * torch.tanh(h), None
        mu, log_std = h.chunk(2, -1)
        if deterministic:
            return self.bound * torch.tanh(mu), None
        log_std = log_std.clamp(-5, 1)
        u = mu + log_std.exp() * torch.randn_like(mu)
        logp = (-0.5 * ((u - mu) / log_std.exp()) ** 2 - log_std - 0.5 * math.log(2 * math.pi)).sum(-1)
        logp = logp - (2 * (math.log(2) - u - F.softplus(-2 * u))).sum(-1)  # tanh correction
        return self.bound * torch.tanh(u), logp


class Method:
    """Shared pieces: frozen base policy features, critic, buffer, the act function used for rollouts."""

    def __init__(self, base, priv_dim, a):
        self.base, self.a = base, a
        self.feat_dim = base.policy.field.net.inp.in_features - base.policy.act_dim - 64
        self.priv_norm = Normalizer.from_state_dict(base.norms["priv"])
        self.chunk_dim = base.policy.act_dim  # 16 * 7 normalized
        self.exec_dim = EXEC_STEPS * ACT_DIM

    @torch.no_grad()
    def feats(self, raw):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.base.policy.features(self.base.obs_batch(raw)).float()

    def to_raw(self, chunk_norm):
        return self.base.act_norm.inv(chunk_norm.view(len(chunk_norm), -1, ACT_DIM)).clamp(-1, 1)


class DSRL(Method):
    def __init__(self, base, priv_dim, a):
        super().__init__(base, priv_dim, a)
        self.inp_dim = self.chunk_dim
        self.actor = Actor(self.feat_dim, self.chunk_dim, a.noise_bound).cuda()
        self.q = QModel(priv_dim, self.inp_dim).cuda()
        self.log_alpha = torch.tensor(math.log(a.alpha), device="cuda", requires_grad=True)
        self.target_ent = -a.target_ent_frac * self.chunk_dim
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=a.lr)
        self.opt_q = torch.optim.Adam(self.q.net.parameters(), lr=a.lr)
        self.opt_al = torch.optim.Adam([self.log_alpha], lr=a.lr)

    def act_fn(self, deterministic=False, base_noise=False):
        @torch.no_grad()
        def act(raw, t):
            f = self.feats(raw)
            w = (torch.randn(len(f), self.chunk_dim, device="cuda").clamp(-self.a.noise_bound, self.a.noise_bound)
                 if base_noise else self.actor(f, deterministic)[0])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = self.base.policy.sample(None, noise=w, feat=f)
            return self.to_raw(x.float()), torch.cat([f, w], -1)

        return act

    def split_extra(self, ex):
        """recorded extra -> (actor input, critic input recorded at collection or None)"""
        return ex[:, :self.feat_dim], ex[:, self.feat_dim:]

    def update(self, b):
        a, alpha = self.a, self.log_alpha.exp().detach()
        with torch.no_grad():
            wn, logpn = self.actor(b["next_feat"])
        qloss = self.q.td_loss(b, wn)  # entropy-free backup (DSRL-SAC uses the soft one; both work here)
        self.opt_q.zero_grad(set_to_none=True)
        qloss.backward()
        self.opt_q.step()
        w, logp = self.actor(b["feat"])
        aloss = (alpha * logp - self.q(b["priv"], w).mean(0)).mean()
        self.opt_a.zero_grad(set_to_none=True)
        aloss.backward()
        self.opt_a.step()
        alloss = -(self.log_alpha * (logp.detach() + self.target_ent)).mean()
        self.opt_al.zero_grad(set_to_none=True)
        alloss.backward()
        self.opt_al.step()
        self.q.update_target()
        return dict(q_loss=qloss.item(), actor_loss=aloss.item(), alpha=alpha.item())


class Residual(Method):
    def __init__(self, base, priv_dim, a, feat_dim=None):
        """feat_dim: the actor's observation size when a subclass feeds it something else than the frozen SFT
        features (bl_vla_residual.ObjPoseResidual)."""
        super().__init__(base, priv_dim, a)
        self.feat_dim = feat_dim or self.feat_dim
        self.inp_dim = self.exec_dim
        self.actor = Actor(self.feat_dim + self.exec_dim, self.exec_dim, a.res_scale, stochastic=False).cuda()
        self.actor_t = Actor(self.feat_dim + self.exec_dim, self.exec_dim, a.res_scale, stochastic=False).cuda()
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.q = QModel(priv_dim, self.inp_dim).cuda()
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=a.lr)
        self.opt_q = torch.optim.Adam(self.q.net.parameters(), lr=a.lr)
        self.n_updates = 0

    def act_fn(self, deterministic=False, base_noise=False):
        @torch.no_grad()
        def act(raw, t):
            f = self.feats(raw)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = self.base.policy.sample(None, feat=f).float()
            base_exec = x[:, :self.exec_dim]
            d = torch.zeros_like(base_exec) if base_noise else self.actor(torch.cat([f, base_exec], -1))[0]
            if not deterministic and not base_noise:
                d = d + self.a.expl_noise * self.a.res_scale * torch.randn_like(d)
            x = torch.cat([base_exec + d, x[:, self.exec_dim:]], -1)
            return self.to_raw(x), torch.cat([f, base_exec], -1)

        return act

    def split_extra(self, ex):
        return ex, None

    def update(self, b):
        a = self.a
        with torch.no_grad():
            nb = b["next_feat"][:, self.feat_dim:]
            d = self.actor_t(b["next_feat"])[0]
            d = d + (0.2 * a.res_scale * torch.randn_like(d)).clamp(-0.5 * a.res_scale, 0.5 * a.res_scale)
            an = nb + d
        qloss = self.q.td_loss(b, an)
        self.opt_q.zero_grad(set_to_none=True)
        qloss.backward()
        self.opt_q.step()
        out = dict(q_loss=qloss.item())
        self.n_updates += 1
        if self.n_updates % 2 == 0:
            base_exec = b["feat"][:, self.feat_dim:]
            d = self.actor(b["feat"])[0]
            aloss = -self.q(b["priv"], base_exec + d).mean() + a.res_l2 * (d / a.res_scale).pow(2).mean()
            self.opt_a.zero_grad(set_to_none=True)
            aloss.backward()
            self.opt_a.step()
            with torch.no_grad():
                for pt, p in zip(self.actor_t.parameters(), self.actor.parameters()):
                    pt.lerp_(p, self.q.tau)
            out["actor_loss"] = aloss.item()
        self.q.update_target()
        return out


def add_transitions(m, buf, trajs):
    """Chunk transitions with normalized privileged states; inp = what the critic scores (w or executed chunk)."""
    n = 0
    for tr in trajs:
        c = chunk_transitions(tr)
        ex = torch.as_tensor(tr["extra"], device="cuda")
        K = len(c["t"])
        feat, w = m.split_extra(ex)
        inp = w if w is not None else act_norm_chunk(m.base.act_norm, torch.as_tensor(c["act"], device="cuda"))
        # last chunk of a time-limit failure: no next decision recorded -> treated as terminal with reward 0
        nxt = torch.cat([feat[1:], feat[-1:]])
        done = torch.as_tensor(c["done"], device="cuda")
        done[-1] = 1.0
        buf.add(priv=m.priv_norm(torch.as_tensor(c["priv"], device="cuda")),
                next_priv=m.priv_norm(torch.as_tensor(c["next_priv"], device="cuda")),
                inp=inp, feat=feat, next_feat=nxt, reward=torch.as_tensor(c["reward"], device="cuda"), done=done)
        n += K
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--method", required=True, choices=["dsrl", "residual"])
    ap.add_argument("--sft", required=True)
    ap.add_argument("--iters", type=int, default=200, help="collection iterations (one batch of --envs episodes each)")
    ap.add_argument("--warmup", type=int, default=4, help="iterations collected with the unmodified base policy")
    ap.add_argument("--utd", type=float, default=1.0, help="gradient updates per new chunk transition")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--noise-bound", type=float, default=1.5, help="DSRL: |w| bound")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--target-ent-frac", type=float, default=0.5)
    ap.add_argument("--res-scale", type=float, default=0.1, help="residual: max correction (normalized units)")
    ap.add_argument("--res-l2", type=float, default=0.01)
    ap.add_argument("--expl-noise", type=float, default=0.3, help="residual: exploration noise / res-scale")
    ap.add_argument("--capacity", type=int, default=500_000)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    base, ck = PolicyAgent.load(a.sft)
    base.policy.eval().requires_grad_(False)
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_{a.method}_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint)
    priv_dim = base.norms["priv"]["lo"].shape[0]
    m = (DSRL if a.method == "dsrl" else Residual)(base, priv_dim, a)
    buf = Replay(a.capacity)
    log = open(out / "eval.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["iter", "env_steps", "success", "collect_success", "q_loss", "time"])
    t0, env_steps, stats = time.time(), 0, {}
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            res = rollout.run(m.act_fn(deterministic=True, base_noise=it == 0), a.eval_episodes, seed=EVAL_SEED,
                              exec_steps=EXEC_STEPS)
            sr = float(res["success"].mean())
            w.writerow([it, env_steps, sr, stats.get("collect_success", ""), stats.get("q_loss", ""), time.time() - t0])
            log.flush()
            print(f"{name} iter {it} ({env_steps} env steps): success {sr:.3f}  "
                  + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()) + f"  {time.time() - t0:.0f}s", flush=True)
            torch.save(dict(actor=m.actor.state_dict(), q=m.q.state_dict(), args=vars(a), sft=a.sft, iter=it),
                       out / "last.pt")
        if it == a.iters:
            break
        res = rollout.run(m.act_fn(base_noise=it < a.warmup), a.envs, seed=COLLECT_SEED + it * a.envs + a.seed * 10 ** 6,
                          exec_steps=EXEC_STEPS, record=True, record_images=False)
        env_steps += int(res["length"].sum())
        n = add_transitions(m, buf, res["trajs"])
        stats = dict(collect_success=float(res["success"].mean()))
        if it + 1 < a.warmup:
            continue
        acc = {}
        for _ in range(int(a.utd * n)):
            for k, v in m.update(buf.sample(a.batch)).items():
                acc.setdefault(k, []).append(v)
        stats.update({k: float(np.mean(v)) for k, v in acc.items()})


if __name__ == "__main__":
    main()
