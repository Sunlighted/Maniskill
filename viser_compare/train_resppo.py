"""Residual PPO: the residual policy of train_rl.py (bounded correction of the executed chunk on frozen SFT features and
the SFT chunk) trained on-policy with PPO and V(s_priv) instead of TD3 with Q(s_priv, a). Diagnostic that separates
"policy-gradient vs. Q-gradient" from "flow-field vs. small-head parametrization" in the ReinFlow / residual gap.

The correction is d = res_scale tanh(mu(f, a_base)) + sigma eps, sigma a learned state-independent std per coordinate
(initialized at the residual's TD3 exploration noise); the PPO ratio is over the full 56-dim Gaussian. Evaluation uses
d = res_scale tanh(mu). Value function, GAE and chunk-level transitions follow train_reinflow.py.

Usage: train_resppo.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--iters 200]
"""
import argparse
import csv
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import GAMMA, ValueModel, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from train_rl import Actor  # noqa: E402

COLLECT_SEED = 8 * 10 ** 7
LOG2PI = math.log(2 * math.pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=200, help="episodes collected per iteration")
    ap.add_argument("--res-scale", type=float, default=0.1, help="max correction (normalized units), as train_rl.py")
    ap.add_argument("--sigma-init", type=float, default=0.03, help="initial std (train_rl.py's TD3 noise 0.3 x 0.1)")
    ap.add_argument("--ent-coef", type=float, default=0.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--value-lr", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--value-warmup", type=int, default=1, help="iterations training only the value function")
    ap.add_argument("--target-kl", type=float, default=None)
    ap.add_argument("--dense-shaping", type=float, default=0.0)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    base, ck = PolicyAgent.load(a.sft)
    base.policy.eval().requires_grad_(False)
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_resppo_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    policy = base.policy
    E = EXEC_STEPS * ACT_DIM
    feat_dim = policy.field.net.inp.in_features - policy.act_dim - 64  # as train_rl.Method
    actor = Actor(feat_dim + E, E, a.res_scale, stochastic=False).cuda()
    log_std = torch.full((E,), math.log(a.sigma_init), device="cuda", requires_grad=True)
    params = list(actor.parameters()) + [log_std]
    opt = torch.optim.Adam(params, lr=a.lr)
    priv_norm = Normalizer.from_state_dict(base.norms["priv"])
    value = ValueModel(base.norms["priv"]["lo"].shape[0]).cuda()
    opt_v = torch.optim.Adam(value.parameters(), lr=a.value_lr)
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint, dense=a.dense_shaping > 0)
    gamma = GAMMA ** EXEC_STEPS

    def logp(inp, d):
        mu = actor(inp)[0]
        z = (d - mu) / log_std.exp()
        return (-0.5 * z ** 2 - log_std - 0.5 * LOG2PI).sum(-1)

    def act_fn(stochastic):
        @torch.no_grad()
        def act(raw, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = policy.features(base.obs_batch(raw)).float()
                x = policy.sample(None, feat=f).float()
            inp = torch.cat([f, x[:, :E]], -1)
            d = actor(inp)[0]
            if stochastic:
                d = d + log_std.exp() * torch.randn_like(d)
            x = torch.cat([x[:, :E] + d, x[:, E:]], -1)
            chunk = base.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
            return (chunk, torch.cat([inp, d], -1)) if stochastic else chunk

        return act

    log = open(out / "eval.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["iter", "env_steps", "success", "collect_success", "sigma", "time"])
    t0, env_steps, stats = time.time(), 0, {}
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            sr = float(rollout.run(act_fn(False), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)["success"].mean())
            w.writerow([it, env_steps, sr, stats.get("collect_success", ""), stats.get("sigma", ""), time.time() - t0])
            log.flush()
            print(f"{name} iter {it} ({env_steps} env steps): success {sr:.3f}  "
                  + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()) + f"  {time.time() - t0:.0f}s", flush=True)
            torch.save(dict(actor=actor.state_dict(), log_std=log_std.detach(), args=vars(a), sft=a.sft, iter=it),
                       out / "last.pt")
        if it == a.iters:
            break
        res = rollout.run(act_fn(True), a.episodes, seed=COLLECT_SEED + it * a.episodes + a.seed * 10 ** 6,
                          exec_steps=EXEC_STEPS, record=True, record_images=False)
        env_steps += int(res["length"].sum())
        inp, dd, priv, npriv, r, done = [], [], [], [], [], []
        for tr in res["trajs"]:
            c = chunk_transitions(tr, shaping=a.dense_shaping)
            ex = torch.as_tensor(tr["extra"])
            inp.append(ex[:, :-E])
            dd.append(ex[:, -E:])
            priv.append(torch.as_tensor(c["priv"]))
            npriv.append(torch.as_tensor(c["next_priv"]))
            r.append(torch.as_tensor(c["reward"]))
            d = torch.zeros(len(c["t"]))
            d[-1] = 1.0  # success: terminal; time limit: treated as terminal too (as in train_reinflow.py)
            done.append(d)
        inp, dd, r, done = (torch.cat(v).cuda() for v in (inp, dd, r, done))
        priv, npriv = priv_norm(torch.cat(priv).cuda()), priv_norm(torch.cat(npriv).cuda())
        N = len(inp)
        with torch.no_grad():
            v, vn = value(priv), value(npriv)
            delta = r + gamma * (1 - done) * vn - v
            adv, last = torch.zeros_like(delta), 0.0
            for i in range(N - 1, -1, -1):
                last = delta[i] + gamma * a.gae_lambda * (1 - done[i]) * last
                adv[i] = last
            ret = adv + v
            old = logp(inp, dd)
        stats = dict(value_ev=float(1 - (ret - v).var() / ret.var().clamp(min=1e-12)), collect_success=float(res["success"].mean()), sigma=float(log_std.exp().mean()))
        mb = (N + a.minibatches - 1) // a.minibatches
        vls, cfs, kls, stop = [], [], [], False
        for _ in range(a.epochs):
            for i in torch.randperm(N, device="cuda").split(mb):
                vl = F.mse_loss(value(priv[i]), ret[i])
                opt_v.zero_grad(set_to_none=True)
                vl.backward()
                opt_v.step()
                vls.append(vl.item())
                if it < a.value_warmup or len(i) < 2:
                    continue
                lr_ = logp(inp[i], dd[i]) - old[i]
                ratio = lr_.exp()
                A = adv[i]
                A = (A - A.mean()) / (A.std() + 1e-8)
                ent = log_std.sum()
                pl = torch.max(-A * ratio, -A * ratio.clamp(1 - a.clip, 1 + a.clip)).mean() - a.ent_coef * ent
                opt.zero_grad(set_to_none=True)
                pl.backward()
                torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
                opt.step()
                cfs.append(((ratio - 1).abs() > a.clip).float().mean().item())
                kls.append(((ratio - 1) - lr_).mean().item())
                if a.target_kl is not None and kls[-1] > a.target_kl:
                    stop = True
                    break
            if stop:
                break
        stats.update(value_loss=float(np.mean(vls)), clipfrac=float(np.mean(cfs)) if cfs else 0.0,
                     approx_kl=float(np.mean(kls)) if kls else 0.0, kl_stop=float(stop))


if __name__ == "__main__":
    main()
