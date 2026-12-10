"""FPO++ on-policy fine-tuning of an SFT flow policy with an asymmetric value function (3: privileged knowledge enters
the policy weights by gradients). Variant A.

FPO++ (Flow Policy Gradients for Robot Control, arXiv 2602.02481; settings from amazon-far/fpo-control's
manipulation fine-tuning): the likelihood ratio of a sampled action chunk is replaced by per-sample ratios
exp(l_old - l_new) of conditional flow-matching losses at N_mc fixed (tau, eps) draws, with the per-step Huber CFM
loss (mean over action dims) summed over the executed steps of the chunk; PPO clipping (or ASPO: SPO for negative advantages). Rollouts
integrate the ODE deterministically from random noise; evaluation also reports zero-noise sampling. The camera
encoder stays frozen (as in their manipulation runs), so rollouts record SFT features instead of images.
GAE uses V(s_priv), which reads the simulator state only.

Usage: train_fpo.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--iters 200]

--sft-data demos_real/<Task>_<cell> (baseline C2, RL-Co, arXiv 2602.12628): RL in the nominal sim regularized by the
flow-matching SFT loss on the cell's real episodes, L = L_RL + --sft-coef * L_SFT(real) (their beta = 0.2), started
from the co-trained policy of C1 (--sft rl_runs/fp/<Task>_cotrain_<cell>_.../ckpt_<N>.pt). Run <Task>_rlco_<cell>_...
"""
import argparse
import csv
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
from fp.data import Normalizer, TrajDataset, load_demos  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402

COLLECT_SEED = 6 * 10 ** 7


def cfm_losses(policy, feat, x1, tau, eps, delta, steps):
    """Per-sample chunk CFM loss over the first `steps` (executed) steps: feat (B, F), x1 (B, D), tau (B, M, 1),
    eps (B, M, D) -> (B, M)."""
    B, M, D = eps.shape
    f = feat[:, None].expand(B, M, feat.shape[1]).reshape(B * M, -1)
    x1m = x1[:, None].expand(B, M, D)
    xt = ((1 - tau) * eps + tau * x1m).reshape(B * M, D)
    v = policy.field(f, xt, tau.reshape(B * M, 1)).view(B, M, D)
    err = F.huber_loss(v, x1m - eps, delta=delta, reduction="none").view(B, M, -1, ACT_DIM)
    return err.mean(-1)[..., :steps].sum(-1)  # mean over action dims, summed over the executed time steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=200, help="episodes collected per iteration (~50k env steps, "
                    "as fpo-control's 30 envs x 1600 steps)")
    ap.add_argument("--n-mc", type=int, default=8, help="(tau, eps) samples per chunk")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--trust-region", choices=["ppo", "aspo"], default="ppo",
                    help="ppo: their manipulation setting; aspo: SPO branch for negative advantages")
    ap.add_argument("--spo-clip", type=float, default=0.01)
    ap.add_argument("--clamp-logratio", type=float, default=5.0, help="straight-through clamp, as in fpo-control")
    ap.add_argument("--clamp-old-cfm", type=float, default=4.0, help="upper clamp of the old chunk CFM loss")
    ap.add_argument("--ratio-steps", type=int, default=EXEC_STEPS,
                    help="chunk steps entering the ratio (fpo-control: the executed ones)")
    ap.add_argument("--expl-noise", type=float, default=0.0,
                    help="std of Gaussian noise added to the executed part of sampled (normalized) chunks in rollouts")
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--value-lr", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--gae-lambda", type=float, default=0.99)
    ap.add_argument("--value-warmup", type=int, default=1, help="iterations training only the value function")
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--sft-data", default=None, help="real-data root for the RL-Co SFT term (demos_real/<Task>_<cell>)")
    ap.add_argument("--sft-coef", type=float, default=0.2, help="RL-Co beta")
    ap.add_argument("--sft-batch", type=int, default=256)
    ap.add_argument("--sft-all", action="store_true", help="also the failed real episodes")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    agent, ck = PolicyAgent.load(a.sft)
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_fpo_d{sft_args['demos']}_h{hist}_s{a.seed}"
    real = None
    if a.sft_data:
        cell = Path(a.sft_data).name.split("_", 1)[1]
        m = __import__("re").search(r"_d(\d+)_h", Path(a.sft).parent.name)  # the SFT's demo count, as other runs
        D0 = m.group(1) if m else sft_args["demos"]
        name = a.name or f"{a.task.replace('-v1', '')}_rlco_{cell}_d{D0}_h{hist}_s{a.seed}"
        trajs = [t for t in load_demos(a.task, "train", None, root=a.sft_data) if a.sft_all or t["success"].any()]
        print(f"RL-Co: {len(trajs)} real episodes from {a.sft_data}, beta {a.sft_coef}", flush=True)
        if trajs:
            real = TrajDataset(trajs, history=hist, history_interval=hint, norms=agent.norms, pin=False)
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    policy = agent.policy
    policy.enc.requires_grad_(False)
    D = policy.act_dim
    opt = torch.optim.AdamW(policy.field.parameters(), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    priv_norm = Normalizer.from_state_dict(agent.norms["priv"])
    value = ValueModel(agent.norms["priv"]["lo"].shape[0]).cuda()
    opt_v = torch.optim.Adam(value.parameters(), lr=a.value_lr)
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint)
    gamma = GAMMA ** EXEC_STEPS

    def act_fn(zero=False, explore=False):
        @torch.no_grad()
        def act(raw, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = policy.features(agent.obs_batch(raw)).float()
                n = torch.zeros(len(f), D, device="cuda") if zero else None
                x = policy.sample(None, noise=n, feat=f).float()
            if explore and a.expl_noise:
                x[:, :EXEC_STEPS * ACT_DIM] += a.expl_noise * torch.randn_like(x[:, :EXEC_STEPS * ACT_DIM])
            return agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1), torch.cat([f, x], -1)

        return act

    log = open(out / "eval.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["iter", "env_steps", "success", "success_zero", "collect_success", "time"])
    t0, env_steps, stats = time.time(), 0, {}
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            sr = [float(rollout.run(act_fn(z), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)["success"].mean())
                  for z in (False, True)]
            w.writerow([it, env_steps, *sr, stats.get("collect_success", ""), time.time() - t0])
            log.flush()
            print(f"{name} iter {it} ({env_steps} env steps): success {sr[0]:.3f}  zero-noise {sr[1]:.3f}  "
                  + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()) + f"  {time.time() - t0:.0f}s", flush=True)
            agent.save(out / "last.pt", policy, extra=dict(args=vars(a), sft_args=sft_args, iter=it))
        if it == a.iters:
            break
        res = rollout.run(act_fn(explore=True), a.episodes, seed=COLLECT_SEED + it * a.episodes + a.seed * 10 ** 6,
                          exec_steps=EXEC_STEPS, record=True, record_images=False)
        env_steps += int(res["length"].sum())
        # ---- decision-level batch (episodes contiguous, each ending with done = 1)
        feat, x1, priv, npriv, r, done = [], [], [], [], [], []
        for tr in res["trajs"]:
            c = chunk_transitions(tr)
            ex = torch.as_tensor(tr["extra"])
            feat.append(ex[:, :-D])
            x1.append(ex[:, -D:])
            priv.append(torch.as_tensor(c["priv"]))
            npriv.append(torch.as_tensor(c["next_priv"]))
            r.append(torch.as_tensor(c["reward"]))
            d = torch.zeros(len(c["t"]))
            d[-1] = 1.0  # success: terminal; time limit: treated as terminal too
            done.append(d)
        feat, x1, r, done = (torch.cat(v).cuda() for v in (feat, x1, r, done))
        priv, npriv = priv_norm(torch.cat(priv).cuda()), priv_norm(torch.cat(npriv).cuda())
        N = len(feat)
        with torch.no_grad():
            v, vn = value(priv), value(npriv)
            delta = r + gamma * (1 - done) * vn - v
            adv, last = torch.zeros_like(delta), 0.0
            for i in range(N - 1, -1, -1):
                last = delta[i] + gamma * a.gae_lambda * (1 - done[i]) * last
                adv[i] = last
            ret = adv + v
            tau = torch.rand(N, a.n_mc, 1, device="cuda")
            eps = torch.randn(N, a.n_mc, D, device="cuda")
            old = torch.cat([cfm_losses(policy, feat[i], x1[i], tau[i], eps[i], a.huber_delta, a.ratio_steps)
                             for i in torch.arange(N, device="cuda").split(1024)]).clamp(max=a.clamp_old_cfm)
        stats = dict(collect_success=float(res["success"].mean()), decisions=N)
        mb = (N + a.minibatches - 1) // a.minibatches
        pls, vls, cfs = [], [], []
        for _ in range(a.epochs):
            for i in torch.randperm(N, device="cuda").split(mb):
                vl = F.mse_loss(value(priv[i]), ret[i])
                opt_v.zero_grad(set_to_none=True)
                vl.backward()
                opt_v.step()
                vls.append(vl.item())
                if it < a.value_warmup:
                    continue
                new = cfm_losses(policy, feat[i], x1[i], tau[i], eps[i], a.huber_delta, a.ratio_steps)
                lr_ = old[i] - new
                lr_ = lr_ + (lr_.clamp(-a.clamp_logratio, a.clamp_logratio) - lr_).detach()  # straight-through
                ratio = lr_.exp()  # (b, M), one ratio per (tau, eps) sample
                A = adv[i]
                A = ((A - A.mean()) / (A.std() + 1e-8))[:, None]
                ppo = torch.max(-A * ratio, -A * ratio.clamp(1 - a.clip, 1 + a.clip))
                if a.trust_region == "aspo":
                    spo = -(A * ratio - A.abs() / (2 * a.spo_clip) * (ratio - 1) ** 2)
                    pl = torch.where(A > 0, ppo, spo).mean()
                else:
                    pl = ppo.mean()
                loss = pl
                if real is not None:  # RL-Co: flow-matching SFT loss on the real episodes
                    loss = loss + a.sft_coef * policy.loss(real.sample(a.sft_batch))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(policy.field.parameters(), a.max_grad_norm)
                opt.step()
                pls.append(pl.item())
                cfs.append(((ratio - 1).abs() > a.clip).float().mean().item())
        stats.update(value_loss=float(np.mean(vls)), clipfrac=float(np.mean(cfs)) if cfs else 0.0)
    (out / "done").write_text(f"{a.iters} iters, {env_steps} env steps, {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
