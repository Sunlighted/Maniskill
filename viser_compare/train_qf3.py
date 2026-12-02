"""QF3 off-policy fine-tuning of an SFT flow policy with an asymmetric critic (3: privileged knowledge enters the
policy weights by gradients). Variant A.

QF3 (Fast Flow RL with Filtered Q-Gradients, arXiv 2610.08789): TD3-style critic and replay; the flow actor is
updated on replay chunks a_buf with one velocity query at a noised point x_tau = (1 - tau) eps + tau a_buf:
    delta  = v(s, x_tau, tau) - (a_buf - eps)                         (policy-buffer gap)
    x1_hat = a_buf + (1 - tau) clip(delta, -alpha, alpha)              (clipped one-step endpoint)
    L      = -min_k Q_k(s_priv, x1_hat) + lam_cfm |delta|^2 + lam_base |v - v_base|^2
so the critic is only queried within (1 - tau) alpha of replay actions, and saturated coordinates get no Q-gradient.
Fine-tuning settings follow the paper's manipulation runs: frozen-base anchor, 10-head critic (mean target, Polyak
0.05), critic pre-trained alone on base rollouts, rollouts with the Polyak target actor and no action noise
(exploration from the flow latent), 1.6 critic / 0.2 actor updates per decision. The camera encoder stays frozen, so
the buffer holds SFT features; the critic reads the simulator state and scores the executed part of the chunk.

Usage: train_qf3.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--iters 150]
"""
import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import QModel, Replay, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402

COLLECT_SEED = 5 * 10 ** 7


@torch.no_grad()
def euler(field, feat, x, steps):
    for k in range(steps):
        t = torch.full((len(feat), 1), k / steps, device=feat.device)
        x = x + field(feat, x, t) / steps
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--iters", type=int, default=150, help="collection iterations of --envs episodes")
    ap.add_argument("--alpha", type=float, default=0.5, help="velocity trust region")
    ap.add_argument("--lam-cfm", type=float, default=0.01)
    ap.add_argument("--lam-base", type=float, default=1.0)
    ap.add_argument("--critic-utd", type=float, default=1.6, help="critic updates per new decision")
    ap.add_argument("--actor-utd", type=float, default=0.2, help="actor updates per new decision")
    ap.add_argument("--critic-warmup", type=int, default=20_000, help="critic-only updates on base rollouts")
    ap.add_argument("--warmup-iters", type=int, default=4, help="base-policy collection iterations")
    ap.add_argument("--critic-batch", type=int, default=64)
    ap.add_argument("--actor-batch", type=int, default=256)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--actor-lr", type=float, default=4.5e-5)
    ap.add_argument("--polyak", type=float, default=0.05)
    ap.add_argument("--heads", type=int, default=10)
    ap.add_argument("--capacity", type=int, default=200_000)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    agent, ck = PolicyAgent.load(a.sft)
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_qf3_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    policy = agent.policy
    policy.enc.requires_grad_(False)
    field = policy.field
    base_field = copy.deepcopy(field).requires_grad_(False)
    target_field = copy.deepcopy(field).requires_grad_(False)
    D, E = policy.act_dim, EXEC_STEPS * ACT_DIM
    K = policy.flow_steps
    priv_norm = Normalizer.from_state_dict(agent.norms["priv"])
    q = QModel(agent.norms["priv"]["lo"].shape[0], E, n=a.heads, width=512, depth=4, tau=a.polyak).cuda()
    opt_q = torch.optim.Adam(q.net.parameters(), lr=a.critic_lr)
    opt_a = torch.optim.AdamW(field.parameters(), lr=a.actor_lr, weight_decay=0.0)
    buf = Replay(a.capacity)
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint)

    def act_fn(f_net):
        @torch.no_grad()
        def act(raw, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = policy.features(agent.obs_batch(raw)).float()
                x = euler(f_net, f, torch.randn(len(f), D, device="cuda"), K).float()
            return agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1), torch.cat([f, x], -1)

        return act

    def add(trajs):
        n = 0
        for tr in trajs:
            c = chunk_transitions(tr)
            ex = torch.as_tensor(tr["extra"], device="cuda")
            f, x = ex[:, :-D], ex[:, -D:]
            done = torch.as_tensor(c["done"], device="cuda")
            done[-1] = 1.0  # time-limit end of a failure: treated as terminal (as in the other scripts)
            buf.add(feat=f, next_feat=torch.cat([f[1:], f[-1:]]), x=x,
                    priv=priv_norm(torch.as_tensor(c["priv"], device="cuda")),
                    next_priv=priv_norm(torch.as_tensor(c["next_priv"], device="cuda")),
                    reward=torch.as_tensor(c["reward"], device="cuda"), done=done)
            n += len(f)
        return n

    def critic_update():
        b = buf.sample(a.critic_batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            xn = euler(target_field, b["next_feat"], torch.randn(len(b["x"]), D, device="cuda"), K).float()
        b["inp"] = b["x"][:, :E]  # sampled chunk, normalized; its first EXEC_STEPS steps were executed
        loss = q.td_loss(b, xn[:, :E], reduce="mean")
        opt_q.zero_grad(set_to_none=True)
        loss.backward()
        opt_q.step()
        q.update_target()
        return loss.item()

    def actor_update():
        b = buf.sample(a.actor_batch)
        a_buf, f = b["x"], b["feat"]
        eps = torch.randn_like(a_buf)
        tau = torch.rand(len(a_buf), 1, device="cuda")
        xt = (1 - tau) * eps + tau * a_buf
        v = field(f, xt, tau)
        with torch.no_grad():
            vb = base_field(f, xt, tau)
        gap = v - (a_buf - eps)
        x1 = a_buf + (1 - tau) * gap.clamp(-a.alpha, a.alpha)
        qv = q(b["priv"], x1[:, :E]).min(0).values
        loss = -qv.mean() + a.lam_cfm * gap.pow(2).mean() + a.lam_base * (v - vb).pow(2).mean()
        opt_a.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0)
        opt_a.step()
        with torch.no_grad():
            for pt, p in zip(target_field.parameters(), field.parameters()):
                pt.lerp_(p, a.polyak)
        return dict(q=qv.mean().item(), clipfrac=(gap.abs() >= a.alpha).float().mean().item())

    log = open(out / "eval.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["iter", "env_steps", "success", "success_target", "collect_success", "q", "time"])
    t0, env_steps, stats = time.time(), 0, {}
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            sr = [float(rollout.run(act_fn(fn), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)["success"].mean())
                  for fn in (field, target_field)]
            w.writerow([it, env_steps, *sr, stats.get("collect_success", ""), stats.get("q", ""), time.time() - t0])
            log.flush()
            print(f"{name} iter {it} ({env_steps} env steps): success {sr[0]:.3f}  target actor {sr[1]:.3f}  "
                  + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()) + f"  {time.time() - t0:.0f}s", flush=True)
            agent.save(out / "last.pt", policy, extra=dict(args=vars(a), sft_args=sft_args, iter=it))
            torch.save(q.state_dict(), out / "critic.pt")
        if it == a.iters:
            break
        base = it < a.warmup_iters
        res = rollout.run(act_fn(base_field if base else target_field), a.envs,
                          seed=COLLECT_SEED + it * a.envs + a.seed * 10 ** 6, exec_steps=EXEC_STEPS, record=True,
                          record_images=False)
        env_steps += int(res["length"].sum())
        n = add(res["trajs"])
        stats = dict(collect_success=float(res["success"].mean()))
        if base:
            continue
        if it == a.warmup_iters:  # critic alone on the base-policy rollouts before the first actor update
            stats["warmup_q_loss"] = float(np.mean([critic_update() for _ in range(a.critic_warmup)][-1000:]))
        ql = [critic_update() for _ in range(int(a.critic_utd * n))]
        acc = [actor_update() for _ in range(int(a.actor_utd * n))]
        stats.update(q_loss=float(np.mean(ql)), **{k: float(np.mean([d[k] for d in acc])) for k in acc[0]})


if __name__ == "__main__":
    main()
