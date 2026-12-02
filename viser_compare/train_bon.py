"""Deploy-time steering of a frozen SFT flow policy in variant A (4b, privileged knowledge lives in an external critic):

  1. collect rollouts of the SFT policy; fit Q_priv(s_priv, a) of the SFT policy on Monte-Carlo chunk returns
  2. distill a visual critic Q_vis(SFT features, a) <- Q_priv on SFT-sampled chunks at the visited states
  3. best-of-N: sample N chunks, execute the one the critic scores highest (V-GPS-style)

Evaluates N in --ns with both critics (Q_priv is the privileged upper bound; only Q_vis is deployable on real).

Usage: train_bon.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--rollouts 500] [--ns 1 4 16]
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
from fp.critic import GAMMA, act_norm_chunk, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.nets import ValueNet  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402

COLLECT_SEED = 4 * 10 ** 7


class Critic(torch.nn.Module):
    def __init__(self, din, n=2, width=512, depth=3):
        super().__init__()
        self.net = ValueNet(din, n, width, depth)

    def forward(self, x, a):
        return self.net(torch.cat([x, a], -1))[..., 0].mean(0)


def fit(critic, sample, steps, lr=3e-4, log=None, tag=""):
    opt = torch.optim.AdamW(critic.parameters(), lr=lr, weight_decay=1e-4)
    for k in range(steps):
        x, a, y = sample()
        loss = F.mse_loss(critic.net(torch.cat([x, a], -1))[..., 0], y.expand(len(critic.net.nets), -1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if log and (k + 1) % 5000 == 0:
            log(f"{tag} step {k + 1}: mse {loss.item():.5f}")
    return critic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--rollouts", type=int, default=500)
    ap.add_argument("--q-steps", type=int, default=30_000)
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="scale of the initial flow noise, in the critic's rollouts and for the candidates (the SFT "
                         "chunk barely depends on N(0, I) noise)")
    ap.add_argument("--distill-steps", type=int, default=30_000)
    ap.add_argument("--distill-samples", type=int, default=4, help="SFT chunks per state for distillation")
    ap.add_argument("--ns", type=int, nargs="*", default=[1, 4, 16])
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    base, ck = PolicyAgent.load(a.sft)
    base.policy.eval().requires_grad_(False)
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_bon_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(f"{name}: {msg}", flush=True)

    priv_norm = Normalizer.from_state_dict(base.norms["priv"])
    exec_dim = EXEC_STEPS * ACT_DIM
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint)

    @torch.no_grad()
    def feats(raw):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return base.policy.features(base.obs_batch(raw)).float()

    @torch.no_grad()
    def sample_chunks(f, n=1):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = f.repeat_interleave(n, 0)
            w = a.noise_scale * torch.randn(len(f), base.policy.act_dim, device=f.device)
            return base.policy.sample(None, noise=w, feat=f).float()  # normalized (B * n, 112)

    def sft_act(raw, t):
        f = feats(raw)
        x = sample_chunks(f)
        return base.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1), f

    # ---- 1. SFT rollouts -> chunk transitions with MC returns
    t0 = time.time()
    res = rollout.run(sft_act, a.rollouts, seed=COLLECT_SEED + a.seed * 10 ** 5, exec_steps=EXEC_STEPS, record=True,
                      record_images=False)
    log(f"collected {a.rollouts} SFT rollouts: success {res['success'].mean():.3f}  {time.time() - t0:.0f}s")
    P, A, G, Fe = [], [], [], []
    for tr in res["trajs"]:
        c = chunk_transitions(tr)
        T = len(tr["actions"])
        g = (GAMMA ** (T - 1 - c["t"])) if tr["success"].any() else np.zeros(len(c["t"]))
        P.append(c["priv"])
        A.append(c["act"])
        G.append(g)
        Fe.append(tr["extra"])
    dev = "cuda"
    P = priv_norm(torch.as_tensor(np.concatenate(P), device=dev))
    A = act_norm_chunk(base.act_norm, torch.as_tensor(np.concatenate(A), device=dev))
    G = torch.as_tensor(np.concatenate(G), device=dev, dtype=torch.float32)
    Fe = torch.as_tensor(np.concatenate(Fe), device=dev)
    log(f"{len(P)} chunk transitions")

    # ---- 2. privileged critic of the SFT policy, then the visual critic distilled from it
    q_priv = Critic(P.shape[1] + exec_dim).to(dev)

    def s_priv():
        i = torch.randint(len(P), (a.batch,), device=dev)
        return P[i], A[i], G[i]

    fit(q_priv, s_priv, a.q_steps, log=log, tag="Q_priv").eval().requires_grad_(False)
    q_vis = Critic(Fe.shape[1] + exec_dim).to(dev)

    def s_vis():
        i = torch.randint(len(P), (a.batch // a.distill_samples,), device=dev)
        x = sample_chunks(Fe[i], a.distill_samples)[:, :exec_dim]
        p = P[i].repeat_interleave(a.distill_samples, 0)
        with torch.no_grad():
            y = q_priv(p, x)
        return Fe[i].repeat_interleave(a.distill_samples, 0), x, y

    fit(q_vis, s_vis, a.distill_steps, log=log, tag="Q_vis").eval().requires_grad_(False)
    torch.save(dict(q_priv=q_priv.state_dict(), q_vis=q_vis.state_dict(), sft=a.sft, args=vars(a)), out / "critics.pt")

    # ---- 3. best-of-N evaluation
    def bon_act(n, critic):
        @torch.no_grad()
        def act(raw, t):
            f = feats(raw)
            x = sample_chunks(f, n)
            if n > 1:
                xs = x[:, :exec_dim]
                q = (q_priv(priv_norm(raw["priv"]).repeat_interleave(n, 0), xs) if critic == "priv"
                     else q_vis(f.repeat_interleave(n, 0), xs))
                x = x.view(len(f), n, -1)[torch.arange(len(f)), q.view(len(f), n).argmax(1)]
            return base.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)

        return act

    rows = []
    for n in a.ns:
        for critic in (["priv", "vis"] if n > 1 else ["none"]):
            r = rollout.run(bon_act(n, critic), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
            rows.append(dict(n=n, critic=critic, success=float(r["success"].mean())))
            log(f"best-of-{n} ({critic}): success {rows[-1]['success']:.3f}")
    with open(out / "eval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["n", "critic", "success"])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
