"""Test-time Q-gradient steering of a frozen SFT flow policy in variant A (4b, privileged knowledge lives in an external
critic), after QPILOTS / steering-with-failures (value_learning/steering-with-failures, steered_ode.py,
make_universal_guidance_fn):

  at every Euler step i >= 1 of the flow (t = i / K, noise -> clean):
      v      = v_base(s, x_t, t)
      x1_hat = x_t + (1 - t) v(s, x_t, t)                    (Tweedie / one-step estimate of the clean chunk)
      g      = grad_{x_t} Q(s, x1_hat[:exec])                 (through the velocity field unless --stop-grad-velocity)
      v     <- v + coeff ||v|| / ||g|| g                       (gradient rescaled to the base velocity's norm)
  The repo's MFM flow-map posterior (IWAE over K samples) needs a distilled flow map and is not ported.

Critic: online rounds as in the repo (MC-return critic on a growing replay of steered rollouts):
  round r: collect --rollouts episodes with the steered policy (coeff --collect-coeff, round 0 = SFT) plus Gaussian
  noise on the executed part of the normalized chunk (--expl-noise, action coverage for the critic's gradient);
  fit Q_priv(s_priv, a) on Monte-Carlo chunk returns of all rollouts so far; distill Q_vis(SFT features, a) <- Q_priv
  on SFT chunks perturbed by the same noise at the visited states; evaluate coeffs --coeffs with both critics
  (Q_priv is the privileged upper bound; only Q_vis is deployable on real).

Usage: train_qpilots.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--rounds 3] [--coeffs 0.02 0.05 0.1]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import GAMMA, QModel, act_norm_chunk, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from train_bon import Critic, fit  # noqa: E402

COLLECT_SEED = 5 * 10 ** 7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rollouts", type=int, default=300, help="episodes collected per round")
    ap.add_argument("--expl-noise", type=float, default=0.1, help="std of the noise on the executed normalized chunk")
    ap.add_argument("--collect-coeff", type=float, default=0.05, help="steering coeff of the rollouts from round 1")
    ap.add_argument("--collect-critic", default="priv", choices=["priv", "vis"])
    ap.add_argument("--coeffs", type=float, nargs="*", default=[0.02, 0.05, 0.1, 0.2])
    ap.add_argument("--critic-ckpt", default=None,
                    help="eval only: steer with a trained QF3 critic (critic.pt, Q_priv) instead of fitting one")
    ap.add_argument("--stop-grad-velocity", action="store_true", help="g = grad of Q at x1_hat (no field Jacobian)")
    ap.add_argument("--q-steps", type=int, default=30_000)
    ap.add_argument("--distill-steps", type=int, default=30_000)
    ap.add_argument("--distill-samples", type=int, default=4, help="perturbed SFT chunks per state for distillation")
    ap.add_argument("--q-heads", type=int, default=5)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-episodes", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    base, ck = PolicyAgent.load(a.sft)
    base.policy.eval().requires_grad_(False)
    pol = base.policy
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_qpilots_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def log(msg):
        print(f"{name}: {msg}", flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    priv_norm = Normalizer.from_state_dict(base.norms["priv"])
    exec_dim = EXEC_STEPS * ACT_DIM
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint)
    dev = "cuda"
    q = {}

    @torch.no_grad()
    def feats(raw):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return pol.features(base.obs_batch(raw)).float()

    def steered_sample(f, s_in, critic, coeff):
        """Euler flow from N(0, I) with Q-gradient steering; s_in: the critic's state input (priv or features)."""
        K = pol.flow_steps
        x = torch.randn(len(f), pol.act_dim, device=dev)
        for i in range(K):
            t = torch.full((len(f), 1), i / K, device=dev)
            if i == 0 or coeff == 0 or critic is None:
                with torch.no_grad():
                    v = pol.field(f, x, t, None)
            else:
                with torch.enable_grad():
                    xg = x.detach().requires_grad_(True)
                    v = pol.field(f, xg, t, None)
                    x1 = xg + (1 - t) * (v.detach() if a.stop_grad_velocity else v)
                    g, = torch.autograd.grad(critic(s_in, x1[:, :exec_dim]).sum(), xg)
                v = v.detach()
                g = g * (v.norm(dim=1, keepdim=True) / (g.norm(dim=1, keepdim=True) + 1e-8))
                v = v + coeff * g
            x = x + v / K
        return x.detach()

    def act_fn(critic_name, coeff, noise=0.0):
        def act(raw, t):
            f = feats(raw)
            critic = q.get(critic_name)
            s_in = priv_norm(raw["priv"]) if critic_name == "priv" else f
            x = steered_sample(f, s_in, critic, coeff)
            if noise:
                x[:, :exec_dim] += noise * torch.randn_like(x[:, :exec_dim])
            return base.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1), f
        return act

    if a.critic_ckpt:  # diagnostic: is the steering limited by the MC critic or by the guidance itself?
        qf = QModel(base.norms["priv"]["lo"].shape[0], exec_dim, n=10, width=512, depth=4).to(dev)
        qf.load_state_dict(torch.load(a.critic_ckpt, weights_only=False))
        qf.eval().requires_grad_(False)
        q["priv"] = lambda s, x: qf(s, x).mean(0)
        rows = []
        for coeff in [0.0] + a.coeffs:
            torch.manual_seed(0)
            s = rollout.run(act_fn("priv", coeff), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
            rows.append(dict(round=-1, critic="qf3", coeff=coeff, success=float(s["success"].mean())))
            log(f"qf3 critic coeff {coeff}: success {rows[-1]['success']:.3f}")
        return

    P, A, G, Fe = [], [], [], []
    rows, t0 = [], time.time()
    for r in range(a.rounds):
        # ---- collect (round 0: SFT; later: steered by the current critic) and refit the critics on all rollouts
        coeff = a.collect_coeff if r > 0 else 0.0
        res = rollout.run(act_fn(a.collect_critic, coeff, a.expl_noise), a.rollouts,
                          seed=COLLECT_SEED + 10 ** 5 * r + a.seed * 10 ** 4, exec_steps=EXEC_STEPS, record=True,
                          record_images=False)
        collect_success = float(res["success"].mean())
        for tr in res["trajs"]:
            c = chunk_transitions(tr)
            T = len(tr["actions"])
            P.append(c["priv"])
            A.append(c["act"])
            G.append((GAMMA ** (T - 1 - c["t"])) if tr["success"].any() else np.zeros(len(c["t"])))
            Fe.append(tr["extra"])
        del res
        Pt = priv_norm(torch.as_tensor(np.concatenate(P), device=dev))
        At = act_norm_chunk(base.act_norm, torch.as_tensor(np.concatenate(A), device=dev))
        Gt = torch.as_tensor(np.concatenate(G), device=dev, dtype=torch.float32)
        Ft = torch.as_tensor(np.concatenate(Fe), device=dev)
        log(f"round {r} collect (coeff {coeff}): success {collect_success:.3f}, {len(Pt)} chunk transitions, "
            f"mean return {Gt.mean():.3f}  {time.time() - t0:.0f}s")

        def s_priv():
            i = torch.randint(len(Pt), (a.batch,), device=dev)
            return Pt[i], At[i], Gt[i]

        q.clear()
        q_priv = Critic(Pt.shape[1] + exec_dim, n=a.q_heads).to(dev)
        q["priv"] = fit(q_priv, s_priv, a.q_steps, log=log, tag=f"r{r} Q_priv").eval().requires_grad_(False)

        def s_vis():
            i = torch.randint(len(Pt), (a.batch // a.distill_samples,), device=dev)
            n = a.distill_samples
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x = pol.sample(None, feat=Ft[i].repeat_interleave(n, 0)).float()[:, :exec_dim]
            x = x + a.expl_noise * torch.randn_like(x)
            with torch.no_grad():
                y = q_priv(Pt[i].repeat_interleave(n, 0), x)
            return Ft[i].repeat_interleave(n, 0), x, y

        q_vis = Critic(Ft.shape[1] + exec_dim, n=a.q_heads).to(dev)
        q["vis"] = fit(q_vis, s_vis, a.distill_steps, log=log, tag=f"r{r} Q_vis").eval().requires_grad_(False)
        torch.save(dict(q_priv=q_priv.state_dict(), q_vis=q_vis.state_dict(), sft=a.sft, args=vars(a), round=r),
                   out / f"critics_round{r}.pt")
        del Pt, At, Gt, Ft
        # ---- evaluate the steered policy with both critics
        evals = [("none", 0.0)] + [(c, k) for c in ("priv", "vis") for k in a.coeffs]
        for critic_name, coeff in (evals if r == 0 else evals[1:]):
            torch.manual_seed(0)
            s = rollout.run(act_fn(critic_name, coeff), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
            rows.append(dict(round=r, critic=critic_name, coeff=coeff, success=float(s["success"].mean())))
            log(f"round {r} eval {critic_name} coeff {coeff}: success {rows[-1]['success']:.3f}")
        with open(out / "eval.csv", "w", newline="") as f:
            w = csv.DictWriter(f, ["round", "critic", "coeff", "success"])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
