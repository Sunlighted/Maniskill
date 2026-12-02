"""ReinFlow on-policy fine-tuning of an SFT flow policy with an asymmetric value function (3: privileged knowledge enters
the policy weights by gradients). Variant A. The exact-likelihood counterpart of train_fpo.py.

ReinFlow (Zhang et al. 2025; the learned-sigma DPPO baseline of amazon-far/fpo-control): a noise network sigma(s) in
[sigma_min, sigma_max] (one std per chunk coordinate, shared across flow steps) turns the Euler sampler into a Gaussian
Markov chain x_{k+1} = x_k + v(s, x_k, k/K) / K + sigma(s) eps_k, whose path log-likelihood is exact. PPO on the
per-flow-step ratio of the chain log-likelihood, summed over the executed chunk steps and divided by their number;
entropy bonus on sigma. Evaluation runs the noiseless ODE (random and zero initial noise). Everything else (frozen
camera encoder, V(s_priv), GAE, chunk-level transitions) follows train_fpo.py.

--variant orig follows the official ReinFlow code (github.com/ReinFlow/ReinFlow, model/flow/ft_ppo/ppoflow.py and
cfg/robomimic/finetune/*/ft_ppo_reflow_mlp_img.yaml): one ratio per chunk from the whole-chain log-likelihood
(including the N(0, I) initial point) over the full predicted chunk, normalized per flow step and action coordinate;
noise net sigma(s) with three 384-unit tanh layers and default init; chain means clamped to [-1, 1], sampled noise to
3 sigma, final action to [-1, 1] (also in its noiseless evaluation); normalized entropy bonus 0.01; early stop at
approx KL 0.01; minibatches of 500 with 20-step gradient accumulation; actor / critic lr 3.5e-6 / 4.5e-4, grad norm 25,
GAE lambda 0.95, 2 critic warm-up iterations. Kept as in the rest of this testbed: 10 flow steps (the SFT policy's;
their visual Square runs use 1), the sigma range (see --sigma-min), the discount, no running reward scaling, and no
log-prob clamp (their [-1, 1] bounds assume 1 flow step; with 10 steps and sigma < 0.1 the normalized log-prob sits
above 1 and the clamp would zero the gradient).

Usage: train_reinflow.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--iters 200] [--variant orig]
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
from fp.agent import ACT_DIM, CHUNK, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import GAMMA, QModel, Replay, ValueModel, act_norm_chunk, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402

COLLECT_SEED = 7 * 10 ** 7
LOG2PI = math.log(2 * math.pi)
PRESETS = dict(
    fpoc=dict(),  # the argparse defaults
    orig=dict(ent_coef=0.01, lr=3.5e-6, value_lr=4.5e-4, max_grad_norm=25.0, gae_lambda=0.95, value_warmup=2,
              ratio_steps=CHUNK, chain_ratio=True, minibatch_size=500, grad_accum=20, target_kl=0.01,
              noise_hidden="384,384,384", noise_init="default", denoise_clip=1.0, randn_clip=3.0),
)


class NoiseNet(nn.Module):
    """sigma(s): (B, F) -> (B, D) in [lo, hi]; log-variance interpolated by tanh.

    init 'low': LayerNorm-tanh MLP with a zero last layer, sigma ~ lo at start (fpo-control); 'default': plain tanh MLP
    with PyTorch's init, sigma ~ sqrt(lo hi) at start (ReinFlow)."""

    def __init__(self, din, dout, lo, hi, hidden=(256, 256), init="low"):
        super().__init__()
        layers, d = [], din
        for h in hidden:
            layers += [nn.Linear(d, h)] + ([nn.LayerNorm(h)] if init == "low" else []) + [nn.Tanh()]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, dout))
        if init == "low":
            nn.init.zeros_(self.net[-1].weight)
            nn.init.constant_(self.net[-1].bias, -3.0)
        self.lv_lo, self.lv_hi = 2 * math.log(lo), 2 * math.log(hi)

    def forward(self, feat):
        lv = self.lv_lo + (self.lv_hi - self.lv_lo) * (torch.tanh(self.net(feat)) + 1) / 2
        return (0.5 * lv).exp()


def chain_logp(field, sigma_net, feat, path, steps, chain=False, clip=None, noise_steps=None):
    """Log-likelihood of recorded chains over the first `steps` chunk steps; feat (B, F), path (B, K + 1, D).

    chain=False: per flow step, summed over the coordinates and divided by `steps` -> logp (B, K), entropy (B,) summed.
    chain=True (ReinFlow): initial point + all transitions, mean per flow step and coordinate -> logp (B, 1), entropy (B,)
    likewise normalized. clip: chain means clamped to [-clip, clip] (as when sampling).
    noise_steps: only the last noise_steps flow steps are noisy; the noiseless prefix is re-integrated from the recorded
    initial point with the current field (so its parameters get gradients) and only noisy transitions enter logp."""
    B, K1, D = path.shape
    K = K1 - 1
    N = K if noise_steps is None else noise_steps
    tk = lambda k, n: torch.full((n, 1), k / K, device=feat.device, dtype=feat.dtype)
    x0 = path[:, 0]
    for k in range(K - N):  # deterministic prefix
        x0 = x0 + field(feat, x0, tk(k, B)) / K
        if clip is not None:
            x0 = x0.clamp(-clip, clip)
    x = torch.cat([x0[:, None], path[:, K - N + 1:-1]], 1).reshape(B * N, D)  # starts of the noisy transitions
    t = (torch.arange(K - N, K, device=feat.device, dtype=feat.dtype) / K).repeat(B)[:, None]
    f = feat[:, None].expand(B, N, feat.shape[1]).reshape(B * N, -1)
    mean = (x + field(f, x, t) / K).view(B, N, D)
    if clip is not None:
        mean = mean.clamp(-clip, clip)
    E = steps * ACT_DIM  # coordinates entering the likelihood (sliced before dividing: unexecuted ones may be noiseless)
    sig = sigma_net(feat)[:, :E]  # (B, E)
    z = (path[:, K - N + 1:, :E] - mean[..., :E]) / sig[:, None]
    lp = (-0.5 * z ** 2 - sig.log()[:, None] - 0.5 * LOG2PI).view(B, N, -1, ACT_DIM)
    h = (sig.log() + 0.5 * (1 + LOG2PI)).view(B, -1, ACT_DIM)
    if not chain:
        return lp.sum((-1, -2)) / steps, h.sum((-1, -2))
    lp0 = (-0.5 * path[:, 0] ** 2 - 0.5 * LOG2PI).view(B, -1, ACT_DIM)[:, :steps]
    n = (K + 1) * steps * ACT_DIM
    return ((lp.sum((1, 2, 3)) + lp0.sum((1, 2))) / n)[:, None], (K * h.sum((1, 2)) + 0.5 * (1 + LOG2PI) * n / (K + 1)) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--variant", choices=list(PRESETS), default="fpoc",
                    help="fpoc: fpo-control's learned-sigma DPPO baseline; orig: the official ReinFlow settings")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--episodes", type=int, default=200, help="episodes collected per iteration (~50k env steps)")
    # fpo-control uses [0.2, 0.5]; here SFT collection success at fixed sigma (PickCube, SFT .28): .02 -> .27,
    # .05 -> .25, .1 -> .14, .2 -> ~0, so sigma starts at .05 and may grow to .1
    ap.add_argument("--sigma-min", type=float, default=0.05)
    ap.add_argument("--sigma-max", type=float, default=0.1)
    ap.add_argument("--ent-coef", type=float, default=1e-3)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--minibatches", type=int, default=8)
    ap.add_argument("--clip", type=float, default=0.01)
    ap.add_argument("--ratio-steps", type=int, default=EXEC_STEPS, help="chunk steps entering the likelihood")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--value-lr", type=float, default=1e-4)
    ap.add_argument("--max-grad-norm", type=float, default=5.0)
    ap.add_argument("--gae-lambda", type=float, default=0.99)
    ap.add_argument("--value-warmup", type=int, default=1, help="iterations training only the value function")
    ap.add_argument("--chain-ratio", action="store_true", help="one ratio per chunk (whole-chain likelihood)")
    ap.add_argument("--minibatch-size", type=int, default=None, help="default: decisions / --minibatches")
    ap.add_argument("--grad-accum", type=int, default=1, help="minibatches per optimizer step")
    ap.add_argument("--target-kl", type=float, default=None, help="stop the iteration's updates above this approx KL")
    ap.add_argument("--noise-steps", type=int, default=None, help="noise only on the last N flow steps (default all)")
    ap.add_argument("--noise-exec-only", action="store_true", help="no noise on the unexecuted chunk steps")
    ap.add_argument("--noise-hidden", default="256,256")
    ap.add_argument("--noise-init", choices=["low", "default"], default="low")
    ap.add_argument("--denoise-clip", type=float, default=None, help="clamp chain means and the final action")
    ap.add_argument("--randn-clip", type=float, default=None, help="clamp sampled noise to this many sigmas")
    ap.add_argument("--dense-shaping", type=float, default=0.0,
                    help="potential-based shaping with the task's normalized dense reward (diagnostic only)")
    ap.add_argument("--q-adv", action="store_true",
                    help="advantage Q(s, a) - E_pi Q(s, .) from an off-policy TD critic on all past data (as the residual's)")
    ap.add_argument("--q-utd", type=float, default=1.0, help="critic updates per new decision (--q-adv)")
    ap.add_argument("--q-samples", type=int, default=4, help="policy samples for the E_pi Q(s, .) baseline (--q-adv)")
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=10)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--resume", action="store_true", help="continue the run --name from its last.pt (up to --iters)")
    ap.set_defaults(**PRESETS[ap.parse_known_args()[0].variant])
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    start = 0
    if a.resume:
        ck_path = ROOT / "rl_runs" / "fp" / a.name / "last.pt"
        agent, ck = PolicyAgent.load(ck_path)
        sft_args, start = ck["sft_args"], ck["iter"]
    else:
        agent, ck = PolicyAgent.load(a.sft)
        sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    tag = "reinflow" + ("" if a.variant == "fpoc" else f"_{a.variant}")
    name = a.name or f"{a.task.replace('-v1', '')}_{tag}_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    policy = agent.policy
    policy.enc.requires_grad_(False)
    field, D, K = policy.field, policy.act_dim, policy.flow_steps
    priv_norm = Normalizer.from_state_dict(agent.norms["priv"])
    value = ValueModel(agent.norms["priv"]["lo"].shape[0]).cuda()
    opt_v = torch.optim.Adam(value.parameters(), lr=a.value_lr)
    if a.q_adv:
        q = QModel(agent.norms["priv"]["lo"].shape[0], EXEC_STEPS * ACT_DIM).cuda()
        opt_q = torch.optim.Adam(q.net.parameters(), lr=3e-4)
        buf = Replay(500_000)
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint, dense=a.dense_shaping > 0)
    hp = policy.hparams
    sigma_net = NoiseNet(policy.enc.out_dim + hp["prop_dim"] + hp["history_dim"], D, a.sigma_min, a.sigma_max,
                         [int(h) for h in a.noise_hidden.split(",")], a.noise_init).cuda()
    if a.resume:
        sigma_net.load_state_dict(torch.load(out / "sigma.pt"))
        if "value" in ck:
            value.load_state_dict(ck["value"])
    params = list(field.parameters()) + list(sigma_net.parameters())
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0)
    clip_x = (lambda x: x.clamp(-a.denoise_clip, a.denoise_clip)) if a.denoise_clip else (lambda x: x)

    def euler(f, x, sig=None):
        """Euler sampler; with sig, the noisy chain (returned as a list of points)."""
        path = [x]
        for k in range(K):
            x = clip_x(x + field(f, x, torch.full((len(f), 1), k / K, device="cuda")) / K)
            if sig is not None and k >= K - (a.noise_steps or K):
                e = sig * torch.randn_like(x)
                if a.noise_exec_only:
                    e[:, EXEC_STEPS * ACT_DIM:] = 0
                x = x + (e.clamp(-a.randn_clip * sig, a.randn_clip * sig) if a.randn_clip else e)
            path.append(x)
        return path
    gamma = GAMMA ** EXEC_STEPS

    def q_in(x):
        """sampled normalized chunk -> the critic's input: executed part, clipped to the action space, renormalized"""
        raw = agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)[:, :EXEC_STEPS]
        return act_norm_chunk(agent.act_norm, raw.flatten(1))

    @torch.no_grad()
    def q_policy(f):
        """E_pi Q(s, .) is estimated with the training (noisy) policy; f: features, returns a sampled critic input"""
        return q_in(euler(f, torch.randn(len(f), D, device="cuda"), sigma_net(f))[-1])

    def act_fn(mode):
        """mode: 'sde' (training rollouts, records features and the chain), 'ode' (random noise), 'zero'."""
        @torch.no_grad()
        def act(raw, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = policy.features(agent.obs_batch(raw)).float()
            x = torch.zeros(len(f), D, device="cuda") if mode == "zero" else torch.randn(len(f), D, device="cuda")
            if mode != "sde":
                x = policy.sample(None, noise=x, feat=f).float() if a.denoise_clip is None else euler(f, x)[-1]
                return agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
            path = euler(f, x, sigma_net(f))
            path[-1] = clip_x(path[-1])
            return agent.act_norm.inv(path[-1].view(len(f), -1, ACT_DIM)).clamp(-1, 1), torch.cat([f] + path, -1)

        return act

    log = open(out / "eval.csv", "a" if a.resume else "w", newline="")
    w = csv.writer(log)
    env_steps = 0
    if a.resume:
        with open(out / "eval.csv") as fh:
            env_steps = int(list(csv.reader(fh))[-1][1])
    else:
        w.writerow(["iter", "env_steps", "success", "success_zero", "collect_success", "sigma", "time"])
    t0, stats = time.time(), {}
    for it in range(start, a.iters + 1):
        if it % a.eval_every == 0 and not (a.resume and it == start):
            sr = [float(rollout.run(act_fn(m), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)["success"].mean())
                  for m in ("ode", "zero")]
            w.writerow([it, env_steps, *sr, stats.get("collect_success", ""), stats.get("sigma", ""), time.time() - t0])
            log.flush()
            print(f"{name} iter {it} ({env_steps} env steps): success {sr[0]:.3f}  zero-noise {sr[1]:.3f}  "
                  + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()) + f"  {time.time() - t0:.0f}s", flush=True)
            agent.save(out / "last.pt", policy, extra=dict(args=vars(a), sft_args=sft_args, iter=it, value=value.state_dict()))
            torch.save(sigma_net.state_dict(), out / "sigma.pt")
        if it == a.iters:
            break
        res = rollout.run(act_fn("sde"), a.episodes, seed=COLLECT_SEED + it * a.episodes + a.seed * 10 ** 6,
                          exec_steps=EXEC_STEPS, record=True, record_images=False)
        env_steps += int(res["length"].sum())
        # ---- decision-level batch (episodes contiguous, each ending with done = 1)
        feat, path, priv, npriv, r, done = [], [], [], [], [], []
        for tr in res["trajs"]:
            c = chunk_transitions(tr, shaping=a.dense_shaping)
            ex = torch.as_tensor(tr["extra"])
            feat.append(ex[:, :-(K + 1) * D])
            path.append(ex[:, -(K + 1) * D:].view(len(ex), K + 1, D))
            priv.append(torch.as_tensor(c["priv"]))
            npriv.append(torch.as_tensor(c["next_priv"]))
            r.append(torch.as_tensor(c["reward"]))
            d = torch.zeros(len(c["t"]))
            d[-1] = 1.0  # success: terminal; time limit: treated as terminal too (as in train_fpo.py)
            done.append(d)
        feat, path, r, done = (torch.cat(v).cuda() for v in (feat, path, r, done))
        priv, npriv = priv_norm(torch.cat(priv).cuda()), priv_norm(torch.cat(npriv).cuda())
        N = len(feat)
        if a.q_adv:
            ends = torch.cumsum(torch.tensor([len(t["extra"]) for t in res["trajs"]]), 0) - 1
            nfeat = torch.cat([feat[1:], feat[-1:]])
            nfeat[ends.cuda()] = feat[ends.cuda()]  # last decision of an episode: terminal (done = 1), any value works
            acts = act_norm_chunk(agent.act_norm, torch.cat(
                [torch.as_tensor(chunk_transitions(tr)["act"]) for tr in res["trajs"]]).cuda())
            buf.add(priv=priv, next_priv=npriv, inp=acts, next_feat=nfeat, reward=r, done=done)
            qls = []
            for _ in range(int(a.q_utd * N)):
                b = buf.sample(256)
                ql = q.td_loss(b, q_policy(b["next_feat"]))
                opt_q.zero_grad(set_to_none=True)
                ql.backward()
                opt_q.step()
                q.update_target()
                qls.append(ql.item())
        with torch.no_grad():
            v, vn = value(priv), value(npriv)
            delta = r + gamma * (1 - done) * vn - v
            adv, last = torch.zeros_like(delta), 0.0
            for i in range(N - 1, -1, -1):
                last = delta[i] + gamma * a.gae_lambda * (1 - done[i]) * last
                adv[i] = last
            ret = adv + v
            if a.q_adv:
                qa = torch.cat([q(priv[i], acts[i]).mean(0) for i in torch.arange(N, device="cuda").split(1024)])
                qb = torch.cat([torch.stack([q(priv[i], q_policy(feat[i])).mean(0) for _ in range(a.q_samples)]).mean(0)
                                for i in torch.arange(N, device="cuda").split(1024)])
                adv = qa - qb
            old = torch.cat([chain_logp(field, sigma_net, feat[i], path[i], a.ratio_steps, a.chain_ratio,
                                        a.denoise_clip, a.noise_steps)[0] for i in torch.arange(N, device="cuda").split(1024)])
        if a.q_adv:
            stats_q = dict(q_loss=float(np.mean(qls)), q_adv_std=float(adv.std()))
        stats = dict(**(stats_q if a.q_adv else {}), value_ev=float(1 - (ret - v).var() / ret.var().clamp(min=1e-12)), collect_success=float(res["success"].mean()), decisions=N,
                     sigma=float(sigma_net(feat[:1024]).mean().detach()))
        mb = a.minibatch_size or (N + a.minibatches - 1) // a.minibatches
        vls, cfs, kls, stop = [], [], [], False
        for _ in range(a.epochs):
            parts = torch.randperm(N, device="cuda").split(mb)
            for j, i in enumerate(parts):
                n_acc = min(a.grad_accum, len(parts) - j // a.grad_accum * a.grad_accum)  # minibatches in this step
                vl = F.mse_loss(value(priv[i]), ret[i])
                (vl / n_acc).backward()
                vls.append(vl.item())
                if it >= start + a.value_warmup:
                    new, ent = chain_logp(field, sigma_net, feat[i], path[i], a.ratio_steps, a.chain_ratio,
                                          a.denoise_clip, a.noise_steps)
                    lr_ = new - old[i]
                    ratio = lr_.exp()  # (b, K): one ratio per flow step; (b, 1) with --chain-ratio
                    A = adv[i]
                    A = ((A - A.mean()) / (A.std() + 1e-8 if len(A) > 1 else 1.0))[:, None]  # a size-1 tail minibatch has no std
                    pl = torch.max(-A * ratio, -A * ratio.clamp(1 - a.clip, 1 + a.clip)).mean() - a.ent_coef * ent.mean()
                    (pl / n_acc).backward()
                    cfs.append(((ratio - 1).abs() > a.clip).float().mean().item())
                    kls.append(((ratio - 1) - lr_).mean().item())
                if (j + 1) % a.grad_accum and j + 1 < len(parts):
                    continue
                opt_v.step()
                opt_v.zero_grad(set_to_none=True)
                if it >= start + a.value_warmup:
                    torch.nn.utils.clip_grad_norm_(params, a.max_grad_norm)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    if a.target_kl is not None and kls[-1] > a.target_kl:
                        stop = True
                        break
            if stop:
                break
        stats.update(kl_stop=float(stop))
        stats.update(value_loss=float(np.mean(vls)), clipfrac=float(np.mean(cfs)) if cfs else 0.0,
                     approx_kl=float(np.mean(kls)) if kls else 0.0)

if __name__ == "__main__":
    main()
