"""Baseline A6: RMA (Rapid Motor Adaptation, Kumar, Fu, Pathak & Malik, RSS 2021): adaptation is its single mechanism
for the dynamics. No real data; trained under the broad prior dr.PRIOR with visual DR (as every DR baseline), on the
frozen policy of baseline A2 (DR demos with visual DR; the SFT encoder alone fails under visual DR, so residual RL on it
gets no reward), i.e. A6 = A4 + adaptation.

  phase 1  residual TD3 (train_rl.py / train_ours.py) whose actor is conditioned on an extrinsics latent
           z = mu(xi), mu an MLP of the env's true (normalized) xi: friction, mass, restitution, finger, delay, gain,
           rho, tol; mu is trained end to end through the actor loss. The privileged critic also reads xi.
  phase 2  adaptation module phi: the last H decisions' (proprio, executed chunk) history -> z_hat, regressed onto
           mu(xi) (mu frozen) on the policy's own rollouts with z_hat in the loop (RMA's on-policy phase 2)
  deploy   actor(features, phi(history), base chunk); no xi
Usage: train_rma.py <Task> [--iters 200] [--phase2-iters 50]
Run: rl_runs/fp/<Task>_rma_d<D>_h0_s0/last.pt (diag/unified_eval.py loads "_rma" runs with phi)
"""
import argparse
import copy
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import dr  # noqa: E402
from fp.agent import EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import QModel, Replay, act_norm_chunk, chunk_transitions  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from train_ours import DEMOS, base_checkpoint  # noqa: E402
from train_rl import COLLECT_SEED, Actor, Residual  # noqa: E402

XI = ("friction", "mass", "restitution", "finger", "delay", "gain", "rho", "tol")
HIST = 6  # decisions of history for phi (6 x 8 = 48 control steps, RMA: 50)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def xi_norm(u):
    """The envs' current xi, each parameter mapped to [-1, 1] over the prior's range (log for log grids): (N, 8)."""
    v = u.dr_values()
    out = []
    for k in XI:
        d = dr.PRIOR[k]
        lo, hi, x = d.points.min(), d.points.max(), np.asarray(v[k], dtype=np.float64)
        if d.log:
            lo, hi, x = np.log(lo), np.log(hi), np.log(x)
        out.append(2 * (x - lo) / (hi - lo) - 1)
    return torch.as_tensor(np.stack(out, 1), dtype=torch.float32, device="cuda")


class RMAActor(nn.Module):
    """[features, xi, base chunk] -> residual; mu(xi) = z inside (phase 1); with_z for deployment."""

    def __init__(self, fdim, exec_dim, bound, z_dim=8):
        super().__init__()
        self.fdim, self.xdim = fdim, len(XI)
        self.mu = nn.Sequential(nn.Linear(self.xdim, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                                nn.Linear(128, z_dim))
        self.pi = Actor(fdim + z_dim + exec_dim, exec_dim, bound, stochastic=False)

    def forward(self, x, deterministic=False):
        f, xi, be = x[:, :self.fdim], x[:, self.fdim:self.fdim + self.xdim], x[:, self.fdim + self.xdim:]
        return self.with_z(f, self.mu(xi), be)

    def with_z(self, f, z, be):
        return self.pi(torch.cat([f, z, be], -1))


class Adapter(nn.Module):
    """phi: history (H decisions of normalized proprio + executed normalized chunk) + current proprio -> z_hat."""

    def __init__(self, prop_dim, exec_dim, z_dim=8):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(HIST * (prop_dim + exec_dim) + prop_dim, 512), nn.ELU(),
                                 nn.Linear(512, 256), nn.ELU(), nn.Linear(256, z_dim))

    def forward(self, h):
        return self.net(h)


class History:
    """Per-env history of (normalized proprio, executed chunk) at the decision steps; reset at t = 0."""

    def __init__(self, prop_norm, exec_dim):
        self.prop_norm, self.exec_dim, self.buf = prop_norm, exec_dim, None

    def input(self, raw, t):
        p = self.prop_norm(raw["proprio"].float())
        if t == 0 or self.buf is None or len(self.buf[0][0]) != len(p):
            self.buf = [(p, torch.zeros(len(p), self.exec_dim, device=p.device))] * HIST
        return torch.cat([torch.cat([q, c], -1) for q, c in self.buf] + [p], -1), p

    def push(self, p, chunk):
        self.buf = self.buf[1:] + [(p, chunk)]


class RMA(Residual):
    def __init__(self, base, priv_dim, a):
        super().__init__(base, priv_dim, a)
        self.obs_dim = self.feat_dim
        self.actor = RMAActor(self.obs_dim, self.exec_dim, a.res_scale).cuda()
        self.actor_t = copy.deepcopy(self.actor)
        self.opt_a = torch.optim.Adam(self.actor.parameters(), lr=a.lr)
        self.feat_dim = self.obs_dim + len(XI)  # recorded extra = [features, xi, base chunk] (Residual.update splits)
        self.q = QModel(priv_dim + len(XI), self.inp_dim).cuda()
        self.opt_q = torch.optim.Adam(self.q.net.parameters(), lr=a.lr)
        prop_dim = base.norms["prop"]["lo"].shape[0]
        self.phi = Adapter(prop_dim, self.exec_dim).cuda()

    def act_fn(self, u=None, deterministic=False, base_noise=False, adapt=False, record=None):
        """u: the DR env (true xi, phase 1 / phase-2 targets); adapt: z_hat = phi(history) (phase 2, deployment);
        record: list collecting (history input, xi) pairs."""
        hist = History(self.base.prop_norm, self.exec_dim)

        @torch.no_grad()
        def act(raw, t):
            f = self.feats(raw)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = self.base.policy.sample(None, feat=f).float()
            be = x[:, :self.exec_dim]
            h, p = hist.input(raw, t)
            xi = xi_norm(u) if u is not None else None
            if base_noise:
                d = torch.zeros_like(be)
            elif adapt:
                d = self.actor.with_z(f, self.phi(h), be)[0]
            else:
                d = self.actor(torch.cat([f, xi, be], -1))[0]
            if not deterministic and not base_noise:
                d = d + self.a.expl_noise * self.a.res_scale * torch.randn_like(d)
            if record is not None:
                record.append((h.clone(), xi.clone()))
            hist.push(p, be + d)
            x = torch.cat([be + d, x[:, self.exec_dim:]], -1)
            return self.to_raw(x), torch.cat([f, xi if xi is not None else torch.zeros(len(f), len(XI), device="cuda"),
                                              be], -1)

        return act


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--base", default="dr", help="dr (default: baseline A2's policy) | sft | stage1 | a checkpoint")
    ap.add_argument("--res-l2", type=float, default=0.01)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--phase2-iters", type=int, default=50)
    ap.add_argument("--phase2-updates", type=int, default=200, help="phi gradient steps per phase-2 iteration")
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--utd", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--res-scale", type=float, default=0.2)
    ap.add_argument("--expl-noise", type=float, default=0.15)
    ap.add_argument("--capacity", type=int, default=500_000)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--reconf-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task, D = f"{a.task}-v1", DEMOS[f"{a.task}-v1"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    base_ck = base_checkpoint(a.task, a.base)
    base, _ = PolicyAgent.load(base_ck)
    base.policy.eval().requires_grad_(False)
    priv_dim = base.norms["priv"]["lo"].shape[0]
    name = f"{a.task}_rma_d{D}_h0_s0"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    a.method, a.sft, a.name = "rma", base_ck, name
    spec = dr.prior_spec()
    env = dr.make_dr_env(task, a.envs, spec, seed=a.seed, visual=True)
    u = env.unwrapped
    rollout = Rollout(task, a.envs, env=env, release_before_reset=True)
    m = RMA(base, priv_dim, a)
    buf = Replay(a.capacity)
    logf = open(out / "eval.csv", "w", newline="")
    w = csv.writer(logf)
    w.writerow(["phase", "iter", "env_steps", "success", "collect_success", "loss", "time"])
    t0, env_steps, stats = time.time(), 0, {}

    def save(phase, it):
        torch.save(dict(actor=m.actor.state_dict(), phi=m.phi.state_dict(), q=m.q.state_dict(), args=vars(a),
                        sft=base_ck, phase=phase, iter=it), out / "last.pt")

    def evaluate(phase, it, adapt):
        res = rollout.run(m.act_fn(u, deterministic=True, adapt=adapt, base_noise=phase == 1 and it == 0),
                          a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
        sr = float(res["success"].mean())
        w.writerow([phase, it, env_steps, sr, stats.get("collect_success", ""), stats.get("loss", ""),
                    time.time() - t0])
        logf.flush()
        log(f"{name} phase {phase} iter {it}: prior-DR sim success {sr:.3f} ({'phi' if adapt else 'true xi'})  "
            + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()))

    # ---- phase 1: policy with the true xi
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            evaluate(1, it, adapt=False)
            save(1, it)
        if it == a.iters:
            break
        if it and it % a.reconf_every == 0:
            env.reset(seed=it, options=dict(reconfigure=True))
        res = rollout.run(m.act_fn(u, base_noise=it < a.warmup), a.envs,
                          seed=COLLECT_SEED + it * a.envs + a.seed * 10 ** 6, exec_steps=EXEC_STEPS, record=True,
                          record_images=False)
        env_steps += int(res["length"].sum())
        n = 0
        for tr in res["trajs"]:
            c = chunk_transitions(tr)
            ex = torch.as_tensor(tr["extra"], device="cuda")
            xi = ex[:, m.obs_dim:m.feat_dim]
            pn = lambda s: torch.cat([m.priv_norm(torch.as_tensor(s, device="cuda")), xi[:len(s)]], -1)
            done = torch.as_tensor(c["done"], device="cuda")
            done[-1] = 1.0
            buf.add(priv=pn(c["priv"]), next_priv=pn(c["next_priv"]),
                    inp=act_norm_chunk(base.act_norm, torch.as_tensor(c["act"], device="cuda")), feat=ex,
                    next_feat=torch.cat([ex[1:], ex[-1:]]), reward=torch.as_tensor(c["reward"], device="cuda"),
                    done=done)
            n += len(c["t"])
        stats = dict(collect_success=float(res["success"].mean()))
        if it + 1 < a.warmup:
            continue
        acc = {}
        for _ in range(int(a.utd * n)):
            for k, v in m.update(buf.sample(a.batch)).items():
                acc.setdefault(k, []).append(v)
        stats.update({k: float(np.mean(v)) for k, v in acc.items()})
    # ---- phase 2: adaptation module on its own rollouts
    m.actor.requires_grad_(False)
    opt = torch.optim.Adam(m.phi.parameters(), lr=1e-3)
    H, Z = [], []
    stats = {}
    for it in range(a.phase2_iters + 1):
        if it % a.eval_every == 0 or it == a.phase2_iters:
            evaluate(2, it, adapt=True)
            save(2, it)
        if it == a.phase2_iters:
            break
        if it and it % a.reconf_every == 0:
            env.reset(seed=10 ** 4 + it, options=dict(reconfigure=True))
        rec = []
        res = rollout.run(m.act_fn(u, adapt=True, deterministic=True, record=rec), a.envs,
                          seed=COLLECT_SEED + 10 ** 6 + it * a.envs, exec_steps=EXEC_STEPS)
        with torch.no_grad():
            for h, xi in rec:
                H.append(h)
                Z.append(m.actor.mu(xi))
        Hc, Zc = torch.cat(H)[-100_000:], torch.cat(Z)[-100_000:]  # the latest 100k decisions
        ls = []
        for _ in range(a.phase2_updates):
            i = torch.randint(len(Hc), (512,), device="cuda")
            loss = F.mse_loss(m.phi(Hc[i]), Zc[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ls.append(loss.item())
        stats = dict(collect_success=float(res["success"].mean()), loss=float(np.mean(ls)))
    (out / "done").write_text(f"{a.iters} + {a.phase2_iters} iters, {env_steps} env steps, {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
