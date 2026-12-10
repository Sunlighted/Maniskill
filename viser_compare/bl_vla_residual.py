"""Frozen base + simulation-trained residual baselines from the VLA post-training literature (BASELINES.md), on our frozen
SFT flow policy (the VLA's stand-in). Both train the residual in the nominal simulator (no dynamics DR, no SysID) with
train_ours.py's residual TD3 (privileged critic, sparse reward, --lambda-u 0); they differ in what the residual sees.

A7  Object-Centric Residual RL (Kim et al. 2026, arXiv 2606.18953): ObjPoseResidual. The residual actor reads the task
    objects' 6-DoF poses (+ the goal position, a task specification), proprio and the base action chunk, no images, so the
    residual itself is immune to the visual gap. Training: per-episode noise level sigma ~ U(0, max) and per-decision
    uniform noise U(-sigma, sigma) on every position component (max 5 mm), a random rotation of angle U(-sigma_q,
    sigma_q) (max 0.1 rad), and pose dropout (p = 0.1: the object poses are zeroed). Deployment / evaluation: the poses
    come from a pose estimator, here beta's perception model (collect_real.Perception: per-episode bias 4 mm (z: 2 mm),
    3 deg yaw, 1 mm per read), so estimation errors at test time hit the policy (the paper uses FoundationPose).
        train_ours.py <Task> nominal --calib nominal --base sft --visual none --lambda-u 0 --residual-obs objpose
                      --prefix ocres
C3  VLaRL (Saito et al. 2026, arXiv 2609.30868): MappedResidual. The residual reads the frozen SFT features (the pooled VLA
    latent) + proprio + the base chunk, like the gap table's Residual row; a latent mapper M, trained on the cell's 10
    real beta episodes (images), shifts the simulated encoder features toward the real feature distribution, and the
    mapped features feed both the frozen base and the residual during simulation training. At deployment the mapper is
    dropped (raw real features). M(f) = f + s * MLP(f) with s initialized to 0 (identity at start); loss: Sinkhorn
    divergence (eps 0.05, 50 iterations) with cost ||M(f_sim) - f_real||^2 / D + 0.5 (tau_sim - tau_real)^2, tau =
    normalized trajectory progress (soft frame correspondence); features standardized by the real features' scale. The
    simulated counterpart of the real episodes: the same commanded actions replayed open loop in the nominal sim from
    the perceived initial states, rendered in variant A (the paper replays its demos in a digital twin). Not included:
    the wrist-force input (not part of our observation) and the demo-action regularizer (every residual row keeps the
    same residual L2 term).
        bl_vla_residual.py <Task> <cell>   -> rl_runs/ours/vlarl/<Task>_<cell>.mapper.pt   (needs collect_real.py --images)
        train_ours.py <Task> <cell> --calib nominal --base sft --visual none --lambda-u 0
                      --mapper rl_runs/ours/vlarl/<Task>_<cell>.mapper.pt --prefix vlarl
    diag/unified_eval.py evaluates C3 as a plain residual (no mapper) and A7 with beta's perception.
"""
import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from human_oracle import OBJECTS  # noqa: E402
from train_rl import Residual  # noqa: E402

GOAL_TASKS = ("PickCube-v1",)  # tasks whose goal position is part of the task specification
SIG_P, SIG_Q, P_DROP = 0.005, 0.1, 0.1
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def _task(t):
    return t if t.endswith("-v1") else f"{t}-v1"


def qmul(a, b):
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


class ObjPoseResidual(Residual):
    """A7: the residual actor reads [object poses (+ goal), normalized proprio] instead of the frozen image features."""

    def __init__(self, base, priv_dim, a):
        self.task = _task(a.task)
        self.objects = OBJECTS[self.task]
        self.obj_dim = 7 * len(self.objects) + (3 if self.task in GOAL_TASKS else 0)
        super().__init__(base, priv_dim, a, feat_dim=self.obj_dim + base.policy.hparams["prop_dim"])
        self.u, self.mode, self.batch = None, "train", 0

    def bind(self, u, mode):
        """u: the unwrapped env the rollouts run in; mode: 'train' (noise injection + dropout) | 'beta' (perception)."""
        self.u, self.mode = u, mode
        return self

    def obj_obs(self, t):
        u, dev = self.u, self.u.device
        P = [getattr(u, n).pose.p.float() for n in self.objects]
        Q = [getattr(u, n).pose.q.float() for n in self.objects]
        N = len(P[0])
        if self.mode == "train":
            if t == 0:
                self.sp = torch.rand(N, 1, device=dev) * SIG_P
                self.sq = torch.rand(N, device=dev) * SIG_Q
            for i in range(len(P)):
                P[i] = P[i] + (2 * torch.rand(N, 3, device=dev) - 1) * self.sp
                ax = torch.nn.functional.normalize(torch.randn(N, 3, device=dev), dim=-1)
                ang = (2 * torch.rand(N, device=dev) - 1) * self.sq
                dq = torch.cat([torch.cos(ang / 2)[:, None], torch.sin(ang / 2)[:, None] * ax], -1)
                Q[i] = qmul(dq, Q[i])
        else:  # beta's pose estimator
            from collect_real import Perception

            if t == 0:
                self.perc = Perception(self.objects, N, np.random.default_rng([self.batch, 11]))
                self.batch += 1
            for i, n in enumerate(self.objects):
                p, q = self.perc(n, P[i].cpu().numpy(), Q[i].cpu().numpy())
                P[i] = torch.as_tensor(p, device=dev, dtype=torch.float32)
                Q[i] = torch.as_tensor(q, device=dev, dtype=torch.float32)
        parts = []
        for p, q in zip(P, Q):
            parts += [p * 10, q * torch.where(q[:, :1] < 0, -1.0, 1.0)]
        v = torch.cat(parts, -1)
        if self.mode == "train":
            v = v * (torch.rand(N, 1, device=dev) >= P_DROP)
        if self.task in GOAL_TASKS:
            v = torch.cat([v, u.goal_site.pose.p.float() * 10], -1)
        return v

    def act_fn(self, deterministic=False, base_noise=False):
        @torch.no_grad()
        def act(raw, t):
            f = self.feats(raw)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = self.base.policy.sample(None, feat=f).float()
            base_exec = x[:, :self.exec_dim]
            inp = torch.cat([self.obj_obs(t), self.base.prop_norm(raw["proprio"]).float(), base_exec], -1)
            d = torch.zeros_like(base_exec) if base_noise else self.actor(inp)[0]
            if not deterministic and not base_noise:
                d = d + self.a.expl_noise * self.a.res_scale * torch.randn_like(d)
            x = torch.cat([base_exec + d, x[:, self.exec_dim:]], -1)
            return self.to_raw(x), inp

        return act


# ---------------------------------------------------------------------------------------------------------------------
class Mapper(nn.Module):
    """C3's latent mapper on the encoder features: M(f) = f + s * MLP(standardized f) * scale, s = 0 at init."""

    def __init__(self, d, width=512):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, d))
        self.s = nn.Parameter(torch.zeros(()))
        self.register_buffer("mu", torch.zeros(d))
        self.register_buffer("sd", torch.ones(d))

    def forward(self, f):
        return f + self.s * self.net((f - self.mu) / self.sd) * self.sd


class MappedResidual(Residual):
    """C3 in simulation training: encoder features mapped toward the real distribution, for the base and the residual."""

    def __init__(self, base, priv_dim, a, mapper):
        super().__init__(base, priv_dim, a)
        self.mapper, self.enc_dim = mapper.eval().requires_grad_(False), base.policy.enc.out_dim

    @torch.no_grad()
    def feats(self, raw):
        f = super().feats(raw)
        return torch.cat([self.mapper(f[:, :self.enc_dim]), f[:, self.enc_dim:]], -1)


def load_mapper(path):
    c = torch.load(path, weights_only=False)
    m = Mapper(c["d"]).cuda()
    m.load_state_dict(c["state"])
    return m


def sinkhorn(x, y, tx, ty, eps=0.05, lam=0.5, iters=50):
    """Entropic OT (dual value, uniform weights, log domain) with the cost ||x - y||^2 / D + lam (tx - ty)^2."""
    C = torch.cdist(x, y).pow(2) / x.shape[1] + lam * (tx[:, None] - ty[None]) ** 2
    n, m = C.shape
    f, g = torch.zeros(n, device=C.device), torch.zeros(m, device=C.device)
    for _ in range(iters):
        f = -eps * torch.logsumexp((g[None] - C) / eps, 1) + eps * math.log(m)
        g = -eps * torch.logsumexp((f[:, None] - C) / eps, 0) + eps * math.log(n)
    return f.mean() + g.mean()


def sinkhorn_div(x, y, tx, ty, **kw):
    return sinkhorn(x, y, tx, ty, **kw) - 0.5 * sinkhorn(x, x, tx, tx, **kw) - 0.5 * sinkhorn(y, y, ty, ty, **kw)


def real_frames(task, cell):
    """The cell's real images (collect_real.py --images): base, hand (F, H, W, 3), progress tau (F,)."""
    import h5py

    import daily_envs

    t = task.replace("-v1", "")
    d = ROOT / "demos_real" / f"{t}_{cell.replace(':', '')}" / "train" / daily_envs.daily_id(task)
    assert (d / "obs_A.h5").exists(), f"run collect_real.py {t} {cell} --images first"
    base, hand, tau = [], [], []
    with h5py.File(d / "obs_A.h5", "r") as f:
        for k in sorted(f, key=lambda s: int(s.split("_")[1])):
            b = f[k]["base_camera"][:]
            base.append(b)
            hand.append(f[k]["hand_camera"][:])
            tau.append(np.arange(len(b)) / max(len(b) - 1, 1))
    return np.concatenate(base), np.concatenate(hand), np.concatenate(tau)


def sim_frames(task, eps):
    """The sim counterpart: the real commanded actions replayed open loop in the nominal sim (variant A) from the
    perceived initial states; base, hand, tau."""
    import dr

    E = len(eps)
    env = dr.make_dr_env(task, E, {}, obs_mode="rgb", calibrate_rho=False)
    init = dict(qpos=np.stack([e["qpos"][0] for e in eps]),
                objects={n: np.stack([e["obj_start"][n] for e in eps]) for n in OBJECTS[task]},
                goal=None if eps[0]["goal"] is None else np.stack([e["goal"] for e in eps]))
    obs, _ = env.reset(seed=list(range(E)), options=dict(dr_init=init))
    T = [e["T"] for e in eps]
    acts = np.zeros((E, max(T), 7), np.float32)
    for i, e in enumerate(eps):
        acts[i, :e["T"]] = e["actions"]
        acts[i, e["T"]:, -1] = e["actions"][-1, -1]
    acts = torch.as_tensor(acts, device=env.unwrapped.device)
    fr = {c: [obs["sensor_data"][c]["rgb"].cpu().numpy()] for c in ("base_camera", "hand_camera")}
    for t in range(max(T)):
        obs, *_ = env.step(acts[:, t])
        for c in fr:
            fr[c].append(obs["sensor_data"][c]["rgb"].cpu().numpy())
    env.close()
    base = np.concatenate([np.stack([x[i] for x in fr["base_camera"][:T[i] + 1]]) for i in range(E)])
    hand = np.concatenate([np.stack([x[i] for x in fr["hand_camera"][:T[i] + 1]]) for i in range(E)])
    tau = np.concatenate([np.arange(T[i] + 1) / max(T[i], 1) for i in range(E)])
    return base, hand, tau


def main():
    import bl_common as bl

    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cell")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task, tag = f"{a.task}-v1", f"{a.task}_{a.cell.replace(':', '')}"
    torch.manual_seed(a.seed)
    eps, _ = bl.load_real(task, a.cell)
    enc = bl.Encoder(task)
    rb, rh, rt = real_frames(task, a.cell)
    fr = torch.as_tensor(enc(rb, rh), device="cuda")
    tr = torch.as_tensor(rt, device="cuda", dtype=torch.float32)
    del rb, rh
    sb, sh, st = sim_frames(task, eps)
    fs = torch.as_tensor(enc(sb, sh), device="cuda")
    ts = torch.as_tensor(st, device="cuda", dtype=torch.float32)
    log(f"{tag}: {len(fr)} real frames, {len(fs)} sim frames, feature dim {fr.shape[1]}")
    M = Mapper(fr.shape[1]).cuda()
    M.mu.copy_(fs.mean(0))
    M.sd.copy_(fs.std(0) + 1e-6)
    scale = float(fr.std(0).mean()) + 1e-6  # cost in units of the real features' typical spread
    opt = torch.optim.Adam(M.parameters(), lr=a.lr)

    def div(n=None):
        i = torch.randint(len(fs), (n or a.batch,), device="cuda")
        j = torch.randint(len(fr), (n or a.batch,), device="cuda")
        return sinkhorn_div(M(fs[i]) / scale, fr[j] / scale, ts[i], tr[j])

    with torch.no_grad():
        d0 = float(np.mean([div().item() for _ in range(8)]))
    for k in range(a.steps):
        loss = div()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k % 500 == 0 or k == a.steps - 1:
            log(f"step {k}: sinkhorn divergence {loss.item():.4f} (identity {d0:.4f}), s {M.s.item():.3f}")
    with torch.no_grad():
        d1 = float(np.mean([div().item() for _ in range(8)]))
    out = ROOT / "rl_runs" / "ours" / "vlarl"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=M.state_dict(), d=fr.shape[1], args=vars(a), div_identity=d0, div_mapped=d1,
                    frames=dict(real=len(fr), sim=len(fs))), out / f"{tag}.mapper.pt")
    log(f"wrote {out / (tag + '.mapper.pt')}: divergence {d0:.4f} -> {d1:.4f}")


if __name__ == "__main__":
    main()
