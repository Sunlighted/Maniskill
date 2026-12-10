"""Shared pieces of the identification baselines B1 (bl_sysid.py), B2 (bl_bayessim.py) and B3 (bl_asid.py).

xi_all: every parameter the benchmark can perturb, estimated by ONE estimator per baseline (BASELINES.md), on the
unit cube: dr.PRIOR (physics T_p, control T_c, spawn scale rho_0, tolerance R) plus dr.VIS_PARAMS (parametric
visual DR, Z). Log-grid parameters are mapped in log space; integer ones (delay, texture ids, env map) are rounded.

Discrepancies / likelihoods against the real data (the same signals our calibration reads, calibrate.py):
  replay     calibrate.replay: multiple-shooting TCP error + final object-pose error of the real commanded actions
  rho_0      Gaussian-KDE likelihood of the perceived initial object positions under the spawn distribution scaled by s
  R          success labels vs perceived final poses, P(success | k)
  Z          frozen SFT-encoder features of the real frame-0 images (collect_real.py --images) vs sim images rendered at
             the same (perceived) initial states under the candidate visual parameters
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import calibrate  # noqa: E402
import dr  # noqa: E402
import human_oracle as ho  # noqa: E402

REAL = ROOT / "rl_runs" / "ours" / "real"
VISUAL_CELLS = ("Z1", "Z2", "Z3", "G", "G+")
PHYS = ("friction", "mass", "restitution", "finger")
CTRL = ("delay", "gain")
DYN = PHYS + CTRL


def xi_space(names=None):
    """{name: Dist} of xi_all (or of `names`), in a fixed order."""
    full = {**dr.PRIOR, **dr.vis_prior()}
    return {k: full[k] for k in (names or full)}


def to_unit(space, xi):
    """{name: value} -> (d,) in [0, 1]."""
    out = []
    for k, d in space.items():
        lo, hi = d.points.min(), d.points.max()
        v = float(xi[k])
        out.append((np.log(v) - np.log(lo)) / (np.log(hi) - np.log(lo)) if d.log else (v - lo) / max(hi - lo, 1e-12))
    return np.clip(np.array(out), 0, 1)


def from_unit(space, x):
    """(..., d) in [0, 1] -> {name: (...) array}, integer parameters rounded."""
    x = np.clip(np.asarray(x, dtype=np.float64), 0, 1)
    out = {}
    for j, (k, d) in enumerate(space.items()):
        lo, hi = d.points.min(), d.points.max()
        v = np.exp(np.log(lo) + x[..., j] * (np.log(hi) - np.log(lo))) if d.log else lo + x[..., j] * (hi - lo)
        out[k] = np.rint(v) if d.integer else v
    return out


def nominal_xi():
    return {**dr.NOMINAL, **dr.VIS_NOMINAL}


# ---------------------------------------------------------------------------------------------------------------------
def load_real(task, cell):
    """(physics episodes, image episodes or None). Z cells have the nominal physics: their replay data is the A cell's
    (collect_real.py), their images are the cell's own."""
    t = task.replace("-v1", "")
    phys = pickle.load(open(REAL / f"{t}_{'A' if cell in VISUAL_CELLS else cell.replace(':', '')}.pkl", "rb"))
    p = REAL / f"{t}_{cell.replace(':', '')}.images.pkl"
    imgs = pickle.load(open(p, "rb"))["episodes"] if p.exists() else None
    return phys["episodes"], imgs


class RhoLik:
    """log p(perceived initial positions | s), vectorized over s (calibrate.calib_rho's KDE)."""

    def __init__(self, task, eps, n_nominal=2000):
        objects = ho.OBJECTS[task]
        env = dr.make_dr_env(task, 500, {}, obs_mode="state", calibrate_rho=False)
        u = env.unwrapped
        offs = []
        for b in range(n_nominal // 500):
            env.reset(seed=list(range(9 * 10 ** 7 + b * 500, 9 * 10 ** 7 + (b + 1) * 500)))
            offs.append(np.concatenate([getattr(u, n).pose.p[:, :2].cpu().numpy() for n in objects], 1))
        env.close()
        nom = np.concatenate(offs)
        self.c = nom.mean(0)
        self.nom = nom - self.c
        self.real = np.stack([np.concatenate([e["obj_start"][n][:2] for n in objects]) for e in eps]) - self.c
        self.h2 = calibrate.PERC_BIAS ** 2 + calibrate.PERC_NOISE ** 2 + 0.002 ** 2

    def __call__(self, s):
        s = np.atleast_1d(s)
        out = np.zeros(len(s))
        for k, v in enumerate(s):
            lk = -((self.real[:, None] - v * self.nom[None]) ** 2).sum(-1) / (2 * self.h2)
            out[k] = (np.log(np.exp(lk - lk.max(1, keepdims=True)).mean(1)) + lk.max(1)).sum()
        return out


def tol_loglik(task, eps, ks):
    """log P(success labels | perceived final poses, k), vectorized over k (calibrate.calib_tol)."""
    from scipy.stats import norm

    ks = np.atleast_1d(np.asarray(ks, dtype=np.float64))
    logl = np.zeros(len(ks))
    for e in eps:
        if task == "PickCube-v1":
            margin = 0.025 / ks - np.linalg.norm(e["obj_end"]["cube"][:3] - e["goal"])
        elif task == "StackCube-v1":
            from daily import TASKS, half_extents

            hb = half_extents(*TASKS["StackCube-v1"]["objects"]["cubeB"])
            margin = min(hb[0], hb[1]) / ks - np.linalg.norm(e["obj_end"]["cubeA"][:2] - e["obj_end"]["cubeB"][:2])
        elif task == "PullCubeTool-v1":
            d0 = np.linalg.norm(e["obj_start"]["cube"][:2] - e["base"])
            margin = d0 - ks * (d0 - 0.6) - np.linalg.norm(e["obj_end"]["cube"][:2] - e["base"])
        else:
            raise NotImplementedError(task)
        p = norm.cdf(margin / calibrate.SIGMA_OBJ)
        logl += np.log(np.clip(p if e["success"] else 1 - p, 1e-6, 1))
    return logl


# ---------------------------------------------------------------------------------------------------------------------
class Encoder:
    """The frozen camera encoder of the task's SFT policy (the one every method starts from)."""

    def __init__(self, task):
        from fp.agent import PolicyAgent

        agent, _ = PolicyAgent.load(ROOT / "rl_runs" / "fp" / calibrate.SFT[task] / "ckpt_50000.pt")
        self.enc = agent.policy.enc.eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, base, hand, batch=256):
        out = []
        for i in range(0, len(base), batch):
            ims = [torch.as_tensor(np.asarray(x[i:i + batch]), device="cuda") for x in (base, hand)]
            out.append(self.enc(ims).float().cpu())
        return torch.cat(out).numpy()


def render_states(task, states, vis, seed=0):
    """Frame-0 camera images of N initial states (dicts with qpos0, obj_start {name: (7,)}, goal) under per-env visual
    parameters vis {vis_param: (N,) array}; returns base, hand uint8 arrays (N, H, W, 3)."""
    N = len(states)
    spec = {k: np.asarray(v, dtype=np.float64) for k, v in vis.items()}
    env = dr.make_dr_env(task, N, spec, seed=seed, visual=True, obs_mode="rgb", calibrate_rho=False)
    init = dict(qpos=np.stack([s["qpos0"] for s in states]),
                objects={n: np.stack([s["obj_start"][n] for s in states]) for n in ho.OBJECTS[task]},
                goal=None if states[0]["goal"] is None else np.stack([s["goal"] for s in states]))
    obs, _ = env.reset(seed=list(range(N)), options=dict(dr_init=init))
    ims = [obs["sensor_data"][c]["rgb"].cpu().numpy() for c in ("base_camera", "hand_camera")]
    env.close()
    return ims[0], ims[1]


def render_initial(task, img_eps, vis, seed=0):
    """The real episodes' (perceived) initial states under every candidate's visual parameters vis {name: (C,)}:
    base, hand uint8 arrays (C, E, H, W, 3)."""
    C, E = len(next(iter(vis.values()))), len(img_eps)
    ci, ei = np.unravel_index(np.arange(C * E), (C, E))
    base, hand = render_states(task, [img_eps[e] for e in ei], {k: np.asarray(v)[ci] for k, v in vis.items()}, seed)
    return base.reshape(C, E, *base.shape[1:]), hand.reshape(C, E, *hand.shape[1:])


def real_features(enc, img_eps):
    return enc(np.stack([e["base_camera"] for e in img_eps]), np.stack([e["hand_camera"] for e in img_eps]))


# ---------------------------------------------------------------------------------------------------------------------
class CMAES:
    """Minimal (mu / mu_w, lambda)-CMA-ES (Hansen 2016 tutorial) on the unit cube (samples clipped)."""

    def __init__(self, x0, sigma=0.25, popsize=None, seed=0):
        self.n = n = len(x0)
        self.lam = popsize or 4 + int(3 * np.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
        self.m, self.sigma = np.asarray(x0, dtype=np.float64), sigma
        self.C, self.pc, self.ps = np.eye(n), np.zeros(n), np.zeros(n)
        self.rng = np.random.default_rng(seed)
        self.best = (np.inf, self.m.copy())

    def ask(self):
        vals, B = np.linalg.eigh(self.C)
        self._B, self._D = B, np.sqrt(np.maximum(vals, 1e-20))
        self._z = self.rng.standard_normal((self.lam, self.n))
        self._y = self._z @ (self._B * self._D).T
        return np.clip(self.m + self.sigma * self._y, 0, 1)

    def tell(self, X, f):
        f = np.asarray(f)
        idx = np.argsort(f)
        if f[idx[0]] < self.best[0]:
            self.best = (float(f[idx[0]]), np.asarray(X[idx[0]]).copy())
        y = self._y[idx[:self.mu]]
        yw = self.w @ y
        self.m = self.m + self.sigma * yw
        Cinvsqrt = self._B @ np.diag(1 / self._D) @ self._B.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * Cinvsqrt @ yw
        hs = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** 2) < (1.4 + 2 / (self.n + 1)) * self.chin
        self.pc = (1 - self.cc) * self.pc + hs * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.C = ((1 - self.c1 - self.cmu) * self.C + self.c1 * (np.outer(self.pc, self.pc)
                  + (1 - hs) * self.cc * (2 - self.cc) * self.C) + self.cmu * (y.T * self.w) @ y)
        self.sigma *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.m = np.clip(self.m, 0, 1)


def point_spec(xi):
    """{name: value} -> a dr spec of point masses (delay / ids as ints)."""
    return {k: float(v) for k, v in xi.items()}


def marginal_spec(space, samples):
    """Posterior samples {name: (S,) array} -> factorized dr spec: per-parameter histogram on the prior grid."""
    spec = {}
    for k, d in space.items():
        pts = d.points
        x = np.log(samples[k]) if d.log else samples[k]
        g = np.log(pts) if d.log else pts
        idx = np.abs(x[:, None] - g[None]).argmin(1)
        p = np.bincount(idx, minlength=len(pts)).astype(float) + 1e-3
        spec[k] = dr.Dist(pts, p, log=d.log, integer=d.integer)
    return spec
