"""Baseline B4: E-DROPO, offline domain randomization (DROPO, Tiboni et al. 2023, with the entropy bonus of E-DROPO,
Fickinger et al. 2025 v1) for the dynamics parameters, inside our pipeline: only the calibration of T is swapped, the
Z / rho_0 / R parts of p(xi) and the training (our stage 2) stay ours. It is the closest relative of our T calibration
(an offline-fitted DR distribution), without the task-guided priority, the identifiability test or the posterior.

Data (DROPO's assumption, a privileged relaxation): the full simulator state of the 10 beta episodes in the real env at
every step (collect_real.py --full-state -> rl_runs/ours/real/<Task>_<cell>.full.pkl). Only this calibration reads it;
the deployed policy still sees images + proprio only. Z cells have the nominal physics: they read the A cell's file.

phi = (mu, sigma): a diagonal Gaussian over the 6 dynamics parameters (bl_common.DYN: friction, mass, restitution,
finger friction, delay, gain) on the unit cube of the prior (log-grid parameters in log space, delay rounded).
DROPO likelihood: for every window start t (every --lam control steps of every episode) each sim is set to the real
state s_t (delay buffer pre-filled with the real commanded actions before t), the real commanded actions a_t ...
a_{t+lam-1} are applied in K sims with xi_k = mu + sigma z_k (clipped to the cube; z_k: K/2 antithetic pairs of
standard normal draws, fixed for the whole run = common random numbers, so the objective is deterministic up to the
simulator's own contact noise), and the real s_{t+lam} is scored under the Gaussian fitted to the K simulated states
(diagonal: sample variance + an eps floor per dimension):
    L(phi) = mean over windows of sum_d log N(s_real,d; mean_k, var_k + eps_d)
    observation: object positions [cm] and quaternions [x100], robot qpos [x100 rad]; eps_d = (0.1 unit)^2
E-DROPO: maximize L(phi) + beta * H(N(mu, sigma)), H = sum_j log sigma_j + const, beta = 0.002 (v1, Sec. 6).
Optimizer: CMA-ES (bl_common.CMAES) on (mu, log sigma) in [0, 1]^12, sigma in [0.01, 0.5]; the result is the best
candidate. (Fresh xi samples every generation made the objective too noisy for CMA-ES: on PickCube delay:4 the search
mean ended at delay 5, gain 1.9.)

Output: rl_runs/ours/calib_dropo/<Task>_<cell>.json = our calibration of the cell (rl_runs/ours/calib/<Task>_<cell>.json,
needed first) with the 6 dynamics marginals replaced by the fitted Gaussian (histogram on the prior grid).
Training: train_ours.py <Task> <cell> --calib-dir rl_runs/ours/calib_dropo --prefix dropo

Usage: bl_dropo.py <Task> <cell> [--gens 40] [--pop 12] [--K 8] [--lam 8]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import bl_common as bl  # noqa: E402
import dr  # noqa: E402
import human_oracle as ho  # noqa: E402

OUT = ROOT / "rl_runs" / "ours" / "calib_dropo"
SIG_MIN, SIG_MAX = 0.01, 0.5
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def load_full(task, cell):
    t = task.replace("-v1", "")
    c = "A" if cell in bl.VISUAL_CELLS else cell.replace(":", "")
    path = bl.REAL / f"{t}_{c}.full.pkl"
    assert path.exists(), f"run collect_real.py {t} {cell if c != 'A' else 'A'} --full-state first"
    return pickle.load(open(path, "rb"))["episodes"]


def observe(task, state):
    """{'actors/<name>': (..., 13), 'articulations/<robot>': (..., 31)} -> (..., D) scaled observation."""
    parts = []
    for n in ho.OBJECTS[task]:
        s = state[f"actors/{n}"]
        q = s[..., 3:7] * np.sign(s[..., 3:4] + 1e-12) if isinstance(s, np.ndarray) else \
            s[..., 3:7] * torch.sign(s[..., 3:4] + 1e-12)
        parts += [s[..., :3] * 100, q * 100]
    art = [k for k in state if k.startswith("articulations/")]
    assert len(art) == 1, art
    parts.append(state[art[0]][..., 13:22] * 100)  # root pose (13) | qpos (9) | qvel (9)
    return np.concatenate(parts, -1) if isinstance(parts[0], np.ndarray) else torch.cat(parts, -1)


def unpack(x):
    """(..., 12) in [0, 1] -> mu (..., 6), sigma (..., 6) on the unit cube."""
    x = np.asarray(x, dtype=np.float64)
    return x[..., :6], np.exp(np.log(SIG_MIN) + x[..., 6:] * (np.log(SIG_MAX) - np.log(SIG_MIN)))


def loglik(task, eps, X, K, lam, seed=0, z=None):
    """L(phi) for every candidate row of X (C, 12): DROPO's windowed one-step likelihood (module doc)."""
    space = bl.xi_space(bl.DYN)
    C, E = len(X), len(eps)
    mu, sig = unpack(X)
    z = np.random.default_rng([seed, 1]).standard_normal((K, 6)) if z is None else z
    xu = np.clip(mu[:, None] + sig[:, None] * z[None], 0, 1)  # (C, K, 6)
    N = C * K * E
    ci, ki, ei = np.unravel_index(np.arange(N), (C, K, E))
    vals = bl.from_unit(space, xu[ci, ki])
    spec = {k: np.asarray(v, dtype=np.float64) for k, v in vals.items()}
    env = dr.make_dr_env(task, N, spec, seed=seed, obs_mode="state", calibrate_rho=False)
    u = env.unwrapped
    env.reset(seed=list(range(N)))
    hook = u.dr_control
    hook.reset(env, None)
    dev = u.device
    T = np.array([e["T"] for e in eps])
    Tmax = int(T.max())
    keys = list(eps[0]["state"])
    pad = lambda x, L: np.concatenate([x, np.repeat(x[-1:], L - len(x), 0)]) if len(x) < L else x[:L]
    S = {k: torch.as_tensor(np.stack([pad(e["state"][k], Tmax + 1) for e in eps]), device=dev, dtype=torch.float32)
         for k in keys}  # (E, Tmax+1, dim)
    acts = np.stack([pad(e["actions"], Tmax) for e in eps]).astype(np.float32)
    for i, e in enumerate(eps):  # after the episode's end: hold
        acts[i, e["T"]:, :-1] = 0
    acts = torch.as_tensor(acts, device=dev)
    D = int(np.max(spec["delay"])) if "delay" in spec else 0
    ei_t = torch.as_tensor(ei, device=dev)
    sim, real, valid = [], [], []
    for t0 in range(0, Tmax - lam + 1, lam):
        st = {}
        for k in keys:
            g, name = k.split("/", 1)
            st.setdefault(g, {})[name] = S[k][ei_t, t0]
        u.set_state_dict(st)
        buf = []
        for j in range(D, 0, -1):  # actions sent before t0 (before the episode: arm hold, first gripper command)
            if t0 - j >= 0:
                buf.append(acts[ei_t, t0 - j])
            else:
                a0 = torch.zeros(N, 7, device=dev)
                a0[:, -1] = acts[ei_t, 0, -1]
                buf.append(a0)
        hook.buf = buf
        for j in range(lam):
            env.step(hook(t0 + j, acts[ei_t, t0 + j])[0])
        sd = u.get_state_dict()
        sim.append(observe(task, {f"{g}/{k}": v for g, grp in sd.items() for k, v in grp.items()}).cpu().numpy())
        real.append(observe(task, {k: S[k][:, t0 + lam].cpu().numpy() for k in keys}))
        valid.append(T >= t0 + lam)
    env.close()
    sim = np.stack(sim, 1).reshape(C, K, E, len(valid), -1)  # (C, K, E, W, D)
    real, valid = np.stack(real, 1), np.stack(valid, 1)  # (E, W, D), (E, W)
    m, v = sim.mean(1), sim.var(1) + 0.1 ** 2
    ll = (-0.5 * (real[None] - m) ** 2 / v - 0.5 * np.log(2 * np.pi * v)).sum(-1)  # (C, E, W)
    return (ll * valid[None]).sum((1, 2)) / max(valid.sum(), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cell")
    ap.add_argument("--gens", type=int, default=40)
    ap.add_argument("--pop", type=int, default=12)
    ap.add_argument("--K", type=int, default=8, help="simulator samples per candidate")
    ap.add_argument("--lam", type=int, default=8, help="window length (control steps)")
    ap.add_argument("--beta", type=float, default=0.002, help="entropy bonus (0: plain DROPO)")
    ap.add_argument("--episodes", type=int, default=None, help="use only the first n episodes (smoke tests)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task, tag = f"{a.task}-v1", f"{a.task}_{a.cell.replace(':', '')}"
    ours = ROOT / "rl_runs" / "ours" / "calib" / f"{tag}.json"
    assert ours.exists(), f"{ours}: run our calibration (calibrate.py) of the cell first (B4 keeps its Z / rho / R)"
    eps = load_full(task, a.cell)[:a.episodes]
    space = bl.xi_space(bl.DYN)
    s0 = (np.log(0.25) - np.log(SIG_MIN)) / (np.log(SIG_MAX) - np.log(SIG_MIN))
    x0 = np.concatenate([bl.to_unit(space, dr.NOMINAL), np.full(6, s0)])
    es = bl.CMAES(x0, 0.2, a.pop, a.seed)
    z = np.random.default_rng([a.seed, 2]).standard_normal((a.K // 2, 6))
    z = np.concatenate([z, -z])  # antithetic pairs, fixed for the run
    hist, t0 = [], time.time()
    for g in range(a.gens):
        X = es.ask()
        L = loglik(task, eps, X, len(z), a.lam, seed=a.seed, z=z)
        H = np.log(unpack(X)[1]).sum(1)
        es.tell(X, -(L + a.beta * H))
        mu, sig = unpack(es.best[1])
        cur = bl.from_unit(space, mu)
        hist.append(dict(gen=g, best=-es.best[0], median_L=float(np.median(L)), cma_sigma=float(es.sigma),
                         mu={k: float(v) for k, v in cur.items()}, sigma_unit=sig.tolist()))
        log(f"gen {g}: best L+bH {-es.best[0]:.3f}, median L {np.median(L):.3f}, best  "
            + " ".join(f"{k}={float(cur[k]):.3g}(s{s:.2f})" for k, s in zip(space, sig)))
    mu, sig = unpack(es.best[1])
    samp = np.clip(mu + sig * np.random.default_rng(a.seed).standard_normal((20000, 6)), 0, 1)
    dyn = bl.marginal_spec(space, bl.from_unit(space, samp))
    c = json.load(open(ours))
    spec = {**dr.spec_from_dict(c["spec"]), **dyn}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(task=task, cell=a.cell, spec=dr.spec_to_dict(spec),
                   diag=dict(method="B4 E-DROPO (T only; Z / rho / R from our calibration)", source=str(ours),
                             mu={k: float(v) for k, v in bl.from_unit(space, mu).items()},
                             sigma_unit=dict(zip(space, map(float, sig))), beta=a.beta, K=a.K, lam=a.lam,
                             episodes=len(eps), history=hist, minutes=(time.time() - t0) / 60)),
              open(OUT / f"{tag}.json", "w"), indent=1)
    log("wrote", OUT / f"{tag}.json")


if __name__ == "__main__":
    main()
