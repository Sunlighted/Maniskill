"""Task-guided simulation calibration of our method: from the few real rollouts of the behavior policy beta
(collect_real.py) to the training distribution p(xi) over dr.py's parameters. The method is not told which gap the
cell has: every component is estimated from the same data.

  rho_0  likelihood of the perceived initial object positions under the nominal spawn distribution with offsets scaled
         by s (Gaussian KDE of nominal resets, bandwidth = perception noise); training distribution covers it and the
         nominal spawns: uniform over [min(1, q05), max(1, 1.1 q95)] of the posterior (scaled spawn boxes are nested)
  replay the real commanded actions are replayed in sim from the perceived initial state (PARTICLES perception-noise
         draws) by multiple shooting: every SHOOT steps the robot is reset to the real (qpos, qvel) and the TCP error
         at the end of each window is scored (no drift accumulation); objects are never reset, their final pose is
         compared with the perceived one. Posterior over a candidate grid = bootstrap (Dirichlet weights over the
         episode x particle samples, BOOT draws) frequency of being the best candidate, plus PRIOR_MIX uniform mass:
         a parameter the data does not inform stays broad
  T_c    (delay, gain) grid, score = window TCP error
  T_p    priority w_j = E_{(s,a) ~ d^beta}[ L_V(s') * W1(T_xi(s,a), T_{xi +- Delta_j e_j}(s,a)) ]: beta's states in sim,
         finite perturbations of one chunk (deterministic sim: W1 = distance of the normalized next states),
         L_V = |grad V| of a privileged value function of beta fitted on its Monte-Carlo returns. Parameters with
         w_j >= PRIORITY_FRAC * max w get a replay posterior (TCP trajectory + final object pose), the others keep
         the broad prior (left to domain randomization)
  R      tolerance k: success labels vs the perceived final poses, P(success | k) = Phi(margin(k) / sigma)
  check  beta re-run closed-loop in sim (perceived initial states, its noisy perception) under the MAP parameters:
         agreement of its sim success with the real labels (paper criterion: > 80%), vs the nominal sim

Usage: calibrate.py <Task> <cell>   (needs rl_runs/ours/real/<Task>_<cell>.pkl)
Output: rl_runs/ours/calib/<Task>_<cell>.json: spec (dr.spec_to_dict) + diagnostics
Ablations (write to --out-dir, e.g. rl_runs/ours/calib_noprio): --no-priority (every T_p parameter gets a replay
posterior), --no-ident (no identifiability test: the bootstrap posterior is always used); with --redo-tp they reuse
rho / T_c / R of the main calibration (rl_runs/ours/calib) and redo only T_p and the beta check.
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import dr  # noqa: E402
import human_oracle as ho  # noqa: E402
from collect_real import PERC_BIAS, PERC_NOISE  # noqa: E402
from fp.critic import GAMMA, ValueModel  # noqa: E402
from fp.data import Normalizer  # noqa: E402

OUT = ROOT / "rl_runs" / "ours" / "calib"
SFT = {"PickCube-v1": "PickCube_bc_d50_h0_s0", "StackCube-v1": "StackCube_bc_d200_h0_s0",
       "PullCubeTool-v1": "PullCubeTool_bc_d50_h0_s0"}
PARTICLES = 2
SHOOT = 8
BOOT, PRIOR_MIX = 500, 0.1
PRIORITY_FRAC = 0.5
TP_PARAMS = ("friction", "mass", "restitution", "finger")
SIGMA_OBJ = float(np.hypot(PERC_BIAS, PERC_NOISE) * np.sqrt(2))  # final pose error floor (two noisy estimates)
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def _post(logl):
    p = np.exp(logl - logl.max())
    return p / p.sum()


# ---------------------------------------------------------------------------------------------------------------------
def boot_posterior(D, rng=None):
    """D (C, S): score of every candidate on every sample (lower is better) -> posterior over the candidates."""
    rng = rng or np.random.default_rng(0)
    C, S = D.shape
    w = rng.dirichlet(np.ones(S), size=BOOT)  # (B, S)
    best = (w @ D.T).argmin(1)
    p = np.bincount(best, minlength=C) / BOOT
    return (1 - PRIOR_MIX) * p + PRIOR_MIX / C


IDENT_PERM, IDENT_ALPHA = 200, 0.05


def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def identifiable(D, rng=None):
    """Permutation test of a replay score matrix D (C, S): is the effect of the candidate parameter on the replay
    larger than the replay noise (contact chaos, perception noise of the initial poses)? Shuffling the candidates
    independently within every sample keeps each sample's noise and offset and destroys any trend in xi; the real
    bootstrap posterior must be more concentrated (lower entropy) than the shuffled ones (p < IDENT_ALPHA). The
    bootstrap alone only covers the episode sampling, so a flat noisy D gives a confident but arbitrary posterior.
    Returns (identifiable, p-value)."""
    rng = rng or np.random.default_rng(1)
    h = _entropy(boot_posterior(D))
    hn = np.array([_entropy(boot_posterior(rng.permuted(D, axis=0))) for _ in range(IDENT_PERM)])
    p = float((1 + (hn <= h).sum()) / (1 + IDENT_PERM))
    return p < IDENT_ALPHA, p


def _init_from(eps, ei, pi, objects, rng):
    N = len(ei)
    init = dict(qpos=np.stack([eps[e]["qpos"][0] for e in ei]), objects={}, goal=None)
    for n in objects:
        pose = np.stack([eps[e]["obj_start"][n] for e in ei]).copy()
        pose[:, :3] += np.where(pi[:, None] > 0, rng.normal(0, PERC_BIAS, (N, 3)) * [1, 1, 0.5], 0)
        init["objects"][n] = pose
    if eps[0]["goal"] is not None:
        init["goal"] = np.stack([eps[e]["goal"] for e in ei])
    return init


def replay(task, eps, cands, particles=PARTICLES, seed=0, shoot=SHOOT):
    """Replay every real episode under every candidate xi (list of {name: value}); C x E x P envs; multiple shooting
    for the robot (module doc). Returns tcp_mse (C, E, P) [m^2, window ends], obj_err (C, E, P) [m, final pose,
    clipped at 5 cm], success (C, E, P)."""
    C, E, P = len(cands), len(eps), particles
    N = C * E * P
    ci, ei, pi = np.unravel_index(np.arange(N), (C, E, P))
    keys = sorted({k for c in cands for k in c})
    spec = {k: np.array([cands[c].get(k, dr.NOMINAL[k]) for c in ci], dtype=np.float64) for k in keys}
    env = dr.make_dr_env(task, N, spec, seed=seed, obs_mode="state", calibrate_rho=False)
    u = env.unwrapped
    objects = ho.OBJECTS[task]
    env.reset(seed=list(range(N)), options=dict(dr_init=_init_from(eps, ei, pi, objects, np.random.default_rng([seed, 5]))))
    hook = u.dr_control
    hook.reset(env, None)
    T = np.array([eps[e]["T"] for e in ei])
    Tmax = int(T.max())
    pad = lambda x, L: np.concatenate([x, np.repeat(x[-1:], L - len(x), 0)]) if len(x) < L else x[:L]
    acts = np.stack([pad(eps[e]["actions"], Tmax) for e in ei]).astype(np.float32)
    for n in range(N):  # after the episode's end: hold (no arm motion, last gripper command)
        acts[n, T[n]:, :-1] = 0
    dev = u.device
    tcp = torch.as_tensor(np.stack([pad(eps[e]["tcp_pose"][:, :3], Tmax + 1) for e in ei]), device=dev)
    qpos = torch.as_tensor(np.stack([pad(eps[e]["qpos"], Tmax + 1) for e in ei]), device=dev, dtype=torch.float32)
    qvel = torch.as_tensor(np.stack([pad(eps[e]["qvel"], Tmax + 1) for e in ei]), device=dev, dtype=torch.float32)
    acts_t, Tt = torch.as_tensor(acts, device=dev), torch.as_tensor(T, device=dev)
    se, cnt = torch.zeros(N, device=dev), torch.zeros(N, device=dev)
    succ = torch.zeros(N, dtype=torch.bool, device=dev)
    end = {n: torch.zeros(N, 3, device=dev) for n in objects}
    for t in range(Tmax):
        if shoot and t % shoot == 0 and t > 0:
            u.set_robot_state(qpos[:, t], qvel[:, t])
        _, _, _, _, info = env.step(hook(t, acts_t[:, t])[0])
        live = t < Tt
        w_end = live & ((Tt == t + 1) | bool(shoot and (t + 1) % shoot == 0))
        se += torch.where(w_end, ((u.agent.tcp.pose.p - tcp[:, t + 1]) ** 2).sum(1), 0)
        cnt += w_end.float()
        succ |= info["success"].bool() & live
        last = Tt == t + 1
        for n in objects:
            end[n][last] = getattr(u, n).pose.p[last]
    obj_err = torch.zeros(N, device=dev)
    for n in objects:
        real_end = torch.as_tensor(np.stack([eps[e]["obj_end"][n][:3] for e in ei]), device=dev, dtype=torch.float32)
        obj_err += (end[n] - real_end).norm(dim=1).clamp(max=0.05) / len(objects)
    env.close()
    shape = (C, E, P)
    return dict(tcp_mse=(se / cnt.clamp(min=1)).cpu().numpy().reshape(shape),
                obj_err=obj_err.cpu().numpy().reshape(shape), success=succ.cpu().numpy().reshape(shape))


def beta_check(task, eps, xi, particles=4, seed=0):
    """beta closed-loop in sim under xi from the perceived initial states: sim success (E, P)."""
    from collect_real import NoisySnapshot, Perception

    E, P = len(eps), particles
    N = E * P
    ei, pi = np.unravel_index(np.arange(N), (E, P))
    env = dr.make_dr_env(task, N, {k: float(v) for k, v in xi.items()}, seed=seed, obs_mode="state",
                         calibrate_rho=False)
    u = env.unwrapped
    objects = ho.OBJECTS[task]
    rng = np.random.default_rng([seed, 9])
    env.reset(seed=list(range(N)), options=dict(dr_init=_init_from(eps, ei, pi, objects, rng)))
    hook = u.dr_control
    hook.reset(env, None)
    perc = Perception(objects, N, rng)
    oracles = [ho.HumanOracle(u, task, i, np.random.default_rng([eps[ei[i]]["seed"], 7, int(pi[i])]))
               for i in range(N)]
    first = np.full(N, -1)
    for t in range(ho.MAX_STEPS[task]):
        snap = NoisySnapshot(u, objects, perc)
        Pp, Q, G = zip(*(o.act(snap, t) for o in oracles))
        _, _, _, _, info = env.step(hook(t, ho.track(u, Pp, Q, G))[0])
        s = info["success"].cpu().numpy().astype(bool)
        first[(first < 0) & s] = t
        if (first >= 0).all():
            break
    env.close()
    return (first >= 0).reshape(E, P)


# ---------------------------------------------------------------------------------------------------------------------
def calib_rho(task, eps, n_nominal=2000):
    """Posterior over the spawn scale s and the covering training range."""
    objects = ho.OBJECTS[task]
    env = dr.make_dr_env(task, 500, {}, obs_mode="state", calibrate_rho=False)
    u = env.unwrapped
    offs = []
    for b in range(n_nominal // 500):
        env.reset(seed=list(range(9 * 10 ** 7 + b * 500, 9 * 10 ** 7 + (b + 1) * 500)))
        offs.append(np.concatenate([getattr(u, n).pose.p[:, :2].cpu().numpy() for n in objects], 1))
    env.close()
    nom = np.concatenate(offs)
    c = nom.mean(0)
    nom = nom - c
    real = np.stack([np.concatenate([e["obj_start"][n][:2] for n in objects]) for e in eps]) - c
    h2 = PERC_BIAS ** 2 + PERC_NOISE ** 2 + 0.002 ** 2  # perception noise + KDE smoothing
    grid = dr.PRIOR["rho"].points
    logl = np.zeros(len(grid))
    for k, s in enumerate(grid):
        d2 = ((real[:, None] - s * nom[None]) ** 2).sum(-1)  # (E, M)
        lk = -d2 / (2 * h2)
        logl[k] = (np.log(np.exp(lk - lk.max(1, keepdims=True)).mean(1)) + lk.max(1)).sum()
    post = _post(logl)
    d = dr.Dist(grid, post)
    lo, hi = min(1.0, d.quantile(0.05)), max(1.0, 1.1 * d.quantile(0.95))
    train = dr.Dist(grid, ((grid >= lo - 1e-9) & (grid <= hi + 1e-9)).astype(float))
    return train, dict(posterior=post.tolist(), grid=grid.tolist(), map=float(grid[post.argmax()]), train=[lo, hi])


def calib_tc(task, eps):
    delays = np.arange(0, 6)
    gains = np.geomspace(0.5, 2.0, 13)
    cands = [dict(delay=float(k), gain=float(g)) for k in delays for g in gains]
    r = replay(task, eps, cands)
    D = r["tcp_mse"].reshape(len(cands), -1)
    post = boot_posterior(D).reshape(len(delays), len(gains))
    i, j = np.unravel_index(post.argmax(), post.shape)
    rmse = np.sqrt(D.mean(1)) * 1000
    return (dr.Dist(delays, post.sum(1), integer=True), dr.Dist(gains, post.sum(0), log=True),
            dict(map=dict(delay=int(delays[i]), gain=float(gains[j])), rmse_mm=rmse.round(2).tolist(),
                 delay_marginal=post.sum(1).round(4).tolist(), gain_marginal=post.sum(0).round(4).tolist()))


def beta_states(task, xi, num_envs=64, seed=7 * 10 ** 7):
    """beta (human oracle, true poses) in sim under xi: privileged obs per step, env states and actions."""
    env = dr.make_dr_env(task, num_envs, dict(xi), obs_mode="state", calibrate_rho=False)
    u = env.unwrapped
    seeds = list(range(seed, seed + num_envs))
    obs, _ = env.reset(seed=seeds)
    hook = u.dr_control
    hook.reset(env, seeds)
    oracles = [ho.HumanOracle(u, task, i, np.random.default_rng([seeds[i], 7])) for i in range(num_envs)]
    pri, states, acts, first = [obs.cpu()], [], [], np.full(num_envs, -1)
    for t in range(ho.MAX_STEPS[task]):
        if t % 8 == 0:
            states.append({k: ({kk: vv.clone() for kk, vv in v.items()} if isinstance(v, dict) else v.clone())
                           for k, v in u.get_state_dict().items()})
        snap = ho.Snapshot(u, ho.OBJECTS[task])
        P, Q, G = zip(*(o.act(snap, t) for o in oracles))
        a = ho.track(u, P, Q, G)
        acts.append(a.clone())
        obs, _, _, _, info = env.step(hook(t, a)[0])
        pri.append(obs.cpu())
        s = info["success"].cpu().numpy().astype(bool)
        first[(first < 0) & s] = t
        if (first >= 0).all():
            break
    env.close()
    return torch.stack(pri, 1), states, torch.stack(acts, 1), first


def priorities(task, xi_tc, priv_norm, n_samples=128):
    """w_j of the T_p parameters (and the value function used for L_V)."""
    pri, states, acts, first = beta_states(task, xi_tc)
    E, L = pri.shape[:2]
    # V of beta: MC returns gamma^(steps to success), 0 for failures; data up to each episode's success
    X, Y = [], []
    for i in range(E):
        T = first[i] + 1 if first[i] >= 0 else L - 1
        ret = GAMMA ** np.arange(T, -1, -1) if first[i] >= 0 else np.zeros(T + 1)
        X.append(pri[i, :T + 1])
        Y.append(torch.as_tensor(ret, dtype=torch.float32))
    X, Y = priv_norm(torch.cat(X).cuda()), torch.cat(Y).cuda()
    V = ValueModel(X.shape[1]).cuda().fit(X, Y, steps=6000)
    # (s, a-chunk) samples on beta's occupancy: chunk boundaries before each episode's success
    rng = np.random.default_rng(0)
    pool = [(k, i) for k in range(len(states)) for i in range(E)
            if (first[i] < 0 or 8 * k + 8 <= first[i]) and 8 * k + 8 <= acts.shape[1]]
    pick = [pool[j] for j in rng.choice(len(pool), size=min(n_samples, len(pool)), replace=False)]
    K = len(pick)
    # Delta_j: about one prior standard deviation (log-uniform priors: std of the log ~ 0.75 / 0.8 / 0.4)
    deltas = dict(friction=2.0, mass=2.2, finger=1.5, restitution=0.15)
    variants = [dict()]
    for j in TP_PARAMS:
        if j == "restitution":
            variants.append({j: deltas[j]})
        else:
            variants += [{j: dr.NOMINAL[j] * deltas[j]}, {j: dr.NOMINAL[j] / deltas[j]}]
    Vn = len(variants)
    N = K * Vn
    vi, ki = np.unravel_index(np.arange(N), (Vn, K))
    spec = {j: np.array([variants[v].get(j, dr.NOMINAL[j]) for v in vi]) for j in TP_PARAMS}
    spec["gain"] = float(xi_tc.get("gain", 1.0))
    env = dr.make_dr_env(task, N, spec, obs_mode="state", calibrate_rho=False)
    u = env.unwrapped
    env.reset(seed=list(range(N)))
    st = {}
    for name, grp in states[0].items():
        st[name] = {}
        for kk in grp:
            st[name][kk] = torch.stack([states[pick[k][0]][name][kk][pick[k][1]] for k in ki]).to(u.device)
    u.set_state_dict(st)
    hook = u.dr_control
    hook.reset(env, None)
    a_seq = torch.stack([acts[pick[k][1], 8 * pick[k][0]:8 * pick[k][0] + 8] for k in ki]).to(u.device)
    for t in range(8):
        obs, _, _, _, _ = env.step(hook(t, a_seq[:, t])[0])
    env.close()
    s1 = priv_norm(obs.float()).view(Vn, K, -1)
    x = s1[0].clone().requires_grad_(True)
    g = torch.autograd.grad(V(x).sum(), x)[0]
    LV = g.norm(dim=1)  # (K,)
    w, v = {}, 1
    for j in TP_PARAMS:
        nv = 1 if j == "restitution" else 2
        W1 = torch.stack([(s1[v + q] - s1[0]).norm(dim=1) for q in range(nv)]).mean(0)
        w[j] = float((LV * W1).mean())
        v += nv
    return w, dict(LV_mean=float(LV.mean()), samples=K)


def calib_tp(task, eps, params, xi_fixed, points=11, ident_test=True):
    """Replay posterior of each selected T_p parameter (one at a time, the others at their current estimate).
    ident_test=False (ablation): the posterior is used whether or not the parameter is identifiable."""
    out, cur = {}, dict(xi_fixed)
    for j in params:
        grid = dr.PRIOR[j].points
        grid = grid[np.linspace(0, len(grid) - 1, points).round().astype(int)]
        cands = [{**cur, j: float(v)} for v in grid]
        r = replay(task, eps, cands)
        m, o = r["tcp_mse"].reshape(len(cands), -1), r["obj_err"].reshape(len(cands), -1) ** 2
        D = m / max(m.mean(), 1e-10) + o / max(o.mean(), SIGMA_OBJ ** 2)  # both terms on the same scale
        post = boot_posterior(D)
        ident, pval = identifiable(D)
        ident = ident or not ident_test
        mse, oe = m.mean(1), np.sqrt(o.mean(1))
        info = dict(grid=grid.round(4).tolist(), posterior=post.round(4).tolist(), identifiable=ident, p_value=pval,
                    tcp_rmse_mm=(np.sqrt(mse) * 1000).round(2).tolist(), obj_err_mm=(oe * 1000).round(1).tolist(),
                    D=D.round(4).tolist())
        # not identifiable from the 10 episodes: keep the broad prior (and the nominal value for the next parameter)
        out[j] = (dr.Dist(grid, post, log=dr.PRIOR[j].log) if ident else dr.PRIOR[j], info)
        cur[j] = float(grid[post.argmax()]) if ident else dr.NOMINAL[j]
        log(f"  {j}: identifiable {ident} (p {pval:.3f}), MAP {grid[post.argmax()]:.3g}")
    return out, cur


def calib_tol(task, eps):
    """Posterior over the tolerance factor k from the success labels and the perceived final poses."""
    grid = dr.PRIOR["tol"].points
    sig = SIGMA_OBJ
    logl = np.zeros(len(grid))
    for e in eps:
        if task == "PickCube-v1":  # success needs |obj - goal| < 0.025 / k
            d = np.linalg.norm(e["obj_end"]["cube"][:3] - e["goal"])
            margin = 0.025 / grid - d
        elif task == "StackCube-v1":  # |xy(A) - xy(B)| <= min half size(B) / k
            from daily import half_extents, TASKS
            hb = half_extents(*TASKS["StackCube-v1"]["objects"]["cubeB"])
            d = np.linalg.norm(e["obj_end"]["cubeA"][:2] - e["obj_end"]["cubeB"][:2])
            margin = min(hb[0], hb[1]) / grid - d
        elif task == "PullCubeTool-v1":  # d < d0 - k (d0 - 0.6), d = cube-to-robot-base distance
            base = e["base"]
            d0 = np.linalg.norm(e["obj_start"]["cube"][:2] - base)
            d = np.linalg.norm(e["obj_end"]["cube"][:2] - base)
            margin = d0 - grid * (d0 - 0.6) - d
        else:
            raise NotImplementedError(task)
        p = norm.cdf(margin / sig)
        logl += np.log(np.clip(p if e["success"] else 1 - p, 1e-6, 1))
    post = _post(logl)
    return dr.Dist(grid, post), dict(grid=grid.round(3).tolist(), posterior=post.round(4).tolist(),
                                     map=float(grid[post.argmax()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cell")
    ap.add_argument("--redo-tp", action="store_true",
                    help="keep rho / T_c / priorities / R of the existing calibration, re-run T_p and the beta check")
    ap.add_argument("--out-dir", default=str(OUT), help="output directory (ablations: another one)")
    ap.add_argument("--no-priority", action="store_true", help="ablation: calibrate every T_p parameter")
    ap.add_argument("--no-ident", action="store_true", help="ablation: no identifiability test")
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    task, tag = f"{a.task}-v1", f"{a.task}_{a.cell.replace(':', '')}"
    data = pickle.load(open(ROOT / "rl_runs" / "ours" / "real" / f"{tag}.pkl", "rb"))
    eps = data["episodes"]
    ck = torch.load(ROOT / "rl_runs" / "fp" / SFT[task] / "ckpt_50000.pt", map_location="cuda", weights_only=False)
    priv_norm = Normalizer.from_state_dict(ck["norms"]["priv"])
    diag, spec = dict(cell=a.cell, real_success=float(np.mean([e["success"] for e in eps])), episodes=len(eps)), {}
    t0 = time.time()
    if a.redo_tp:
        old = json.load(open(OUT / f"{tag}.json"))
        old_spec, old_diag = dr.spec_from_dict(old["spec"]), old["diag"]
        for k in ("rho", "delay", "gain", "tol"):
            spec[k] = old_spec[k]
        for k in ("rho", "T_c", "priority_info", "priority", "calibrated_Tp", "R"):
            diag[k] = old_diag[k]
        xi_tc, sel = diag["T_c"]["map"], (list(TP_PARAMS) if a.no_priority else diag["calibrated_Tp"])
        diag["calibrated_Tp"] = sel
        log("redo T_p with", sel, "T_c", xi_tc)
    else:
        spec["rho"], diag["rho"] = calib_rho(task, eps)
        log("rho", diag["rho"]["map"], diag["rho"]["train"])
        spec["delay"], spec["gain"], diag["T_c"] = calib_tc(task, eps)
        log("T_c", diag["T_c"]["map"])
        xi_tc = diag["T_c"]["map"]
        w, diag["priority_info"] = priorities(task, dict(gain=xi_tc["gain"]), priv_norm)
        diag["priority"] = w
        sel = [j for j in TP_PARAMS if w[j] >= PRIORITY_FRAC * max(w.values()) or a.no_priority]
        diag["calibrated_Tp"] = sel
        log("priority", {k: round(v, 5) for k, v in w.items()}, "->", sel)
    tp, cur = calib_tp(task, eps, sel, dict(delay=xi_tc["delay"], gain=xi_tc["gain"]), ident_test=not a.no_ident)
    diag["ablation"] = dict(no_priority=a.no_priority, no_ident=a.no_ident)
    for j in TP_PARAMS:
        spec[j] = tp[j][0] if j in tp else dr.PRIOR[j]
    diag["T_p"] = {j: tp[j][1] for j in tp}
    diag["identified_Tp"] = [j for j in tp if tp[j][1]["identifiable"]]
    log("T_p MAP", {j: cur[j] for j in sel}, "identified", diag["identified_Tp"])
    if not a.redo_tp:
        spec["tol"], diag["R"] = calib_tol(task, eps)
    log("tol", diag["R"]["map"])
    # check: beta closed-loop in the calibrated (MAP) vs the nominal sim
    xi_map = {**cur, "tol": diag["R"]["map"], "rho": 1.0}
    real = np.array([e["success"] for e in eps])
    for name, xi in (("calibrated", xi_map), ("nominal", {})):
        s = beta_check(task, eps, xi)
        diag[f"beta_agreement_{name}"] = float((s == real[:, None]).mean())
        diag[f"beta_sim_success_{name}"] = float(s.mean())
    diag["map"] = {k: (float(v) if not isinstance(v, (list, dict)) else v) for k, v in {
        **xi_map, "rho": diag["rho"]["map"]}.items()}
    diag["minutes"] = (time.time() - t0) / 60
    log("beta agreement calibrated / nominal", diag["beta_agreement_calibrated"], diag["beta_agreement_nominal"],
        "beta sim success", diag["beta_sim_success_calibrated"], diag["beta_sim_success_nominal"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json.dump(dict(task=task, cell=a.cell, spec=dr.spec_to_dict(spec), diag=diag), open(out_dir / f"{tag}.json", "w"),
              indent=1)
    log("wrote", out_dir / f"{tag}.json")


if __name__ == "__main__":
    main()
