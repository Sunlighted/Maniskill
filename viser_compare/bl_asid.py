"""Baseline B3: ASID (Memmel, Wagenmaker, Zhu, Yin, Fox & Gupta, ICLR 2024): active exploration for system
identification. Identification is its single mechanism: it estimates the dynamics parameters (T_p and T_c) from its
OWN 10 real episodes, collected by an exploration policy trained in sim to maximize the Fisher information of the
parameters, then trains the task policy in the identified simulator (rho_0, R and Z stay nominal: ASID has no
mechanism for them).

  explore  exploration policy = a parametric push / grasp-lift-shake-drop primitive on the (perceived) object,
           omega = (push angle, push distance, push speed, lift height, shake amplitude); its parameters maximize the
           A-optimal design criterion of ASID, minimize tr(I(theta_0, omega)^-1), with I = sum over initial states of
           J^T Sigma^-1 J, J = forward-difference sensitivities of the logged observations (TCP trajectory, final
           object position) to the unit-cube dynamics parameters at the nominal theta_0, Sigma = measurement noise
           (sigma_tcp, sigma_obj) + the simulator's own trajectory noise from nominal replicates (explore()).
           Optimized by CEM in sim (ASID trains an RL policy on this reward; with a 5-D primitive a sampling-based
           optimizer is the direct equivalent)
  collect  10 episodes of the exploration primitive in the real cell (seeds REAL_SEED ..., beta's perception noise),
           logged like collect_real.py
  sysid    CMA-ES over the dynamics parameters on the replay discrepancy of those episodes (calibrate.replay: TCP
           multiple shooting + final object pose; ASID identifies by black-box optimization of a trajectory
           discrepancy); point estimate
Train: train_ours.py <Task> <cell> --calib-dir rl_runs/ours/calib_asid --prefix asid --base sft --visual none
       --lambda-u 0

Usage: bl_asid.py explore <Task> | collect <Task> <cell> | sysid <Task> <cell>
Output: rl_runs/ours/asid/<Task>_explore.json, rl_runs/ours/asid/real/<Task>_<cell>.pkl,
        rl_runs/ours/calib_asid/<Task>_<cell>.json
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import bl_common as bl  # noqa: E402
import calibrate  # noqa: E402
import dr  # noqa: E402
import human_oracle as ho  # noqa: E402

DIR = ROOT / "rl_runs" / "ours" / "asid"
OUT = ROOT / "rl_runs" / "ours" / "calib_asid"
EXPLORE_OBJ = {"PickCube-v1": "cube", "StackCube-v1": "cubeA", "PullCubeTool-v1": "cube"}
STEPS = 200  # exploration episode length (10 s)
FAST, HALF = 0.012, 0.025  # m per control step for free motion; object half size used to place the pusher
SIGMA_TCP = 0.002
SUB = 4  # TCP observation every SUB steps
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def omega_phys(w):
    w = np.clip(np.asarray(w, dtype=np.float64), 0, 1)
    return dict(angle=2 * np.pi * w[..., 0], dist=0.02 + 0.10 * w[..., 1], speed=0.002 + 0.013 * w[..., 2],
                lift=0.15 * w[..., 3], shake=0.04 * w[..., 4])


class Explorer:
    """Vectorized exploration primitive for N envs (module doc); act(t) -> (P, Q, G) for ho.track.

    Segments: 0 above the pre-push point, 1 down to the object's centre height, 2 push (omega speed / distance),
    3 retreat up; with lift >= 2 cm: 4 above the object's re-perceived pose (open), 5 down, 6 close, 7 lift with
    sideways shaking, 8 open (drop); 9 hold."""

    def __init__(self, u, task, omega, perc):
        self.u, self.obj, self.perc = u, EXPLORE_OBJ[task], perc
        self.N = N = len(omega)
        self.w = w = omega_phys(omega)
        self.dir = np.stack([np.cos(w["angle"]), np.sin(w["angle"]), np.zeros(N)], 1)
        self.perp = np.stack([-self.dir[:, 1], self.dir[:, 0], np.zeros(N)], 1)
        self.lifting = w["lift"] >= 0.02
        self.seg = np.full(N, -1)
        self.t0, self.dur = np.zeros(N), np.ones(N)
        self.start, self.end, self.o = np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 3))
        self.grip = np.full(N, ho.CLOSED)
        self.Q = np.stack([ho._top_down(self.perp[i, :2]) for i in range(N)])

    def _perceive(self):
        a = getattr(self.u, self.obj)
        return self.perc(self.obj, a.pose.p.cpu().numpy(), a.pose.q.cpu().numpy())

    def _enter(self, idx, seg, t, tcp, p, q):
        """Start segment `seg` in envs idx (p, q: perceived object poses of all envs, for segments 0 and 4)."""
        self.seg[idx], self.t0[idx] = seg, t
        start = tcp[idx].copy() if seg == 0 else self.end[idx].copy()
        e, g, speed, fixed = start.copy(), self.grip[idx].copy(), np.full(len(idx), FAST), None
        lift = self.lifting[idx]
        if seg == 0:
            self.o[idx] = p[idx]
            e = p[idx] - self.dir[idx] * (HALF + 0.03)
            e[:, 2] = np.maximum(p[idx, 2] + 0.08, 0.10)
            g[:] = ho.CLOSED
        elif seg == 1:
            e[:, 2] = np.maximum(self.o[idx, 2], 0.015)
        elif seg == 2:
            e = start + self.dir[idx] * (0.03 + self.w["dist"][idx, None])
            speed = self.w["speed"][idx]
        elif seg == 3:
            e[:, 2] += 0.08
        elif seg == 4:
            self.o[idx] = np.where(lift[:, None], p[idx], self.o[idx])
            e = np.where(lift[:, None], p[idx] + [0, 0, 0.08], start)
            g = np.where(lift, ho.OPEN, g)
            for i in idx[lift]:
                yaw = 2 * np.arctan2(q[i, 3], q[i, 0])
                self.Q[i] = ho._top_down([np.cos(yaw), np.sin(yaw)])
        elif seg == 5:
            low = self.o[idx].copy()
            low[:, 2] = np.maximum(low[:, 2], 0.015)
            e = np.where(lift[:, None], low, start)
        elif seg == 6:
            g = np.where(lift, ho.CLOSED, g)
            fixed = 10
        elif seg == 7:
            e[:, 2] += np.where(lift, self.w["lift"][idx], 0.0)
            speed = np.full(len(idx), 0.006)
        elif seg == 8:
            g = np.where(lift, ho.OPEN, g)
            fixed = 10
        self.start[idx], self.end[idx], self.grip[idx] = start, e, g
        dist = np.linalg.norm(e - start, axis=1)
        self.dur[idx] = fixed if fixed is not None else np.maximum(np.ceil(dist / speed), 1)

    def act(self, t):
        tcp = self.u.agent.tcp.pose.p.cpu().numpy()
        if t == 0:
            p, q = self._perceive()
            self._enter(np.arange(self.N), 0, t, tcp, p, q)
        else:
            u = (t - self.t0) / self.dur
            reached = np.linalg.norm(tcp - self.end, axis=1) < 0.01
            fixed = np.isin(self.seg, (6, 8))
            nxt = (u >= 1) & (reached | fixed | (t - self.t0 > self.dur + 20)) & (self.seg < 9)
            if nxt.any():
                p, q = self._perceive() if (self.seg[nxt] == 3).any() else (None, None)
                for s in np.unique(self.seg[nxt]):
                    self._enter(np.where(nxt & (self.seg == s))[0], s + 1, t, tcp, p, q)
        u = np.clip((t - self.t0) / self.dur, 0, 1)
        P = self.start + u[:, None] * (self.end - self.start)
        amp = np.where(self.seg == 7, self.w["shake"] * np.sin(2 * np.pi * (t - self.t0) / 12), 0.0)
        return P + amp[:, None] * self.perp, self.Q.copy(), self.grip.copy()


def run_explorer(env, u, task, omega, seeds, perc, hook=None, record=False, init=None):
    """One exploration episode per env; returns logs (record) or observation vectors y (N, k) for the FIM.
    init: explicit initial states (dr.py dr_init) instead of the seeds' (repeated seeds do not repeat a state: the
    tasks draw their initial poses per env from one generator)."""
    seeds = [int(s) for s in seeds]
    env.reset(seed=seeds, options=dict(dr_init=init) if init is not None else None)
    if hook is not None and hasattr(hook, "reset"):
        hook.reset(env, seeds)
    objects = ho.OBJECTS[task]
    ex = Explorer(u, task, omega, perc)
    perceived = lambda: {n: np.concatenate(perc(n, getattr(u, n).pose.p.cpu().numpy(),
                                                getattr(u, n).pose.q.cpu().numpy()), -1) for n in objects}
    robot = lambda: (u.agent.robot.get_qpos().cpu().numpy(), u.agent.robot.get_qvel().cpu().numpy(),
                     u.agent.tcp.pose.raw_pose.cpu().numpy())
    rec, acts, start = [robot()], [], perceived()
    for t in range(STEPS):
        P, Q, G = ex.act(t)
        a = ho.track(u, P, Q, G)
        acts.append(a.cpu().numpy())
        env.step(a if hook is None else hook(t, a)[0])
        rec.append(robot())
    end = perceived()
    tcp = np.stack([r[2][:, :3] for r in rec], 1)  # (N, T+1, 3)
    if not record:
        obj = getattr(u, EXPLORE_OBJ[task]).pose.p.cpu().numpy()
        return np.concatenate([tcp[:, ::SUB].reshape(len(tcp), -1) / SIGMA_TCP, obj / calibrate.SIGMA_OBJ], 1)
    goal = u.goal_site.pose.p.cpu().numpy() if hasattr(u, "goal_site") else None
    base = u.agent.robot.get_links()[0].pose.p[:, :2].cpu().numpy()
    return [dict(seed=int(seeds[i]), success=False, T=STEPS, qpos=np.stack([r[0][i] for r in rec]),
                 qvel=np.stack([r[1][i] for r in rec]), tcp_pose=np.stack([r[2][i] for r in rec]),
                 actions=np.stack([x[i] for x in acts]).astype(np.float32),
                 obj_start={n: start[n][i] for n in objects}, obj_end={n: end[n][i] for n in objects},
                 goal=None if goal is None else goal[i], base=base[i], retries=0) for i in range(len(seeds))]


# ---------------------------------------------------------------------------------------------------------------------
def explore(task, pop=16, states=4, iters=8, elite=4, seed=0, reps=3, step=0.2):
    """CEM over omega for the A-optimal criterion. Every (omega, initial state) runs `reps` nominal replicates and one
    forward perturbation (`step` of the unit cube) per parameter, from one shared initial state. The replicates
    measure the simulator's own trajectory noise (identical states diverge through contact chaos: about 1 cm after a
    push, more after a drop), which enters the observation noise: I = sum_s J_s^T diag(1 / (1 + s_k^2)) J_s, y in
    units of the measurement noise (sigma_tcp, sigma_obj), s_k^2 the replicate variance."""
    from collect_real import NoPerception  # exact poses in sim: every copy of a state plans the same path

    space = bl.xi_space(bl.DYN)
    P_ = len(space)
    x0 = bl.to_unit(space, dr.NOMINAL)
    V = reps + P_  # replicates of the nominal, then one perturbation per parameter
    variants = np.repeat(x0[None], V, 0)
    for j in range(P_):
        variants[reps + j, j] = min(1.0, x0[j] + step)
    dth = np.array([variants[reps + j, j] - x0[j] for j in range(P_)])
    N = pop * states * V
    vi = np.arange(N) % V
    xi = bl.from_unit(space, variants[vi])
    env = dr.make_dr_env(task, N, {k: np.asarray(v, dtype=np.float64) for k, v in xi.items()}, seed=seed,
                         obs_mode="state", calibrate_rho=False)
    u = env.unwrapped
    # `states` distinct initial states (resets), copied into every env of the same state index
    mi = (np.arange(N) // V) % states
    seeds = [int(s) for s in 4 * 10 ** 7 + np.arange(N)]
    env.reset(seed=seeds)
    src0 = np.array([np.where(mi == m)[0][0] for m in range(states)])[mi]
    init = dict(qpos=u.agent.robot.get_qpos().cpu().numpy()[src0],
                objects={n: getattr(u, n).pose.raw_pose.cpu().numpy()[src0] for n in ho.OBJECTS[task]},
                goal=u.goal_site.pose.p.cpu().numpy()[src0] if hasattr(u, "goal_site") else None)
    rng = np.random.default_rng([seed, 31])
    mean, sd = np.full(5, 0.5), np.full(5, 0.3)
    best, hist = (np.inf, None), []
    for it in range(iters):
        W = np.clip(mean + sd * rng.standard_normal((pop, 5)), 0, 1)
        omega = np.repeat(W, states * V, 0)
        y = run_explorer(env, u, task, omega, seeds, NoPerception(), u.dr_control, init=init)
        y = y.reshape(pop, states, V, -1)
        nom = y[:, :, :reps]
        noise = 1.0 + nom.var(2, ddof=1).mean(1)  # (pop, k): measurement + simulator noise
        J = (y[:, :, reps:] - nom.mean(2, keepdims=True)) / dth[None, None, :, None]  # (pop, states, params, k)
        fim = np.einsum("psjk,pk,pslk->pjl", J, 1 / noise, J)
        crit = np.array([np.trace(np.linalg.inv(f + 1e-3 * np.eye(P_))) for f in fim])
        order = np.argsort(crit)
        if crit[order[0]] < best[0]:
            best = (float(crit[order[0]]), W[order[0]].copy())
        el = W[order[:elite]]
        mean, sd = el.mean(0), np.maximum(el.std(0), 0.03)
        hist.append(dict(iter=it, best=float(crit[order[0]]), median=float(np.median(crit)),
                         fim_diag=np.diag(fim[order[0]]).round(3).tolist(),
                         noise_median=float(np.median(noise[order[0]]))))
        log(f"explore iter {it}: tr(I^-1) best {crit[order[0]]:.4g} median {np.median(crit):.4g}  FIM diag "
            + " ".join(f"{k}={v:.3g}" for k, v in zip(space, np.diag(fim[order[0]])))
            + "  omega " + " ".join(f"{k}={float(v):.3g}" for k, v in omega_phys(W[order[0]]).items()))
    env.close()
    return dict(omega=best[1].tolist(), omega_phys={k: float(v) for k, v in omega_phys(best[1]).items()},
                criterion=best[0], params=list(space), history=hist)


def collect(task, cell, episodes=10, num_envs=50):
    """The exploration primitive in the real cell (as collect_real.collect builds it)."""
    import gaps
    from collect_human import CONTROL_MODE
    from collect_real import REAL_SEED, Perception, cell_gap
    from realism import make_env

    ex = json.load(open(DIR / f"{task.replace('-v1', '')}_explore.json"))
    gap = cell_gap(cell)
    with gaps.build(task, gap):
        env = make_env(task, "A", daily=True, num_envs=num_envs, obs_mode="state", sim_backend="gpu",
                       control_mode=CONTROL_MODE)
    gaps.attach(env, task, gap)
    hook = gaps.step_hook(gap)
    u = env.unwrapped
    seeds = list(range(REAL_SEED, REAL_SEED + num_envs))
    perc = Perception(ho.OBJECTS[task], num_envs, np.random.default_rng([REAL_SEED, 3]))
    eps = run_explorer(env, u, task, np.repeat(np.asarray(ex["omega"])[None], num_envs, 0), seeds, perc, hook,
                       record=True)[:episodes]
    env.close()
    return eps


def sysid(task, eps, gens=20, pop=12, seed=0):
    space = bl.xi_space(bl.DYN)
    es = bl.CMAES(bl.to_unit(space, dr.NOMINAL), 0.25, pop, seed)
    scale, hist = None, []
    for g in range(gens):
        X = es.ask()
        xi = bl.from_unit(space, X)
        r = calibrate.replay(task, eps, [{k: float(xi[k][c]) for k in space} for c in range(len(X))], seed=seed)
        T = np.stack([r["tcp_mse"].mean((1, 2)), (r["obj_err"] ** 2).mean((1, 2))], 1)
        if scale is None:
            scale = np.median(T, 0) + 1e-12
        f = (T / scale).sum(1)
        es.tell(X, f)
        b = bl.from_unit(space, es.best[1])
        hist.append(dict(gen=g, best=es.best[0], median=float(np.median(f))))
        log(f"sysid gen {g}: best {es.best[0]:.3f}  " + " ".join(f"{k}={float(v):.3g}" for k, v in b.items()))
    return {k: float(v) for k, v in bl.from_unit(space, es.best[1]).items()}, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["explore", "collect", "sysid"])
    ap.add_argument("task")
    ap.add_argument("cell", nargs="?")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task = f"{a.task}-v1"
    (DIR / "real").mkdir(parents=True, exist_ok=True)
    if a.step == "explore":
        r = explore(task, pop=a.pop, iters=a.iters, seed=a.seed)
        json.dump(r, open(DIR / f"{a.task}_explore.json", "w"), indent=1)
        log("wrote", DIR / f"{a.task}_explore.json", r["omega_phys"])
        return
    tag = f"{a.task}_{a.cell.replace(':', '')}"
    if a.step == "collect":
        eps = collect(task, a.cell, a.episodes)
        pickle.dump(dict(task=task, cell=a.cell, episodes=eps, policy="ASID exploration"),
                    open(DIR / "real" / f"{tag}.pkl", "wb"))
        log("wrote", DIR / "real" / f"{tag}.pkl")
        return
    eps = pickle.load(open(DIR / "real" / f"{tag}.pkl", "rb"))["episodes"]
    xi, hist = sysid(task, eps, gens=a.gens, seed=a.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(task=task, cell=a.cell, spec=dr.spec_to_dict(bl.point_spec(xi)),
                   diag=dict(method="B3 ASID (Fisher-information exploration + SysID of T_p, T_c)", map=xi,
                             history=hist)), open(OUT / f"{tag}.json", "w"), indent=1)
    log("wrote", OUT / f"{tag}.json", xi)


if __name__ == "__main__":
    main()
