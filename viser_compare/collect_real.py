"""The "real-world" data of our method: a few rollouts of the human-like scripted behavior policy beta (human_oracle,
our stand-in for code-as-policy) in one benchmark cell M_real^{k, delta}, logging only what a real robot would log.

beta perceives the objects through a noisy pose estimator (per-episode bias PERC_BIAS + per-read noise PERC_NOISE; yaw
error PERC_YAW) and plans / retries from those estimates; it sees the real success signal, so an episode ends at the
first real success (or the time limit), like the demos.

Logged per episode (no xi, no mid-episode object state):
  qpos / qvel / tcp_pose (T+1, ...)   robot proprioception
  actions (T, 7)                      commanded actions (before the real env's latency / gain)
  obj_start / obj_end {name: (7,)}    noisy perceived object poses at the first and last step
  goal (3,) or None, base (2,)        the task's goal position (task specification), the robot base position
  success (bool)                      the real success label
The real env is built exactly like diag/unified_eval.py builds the cell (50 envs, gaps.build / attach / step hook),
and the first --episodes envs (seeds REAL_SEED ...) are kept. Z cells (Z1 ... G) only change rendering, so their data is
collected in the nominal physics without images (our method does not use the images).
Usage: collect_real.py <Task> <cell> [--episodes 10]   cell: A | Z1 | ... | G | rho:2 | mass:5 | delay:4 | tol:2.5 ...
Output: rl_runs/ours/real/<Task>_<cell>.pkl

--images (the baselines that put real images into the policy or match them, C1 / C2 / B1 / B2): the same episodes
(seeds, beta, perception) with camera observations, rendered in the cell's variant (Z cells: Z1 / ... / G; the others:
A), written in the demo format of fp.data (DemoDataset root demos_real/<Task>_<cell>, split train): obs_A.h5 (both
cameras, proprio) + trajectory h5 (actions = commanded, obs = privileged state: stored for the dataset format only,
no baseline reads it from real data) + json (episode seeds, success). Also rl_runs/ours/real/<Task>_<cell>.images.pkl
(frame-0 images of every episode, for the image statistics of B1 / B2).
--full-state (baseline B4, E-DROPO: DROPO assumes the full real state): the same episodes with the complete simulator
state (env.get_state_dict(): every actor's pose / velocity, the robot's root pose / qpos / qvel) at every step, in
rl_runs/ours/real/<Task>_<cell>.full.pkl. Privileged: no other method reads it, and no deployed policy sees it.
--eval [--oracle] (references D1 / D3): beta (or, --oracle, the privileged oracle: true poses, no perception noise) on
the 50 evaluation seeds (EVAL_SEED ...) of the cell; appends to rl_runs/ours/ref.csv.
"""
import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import gaps  # noqa: E402
import human_oracle as ho  # noqa: E402
from collect_human import CONTROL_MODE  # noqa: E402
from realism import make_env  # noqa: E402

REAL_SEED = 5 * 10 ** 7  # never used by demos (< 2e6), eval (1e7 ...), training collection (3e7 ...)
PERC_BIAS, PERC_NOISE, PERC_YAW = 0.004, 0.001, np.deg2rad(3)  # m, m, rad (std)
OUT = ROOT / "rl_runs" / "ours" / "real"


def cell_gap(cell):
    """cell name -> gaps.py spec (None for the nominal / visual cells)."""
    return None if cell in ("A", "Z1", "Z2", "Z3", "G", "G+") else cell


def _yaw_quat(yaw):
    return np.stack([np.cos(yaw / 2), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw / 2)], -1)


def _qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


class Perception:
    """Noisy object pose estimates: a per-episode bias per object plus white noise per read."""

    def __init__(self, objects, n, rng):
        self.rng = rng
        self.bias = {o: rng.normal(0, PERC_BIAS, (n, 3)) * [1, 1, 0.5] for o in objects}
        self.yaw = {o: rng.normal(0, PERC_YAW, n) for o in objects}

    def __call__(self, name, p, q):
        p = p + self.bias[name] + self.rng.normal(0, PERC_NOISE, p.shape) * [1, 1, 0.5]
        return p, _qmul(_yaw_quat(self.yaw[name]), q)


class NoisySnapshot(ho.Snapshot):
    def __init__(self, u, objects, perc):
        super().__init__(u, objects)
        self.pose = {n: perc(n, *pq) for n, pq in self.pose.items()}


class NoPerception:
    """The privileged oracle (D3): true poses."""

    def __call__(self, name, p, q):
        return p, q


def collect(task, cell, episodes, num_envs=50, images=False, seed0=REAL_SEED, noise=True, full=False):
    """images: also record both cameras / proprio / privileged state per step (first `episodes` envs) in the cell's
    variant. seed0: first episode seed. noise: beta's perception noise (False: the privileged oracle). full: also the
    complete simulator state per step (first `episodes` envs; B4 only)."""
    gap = cell_gap(cell)
    variant = cell if images and cell in ("Z1", "Z2", "Z3", "G", "G+") else "A"
    if images:
        from fp.rollout import privileged, proprio
        from realism import shader_config

        if variant in ("G", "G+"):
            import gpu_rt

            gpu_rt.enable()
            num_envs = min(num_envs, max(16, episodes))
        kw = dict(obs_mode="rgb", sensor_configs=shader_config(variant))
    else:
        kw = dict(obs_mode="state")
    with gaps.build(task, gap):
        env = make_env(task, variant, daily=True, num_envs=num_envs, sim_backend="gpu", control_mode=CONTROL_MODE, **kw)
    gaps.attach(env, task, gap)
    hook = gaps.step_hook(gap)
    u, objects = env.unwrapped, ho.OBJECTS[task]
    seeds = list(range(seed0, seed0 + num_envs))
    obs, info = env.reset(seed=seeds)
    if hasattr(hook, "reset"):
        hook.reset(env, seeds)
    rng = np.random.default_rng([seed0, 3])
    perc = Perception(objects, num_envs, rng) if noise else NoPerception()
    cams = ("base_camera", "hand_camera")
    frames = {k: [] for k in cams + ("proprio", "priv")}

    def record(obs, info):
        for c in cams:
            frames[c].append(obs["sensor_data"][c]["rgb"][:episodes].cpu().numpy())
        frames["proprio"].append(proprio(obs)[:episodes].cpu().numpy())
        frames["priv"].append(privileged(env, info)[:episodes].cpu().numpy())

    states = []

    def record_state():
        states.append({f"{g}/{k}": v[:episodes].cpu().numpy() for g, grp in u.get_state_dict().items()
                       for k, v in grp.items()})

    if images:
        record(obs, info)
    if full:
        record_state()
    oracles = [ho.HumanOracle(u, task, i, np.random.default_rng([seeds[i], 7])) for i in range(num_envs)]

    def robot():
        return (u.agent.robot.get_qpos().cpu().numpy(), u.agent.robot.get_qvel().cpu().numpy(),
                u.agent.tcp.pose.raw_pose.cpu().numpy())

    def perceived():
        return {n: np.concatenate(perc(n, getattr(u, n).pose.p.cpu().numpy(), getattr(u, n).pose.q.cpu().numpy()), -1)
                for n in objects}

    goal = u.goal_site.pose.p.cpu().numpy() if hasattr(u, "goal_site") else None
    base = u.agent.robot.get_links()[0].pose.p[:, :2].cpu().numpy()  # robot base (known)
    rec, acts, start = [robot()], [], perceived()
    end = {n: np.zeros((num_envs, 7)) for n in objects}
    first = np.full(num_envs, -1)
    for t in range(ho.MAX_STEPS[task]):
        snap = NoisySnapshot(u, objects, perc)
        P, Q, G = zip(*(o.act(snap, t) for o in oracles))
        a = ho.track(u, P, Q, G)
        acts.append(a.cpu().numpy())
        if hook is not None:
            a = hook(t, a)[0]
        obs, _, _, _, info = env.step(a)
        rec.append(robot())
        if images:
            record(obs, info)
        if full:
            record_state()
        s = info["success"].cpu().numpy().astype(bool)
        new = (first < 0) & s
        first[new] = t
        if new.any():
            pe = perceived()
            for n in objects:
                end[n][new] = pe[n][new]
        if (first[:episodes] >= 0).all():
            break
    pe = perceived()
    for n in objects:
        end[n][first < 0] = pe[n][first < 0]
    out = []
    for i in range(episodes):
        T = first[i] + 1 if first[i] >= 0 else len(acts)
        out.append(dict(seed=seeds[i], success=bool(first[i] >= 0), T=int(T),
                        qpos=np.stack([r[0][i] for r in rec[:T + 1]]), qvel=np.stack([r[1][i] for r in rec[:T + 1]]),
                        tcp_pose=np.stack([r[2][i] for r in rec[:T + 1]]),
                        actions=np.stack([x[i] for x in acts[:T]]).astype(np.float32),
                        obj_start={n: start[n][i] for n in objects}, obj_end={n: end[n][i] for n in objects},
                        goal=None if goal is None else goal[i], base=base[i], retries=oracles[i].retries))
        if images:
            out[-1]["frames"] = {k: np.stack([f[i] for f in frames[k][:T + 1]]) for k in frames}
        if full:
            out[-1]["state"] = {k: np.stack([s[k][i] for s in states[:T + 1]]) for k in states[0]}
    env.close()
    return out


def write_demo_format(task, cell, eps):
    """Real episodes with images -> demos_real/<Task>_<cell>/train/<Task>Daily-v1 (fp.data.demo_paths layout)."""
    import json

    import h5py

    import daily_envs

    d = ROOT / "demos_real" / f"{task.replace('-v1', '')}_{cell.replace(':', '')}" / "train" / daily_envs.daily_id(task)
    d.mkdir(parents=True, exist_ok=True)
    meta = dict(env_info=dict(env_id=daily_envs.daily_id(task)), cell=cell, source="collect_real.py --images",
                episodes=[])
    with h5py.File(d / "trajectory.state.pd_ee_delta_pose.h5", "w") as ft, h5py.File(d / "obs_A.h5", "w") as fo:
        for k, e in enumerate(eps):
            T, fr = e["T"], e["frames"]
            succ = np.zeros(T, bool)
            succ[-1] = e["success"]
            g = ft.create_group(f"traj_{k}")
            g.create_dataset("actions", data=e["actions"])
            g.create_dataset("obs", data=fr["priv"].astype(np.float32))
            g.create_dataset("success", data=succ)
            g = fo.create_group(f"traj_{k}")
            for c in ("base_camera", "hand_camera"):
                g.create_dataset(c, data=fr[c], compression="gzip", compression_opts=4)
            g.create_dataset("proprio", data=fr["proprio"].astype(np.float32))
            meta["episodes"].append(dict(episode_id=k, episode_seed=int(e["seed"]), elapsed_steps=int(T),
                                         success=bool(e["success"]), human=dict(retries=int(e["retries"]))))
    json.dump(meta, open(d / "trajectory.state.pd_ee_delta_pose.json", "w"), indent=1)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cell")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--images", action="store_true", help="camera observations too (demos_real/, module doc)")
    ap.add_argument("--full-state", action="store_true", help="the complete sim state per step too (B4 only)")
    ap.add_argument("--eval", action="store_true", help="reference: beta on the 50 evaluation seeds (D1)")
    ap.add_argument("--oracle", action="store_true", help="with --eval: the privileged oracle, no perception (D3)")
    a = ap.parse_args()
    task = f"{a.task}-v1"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.eval:
        from fp.rollout import EVAL_SEED

        n = 50
        eps = collect(task, a.cell, n, num_envs=n, seed0=EVAL_SEED, noise=not a.oracle)
        s = np.array([e["success"] for e in eps], float)
        name = "oracle" if a.oracle else "beta"
        with open(ROOT / "rl_runs" / "ours" / "ref.csv", "a") as f:
            f.write(f"{a.task},{name},{a.cell},{n},{s.mean():.4f},{s.std() / np.sqrt(n):.4f}\n")
        print(f"{a.task} {a.cell} {name}: success {s.mean():.3f} +- {s.std() / np.sqrt(n):.3f}", flush=True)
        return
    if a.images:
        eps = collect(task, a.cell, a.episodes, images=True)
        d = write_demo_format(task, a.cell, eps)
        first = [dict(seed=e["seed"], success=e["success"], qpos0=e["qpos"][0], obj_start=e["obj_start"],
                      goal=e["goal"], **{c: e["frames"][c][0] for c in ("base_camera", "hand_camera")},
                      proprio0=e["frames"]["proprio"][0]) for e in eps]
        path = OUT / f"{a.task}_{a.cell.replace(':', '')}.images.pkl"
        pickle.dump(dict(task=task, cell=a.cell, episodes=first), open(path, "wb"))
        print(f"{d}, {path}: {len(eps)} episodes with images, real success "
              f"{np.mean([e['success'] for e in eps]):.2f}", flush=True)
        return
    if a.full_state:
        eps = collect(task, a.cell, a.episodes, full=True)
        path = OUT / f"{a.task}_{a.cell.replace(':', '')}.full.pkl"
        pickle.dump(dict(task=task, cell=a.cell, episodes=eps, source="collect_real.py --full-state (B4 only)"),
                    open(path, "wb"))
        print(f"{path}: {len(eps)} episodes with full states, real success "
              f"{np.mean([e['success'] for e in eps]):.2f}", flush=True)
        return
    eps = collect(task, a.cell, a.episodes)
    path = OUT / f"{a.task}_{a.cell.replace(':', '')}.pkl"
    pickle.dump(dict(task=task, cell=a.cell, episodes=eps, perception=dict(bias=PERC_BIAS, noise=PERC_NOISE,
                                                                             yaw=PERC_YAW)), open(path, "wb"))
    print(f"{path}: {len(eps)} episodes, real success {np.mean([e['success'] for e in eps]):.2f}, "
          f"mean length {np.mean([e['T'] for e in eps]):.0f}", flush=True)


if __name__ == "__main__":
    main()
