"""Collect human-like demos (human_oracle.py) on GPU PhysX, in ManiSkill trajectory format.

Usage: collect_human.py <Task>-v1 --episodes 1000 [--num-envs 256] [--seed 0] [--out demos_human]
                        [--p-mistake 0.1] [--success-only]
Writes <out>/<Task>Daily-v1/trajectory.state.pd_ee_delta_pose.{h5,json}: actions, privileged state obs ("state"
obs mode), env_states for re-rendering in any appearance variant (A / G / G+), success flags; its json entry carries
the oracle metadata (speed, mistake, retries, per-subtask segments). Failures are kept unless --success-only, in which
case collection runs until --episodes successful ones.
Episodes end at their first success or at human_oracle.MAX_STEPS.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import mani_skill.envs  # noqa: E402,F401
import daily_envs  # noqa: E402
import human_oracle as ho  # noqa: E402

CONTROL_MODE = "pd_ee_delta_pose"


def _to_np(x):
    if isinstance(x, dict):
        return {k: _to_np(v) for k, v in x.items()}
    return x.cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def _stack(seq, i, n):
    """List over time of nested dicts of (num_envs, ...) arrays -> nested dict of env i's (n, ...) arrays."""
    if isinstance(seq[0], dict):
        return {k: _stack([d[k] for d in seq], i, n) for k in seq[0]}
    return np.stack([x[i] for x in seq[:n]])


def _write(group, data):
    for k, v in data.items():
        if isinstance(v, dict):
            _write(group.create_group(k), v)
        else:
            group.create_dataset(k, data=v, compression="gzip", compression_opts=4)


def make_env(task, num_envs):
    return gym.make(daily_envs.daily_id(task), num_envs=num_envs, obs_mode="state", control_mode=CONTROL_MODE,
                    sim_backend="gpu", max_episode_steps=ho.MAX_STEPS[task]).unwrapped


def run_batch(env, task, seeds):
    n, L = len(seeds), ho.MAX_STEPS[task]
    obs, _ = env.reset(seed=seeds)
    oracles = [ho.HumanOracle(env, task, i, np.random.default_rng([seeds[i], 7])) for i in range(n)]
    obs_l, state_l, act_l, succ_l = [_to_np(obs)], [_to_np(env.get_state_dict())], [], []
    first = np.full(n, -1)
    for t in range(L):
        snap = ho.Snapshot(env, ho.OBJECTS[task])
        P, Q, G = zip(*(o.act(snap, t) for o in oracles))
        action = ho.track(env, P, Q, G)
        obs, _, _, _, info = env.step(action)
        succ = _to_np(info["success"]).astype(bool)
        obs_l.append(_to_np(obs))
        state_l.append(_to_np(env.get_state_dict()))
        act_l.append(_to_np(action))
        succ_l.append(succ)
        first[(first < 0) & succ] = t
        if (first >= 0).all():
            break
    episodes = []
    for i in range(n):
        T = first[i] + 1 if first[i] >= 0 else len(act_l)
        success = np.array([s[i] for s in succ_l[:T]])
        episodes.append(dict(
            seed=int(seeds[i]), success=bool(first[i] >= 0), meta=oracles[i].metadata(),
            data=dict(actions=np.stack([a[i] for a in act_l[:T]]).astype(np.float32),
                      obs=np.stack([o[i] for o in obs_l[:T + 1]]).astype(np.float32),
                      env_states=_stack(state_l, i, T + 1),
                      success=success, terminated=success.copy(),
                      truncated=np.r_[np.zeros(T - 1, bool), first[i] < 0])))
    return episodes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "demos_human"))
    ap.add_argument("--p-mistake", type=float, default=ho.P_MISTAKE)
    ap.add_argument("--success-only", action="store_true")
    a = ap.parse_args()
    ho.P_MISTAKE = a.p_mistake
    env_id = daily_envs.daily_id(a.task)
    out = Path(a.out) / env_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"trajectory.state.{CONTROL_MODE}"
    env = make_env(a.task, a.num_envs)
    meta = dict(env_info=dict(env_id=env_id, max_episode_steps=ho.MAX_STEPS[a.task],
                              env_kwargs=dict(obs_mode="state", control_mode=CONTROL_MODE, sim_backend="gpu",
                                              robot_uids="panda_wristcam")),
                oracle=dict(seg_dt=ho.SEG_DT, p_mistake=ho.P_MISTAKE, max_retries=ho.MAX_RETRIES,
                            success_only=a.success_only),
                episodes=[])
    t0, k, tried = time.time(), 0, 0
    with h5py.File(f"{path}.h5", "w") as f:
        while k < a.episodes:
            seeds = list(range(a.seed * 10 ** 6 + tried, a.seed * 10 ** 6 + tried + a.num_envs))
            tried += a.num_envs
            for ep in run_batch(env, a.task, seeds):
                if k >= a.episodes:
                    break
                if a.success_only and not ep["success"]:
                    continue
                _write(f.create_group(f"traj_{k}"), ep["data"])
                meta["episodes"].append(dict(
                    episode_id=k, episode_seed=ep["seed"], control_mode=CONTROL_MODE,
                    elapsed_steps=len(ep["data"]["actions"]), reset_kwargs=dict(seed=ep["seed"], options={}),
                    success=ep["success"], human=ep["meta"]))
                k += 1
            print(f"{env_id}: {k}/{a.episodes} episodes kept of {tried} run, {time.time() - t0:.0f}s", flush=True)
    json.dump(meta, open(f"{path}.json", "w"), indent=1, default=lambda o: o.item())  # numpy scalars
    print(path)


if __name__ == "__main__":
    main()
