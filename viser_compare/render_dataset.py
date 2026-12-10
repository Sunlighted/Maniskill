"""Render the policy's observations for stored demos (collect_human.py) from their env_states, batched on GPU.

Usage: render_dataset.py <traj.h5> [--episodes 1000] [--variant A] [--num-envs 250]
       render_dataset.py <traj.h5> --start 1000 --clean --episodes 200 --out obs_A_clean_extra.h5
       (--start: skip the first episodes of the pool; --clean: retry-free ones only, fp.data.is_clean)
Writes <traj dir>/obs_<variant>.h5 with, per traj_k: base_camera / hand_camera (T+1, 128, 128, 3) uint8 and proprio
(T+1, D) float32 = ManiSkill's non-privileged rgb-mode state (agent qpos/qvel + extra: TCP pose, goal for PickCube).
The privileged state stays in the trajectory file ("obs", state mode).
"""
import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import mani_skill.envs  # noqa: E402,F401
import daily_envs  # noqa: E402,F401
from mani_skill.utils import common  # noqa: E402
from realism import shader_config  # noqa: E402

CAMS = ["base_camera", "hand_camera"]


def _load_states(g):
    if isinstance(g, h5py.Dataset):
        return g[:]
    return {k: _load_states(v) for k, v in g.items()}


def _index(states, t):
    """Nested dict of per-episode (T_i+1, ...) arrays (one list entry per env) -> batched state at step t
    (episodes that already ended repeat their last state)."""
    if isinstance(states[0], dict):
        return {k: _index([s[k] for s in states], t) for k in states[0]}
    return torch.from_numpy(np.stack([s[min(t, len(s) - 1)] for s in states]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("h5")
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--variant", default="A")
    ap.add_argument("--num-envs", type=int, default=250)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--out", default=None, help="file name in the trajectory's directory (default obs_<variant>.h5)")
    ap.add_argument("--dr-visual", action="store_true",
                    help="dr.py visual domain randomization (written as obs_A.h5), new draw for every chunk of episodes")
    ap.add_argument("--dr-seed", type=int, default=0)
    a = ap.parse_args()
    meta = json.load(open(a.h5.replace(".h5", ".json")))
    out = Path(a.h5).parent / (a.out or f"obs_{a.variant}.h5")
    if a.out and out.exists():
        sys.exit(f"{out} exists")
    episodes = meta["episodes"][a.start:]
    if a.clean:
        from fp.data import is_clean

        episodes = [e for e in episodes if is_clean(e)]
    episodes = episodes[: a.episodes]
    n = min(a.num_envs, len(episodes))
    if a.variant != "A":
        import gpu_rt

        gpu_rt.enable()
    from realism import make_env

    task = meta["env_info"]["env_id"].replace("Daily-v1", "-v1")
    if a.dr_visual:
        import dr

        env = dr.make_dr_env(task, n, {}, seed=a.dr_seed, visual=True, obs_mode="rgb", calibrate_rho=False)
    else:
        env = make_env(task, a.variant, daily=True, num_envs=n, obs_mode="rgb", sim_backend="gpu",
                       control_mode="pd_ee_delta_pose", sensor_configs=shader_config(a.variant))
    env.reset(seed=0)
    fin = h5py.File(a.h5)
    with h5py.File(out, "w") as fout:
        for c0 in range(0, len(episodes), n):
            chunk = episodes[c0:c0 + n]
            if a.dr_visual and c0:
                env.reset(seed=c0, options=dict(reconfigure=True))  # new visual draw
            states = [_load_states(fin[f"traj_{e['episode_id']}"]["env_states"]) for e in chunk]
            lens = [e["elapsed_steps"] + 1 for e in chunk]
            buf = {c: [] for c in CAMS + ["proprio"]}
            for t in range(max(lens)):
                st = _index(states + [states[-1]] * (n - len(chunk)), t)
                env.set_state_dict(common.to_tensor(st, device=env.device))
                obs = env.get_obs()
                for c in CAMS:
                    buf[c].append(obs["sensor_data"][c]["rgb"].cpu().numpy())
                buf["proprio"].append(torch.cat([common.flatten_state_dict(obs["agent"], use_torch=True),
                                                 common.flatten_state_dict(obs["extra"], use_torch=True)], 1)
                                      .cpu().numpy())
            for j, e in enumerate(chunk):
                g = fout.create_group(f"traj_{e['episode_id']}")
                for c in CAMS:
                    img = np.stack([b[j] for b in buf[c][:lens[j]]])
                    g.create_dataset(c, data=img, chunks=(1, *img.shape[1:]), compression="lzf")
                g.create_dataset("proprio", data=np.stack([b[j] for b in buf["proprio"][:lens[j]]]).astype(np.float32))
            print(f"{out}: {c0 + len(chunk)}/{len(episodes)}", flush=True)


if __name__ == "__main__":
    main()
