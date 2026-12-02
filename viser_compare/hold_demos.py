"""Re-record converted demos under the current success criterion, appending idle steps after the last action.

The quasi-static LiftUpright success needs the object released and still for HOLD_STEPS steps, but motion-planning
demos stop the moment the gripper opens, so their per-step success labels (sparse rewards for RLPD/RFCL) are all 0.
Each demo is replayed from its initial env state, followed by EXTRA zero-motion steps that keep the last gripper
command, and re-recorded with state observations; only episodes that end in success are kept.

Usage: hold_demos.py <Task>Daily-v1 [extra_steps]
Reads  demos_daily/<env>/train/trajectory.state.pd_ee_delta_pose.{h5,json}
Writes demos_daily/<env>/train_hold/trajectory.state.pd_ee_delta_pose.{h5,json}
"""
import json
import sys
from pathlib import Path

import gymnasium as gym
import h5py
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import mani_skill.envs  # noqa: E402,F401
import daily_envs  # noqa: E402,F401
from mani_skill.trajectory import utils as tu  # noqa: E402
from mani_skill.utils import common  # noqa: E402
from mani_skill.utils.wrappers import RecordEpisode  # noqa: E402



def _overwrite_last(x, y):
    if isinstance(x, np.ndarray):
        x[-1] = y
    else:
        for k in x:
            _overwrite_last(x[k], y[k])


env_id = sys.argv[1]
extra = int(sys.argv[2]) if len(sys.argv) > 2 else 25
src = ROOT / f"demos_daily/{env_id}/train/trajectory.state.pd_ee_delta_pose"
out = ROOT / f"demos_daily/{env_id}/train_hold"
meta = json.load(open(f"{src}.json"))
limit = gym.spec(env_id).max_episode_steps
env = gym.make(env_id, obs_mode="state", control_mode="pd_ee_delta_pose", sim_backend="cpu",
               reward_mode="normalized_dense", max_episode_steps=limit + extra)
env = RecordEpisode(env, str(out), trajectory_name="trajectory.state.pd_ee_delta_pose", save_video=False,
                    save_on_reset=False, record_reward=True, source_type="motionplanning",
                    source_desc="motion-planning demo + idle hold")
u = env.unwrapped
kept, lengths = 0, []
with h5py.File(f"{src}.h5") as h5:
    for ep in meta["episodes"]:
        tr = h5[f"traj_{ep['episode_id']}"]
        acts = tr["actions"][:]
        env.reset(**ep["reset_kwargs"])
        u.set_state_dict(common.batch(tu.dict_to_list_of_dicts(tr["env_states"])[0]))
        # RecordEpisode stored the first frame before set_state_dict; overwrite it with the demo's initial state
        buf = env._trajectory_buffer
        _overwrite_last(buf.observation, common.batch(common.to_numpy(u.get_obs())))
        _overwrite_last(buf.state, common.batch(common.to_numpy(u.get_state_dict())))
        idle = np.zeros_like(acts[0])
        idle[-1] = acts[-1, -1]
        for a in list(acts) + [idle] * extra:
            _, _, _, _, info = env.step(a)
        ok = bool(info["success"])
        env.flush_trajectory(save=ok)
        kept += ok
        lengths.append(len(acts) + extra)
env.close()
print(f"{env_id}: kept {kept}/{len(meta['episodes'])} (each +{extra} idle steps, median length {int(np.median(lengths))}) -> {out}")
