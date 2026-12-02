"""Filter converted demos into a training set: successful episodes no longer than the task's episode limit.

Usage: prep_demos.py <Task>Daily-v1 [...]
Reads  $DEMO_DIR (default demos_daily)/<env>/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.{h5,json}
Writes demos_daily/<env>/train/trajectory.state.pd_ee_delta_pose.{h5,json}
reset_kwargs["options"] None -> {} (RFCL's loader indexes into it).
"""
import json
import os
import sys
from pathlib import Path

import h5py

ROOT = Path(__file__).parent
DEMOS = ROOT / os.environ.get("DEMO_DIR", "demos_daily")
sys.path.insert(0, str(ROOT))
import gymnasium as gym  # noqa: E402
import mani_skill.envs  # noqa: E402,F401
import daily_envs  # noqa: E402,F401

for env_id in sys.argv[1:]:
    limit = gym.spec(env_id).max_episode_steps
    src = DEMOS / f"{env_id}/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu"
    dst = DEMOS / f"{env_id}/train/trajectory.state.pd_ee_delta_pose"
    dst.parent.mkdir(exist_ok=True)
    meta = json.load(open(f"{src}.json"))
    kept = []
    with h5py.File(f"{src}.h5") as fin, h5py.File(f"{dst}.h5", "w") as fout:
        for ep in meta["episodes"]:
            key = f"traj_{ep['episode_id']}"
            if not ep["success"] or fin[key]["actions"].shape[0] > limit:
                continue
            fin.copy(key, fout)
            ep["reset_kwargs"]["options"] = ep["reset_kwargs"].get("options") or {}
            kept.append(ep)
    meta["episodes"] = kept
    json.dump(meta, open(f"{dst}.json", "w"), indent=2)
    print(f"{env_id}: kept {len(kept)}/{len(json.load(open(f'{src}.json'))['episodes'])} demos (<= {limit} steps) -> {dst}.h5")
