"""Calibrate the resting "up" vector (object frame, long axis = x) for each end an object can stand on.

Usage: calibrate_upright.py <object key> [<key> ...]   (prints REST_UP entries for daily.py)
Drops the object onto the table vertically (random yaw / spin about its axis, +-1.5 deg tilt) 32 times per end with
the arm parked, keeps the trials where it stays standing, and averages the world-z direction expressed in the object
frame. An end is kept only if it stands in >= 90% of drops.
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from transforms3d.euler import euler2quat

sys.path.insert(0, str(Path(__file__).parent))
import mani_skill.envs  # noqa: E402,F401
import daily  # noqa: E402
import daily_envs  # noqa: E402,F401
from mani_skill.utils.geometry import rotation_conversions as rc  # noqa: E402
from mani_skill.utils.structs.pose import Pose  # noqa: E402

PARK = torch.tensor([[0, -1.2, 0, -2.8, 0, 1.6, 0.8, 0.04, 0.04]])  # arm folded away from the table center
N = 32

for key in sys.argv[1:]:
    daily.TASKS["LiftPegUpright-v1"]["objects"]["peg"] = (key, 1.0)
    env = gym.make("LiftPegUprightDaily-v1", obs_mode="none", sim_backend="cpu", control_mode="pd_joint_pos").unwrapped
    h = env.peg_half_length
    rng = np.random.default_rng(0)
    vectors = []
    for name, pitch in [("+x up", -np.pi / 2), ("-x up", np.pi / 2)]:
        ups = []
        for k in range(N):
            env.reset(seed=k)
            env.agent.robot.set_qpos(PARK)
            q = euler2quat(rng.uniform(0, 2 * np.pi), pitch + np.radians(rng.uniform(-1.5, 1.5)),
                           rng.uniform(0, 2 * np.pi), "rzyx")
            env.peg.set_pose(Pose.create_from_pq(p=[0.0, 0.0, h + 0.002], q=q))
            for _ in range(80):
                env.step(np.r_[env.agent.robot.get_qpos()[0, :7].numpy(), 1.0])
            R = rc.quaternion_to_matrix(env.peg.pose.q)[0].numpy()
            if R[2, 0] ** 2 > np.cos(np.radians(20)) ** 2:
                ups.append(R.T @ np.array([0, 0, 1.0]))
        rate = len(ups) / N
        if rate < 0.9:
            print(f"# {key} {name}: stands {len(ups)}/{N} -> not a valid resting end")
            continue
        ups = np.array(ups)
        m = ups.mean(0) / np.linalg.norm(ups.mean(0))
        dev = np.degrees(np.arccos(np.clip(ups @ m, -1, 1)))
        print(f"# {key} {name}: stands {len(ups)}/{N}, {np.degrees(np.arccos(abs(m[0]))):.2f} deg off axis, "
              f"spread mean {dev.mean():.2f} max {dev.max():.2f} deg")
        vectors.append(tuple(round(float(v), 4) for v in m))
    print(f'"{key}": {vectors},')
    env.close()
