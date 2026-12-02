"""Render InsertKey-v1 / AssembleNut-v1 in one appearance variant at three moments of a scripted episode.

One ray-traced variant per process (shader_config sets SAPIEN's global options). Writes <out>/<task>_<variant>.npz
with, per moment (start / grasped / inserting), the policy cameras (base_camera, hand_camera) and a 512 px view.

Usage: render_precision.py <task> <A|G|G+> <out_dir> [--seed 0]
"""
import argparse
from pathlib import Path

import numpy as np
import sapien
import torch

import mani_skill.envs  # noqa: F401
import precision_expert as pe
from mani_skill.utils import sapien_utils
from realism import make_env, shader_config

VIEWS = {  # render camera (eye, target) per task
    "InsertKey-v1": ([0.22, -0.30, 0.22], [-0.08, -0.10, 0.07]),
    "AssembleNut-v1": ([0.40, -0.18, 0.40], [0.05, 0.12, 0.10]),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("variant")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sc = shader_config(a.variant)
    eye, tgt = VIEWS[a.task]
    env = make_env(a.task, a.variant, num_envs=1, obs_mode="rgb", sim_backend="physx_cpu", control_mode="pd_ee_pose",
                   render_mode="rgb_array", sensor_configs=dict(sc),
                   human_render_camera_configs=dict(pose=sapien_utils.look_at(eye, tgt), width=512, height=512,
                                                    fov=0.75, **sc))
    from gymnasium.wrappers import TimeLimit
    env = TimeLimit(env, 10000)
    env.reset(seed=a.seed)
    shots = {}

    def snap(tag):
        obs = env.unwrapped.get_obs()
        shots[tag] = dict(base=obs["sensor_data"]["base_camera"]["rgb"][0].cpu().numpy(),
                          hand=obs["sensor_data"]["hand_camera"]["rgb"][0].cpu().numpy(),
                          view=env.render()[0].cpu().numpy())

    snap("start")
    ex = pe.Expert(env)
    # run the scripted expert, snapshotting once the object is lifted and once it is half way in
    orig = ex.goto
    calls = {"n": 0}

    def goto(target, **kw):
        orig(target, **kw)
        calls["n"] += 1
        if calls["n"] == 3:
            snap("grasped")
        if calls["n"] == (11 if a.task == "InsertKey-v1" else 6):
            snap("inserting")
    ex.goto = goto
    pe.SOLVERS[a.task](ex)
    snap("done")
    ok = bool(env.unwrapped.evaluate()["success"].item())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f"{a.out}/{a.task}_{a.variant}.npz", success=ok,
                        **{f"{t}_{k}": v for t, d in shots.items() for k, v in d.items()})
    print(a.task, a.variant, "success", ok)


if __name__ == "__main__":
    main()
