"""Render variant A (sim) and G (fake real) for one ManiSkill task. Usage: render_tasks.py <env_id> <A|G> <out.npz> [--seed N]"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import mani_skill.envs  # noqa: F401,E402
from realism import make_env  # noqa: E402

VISER_ROOT = "/home/Chenyang/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation"

ap = argparse.ArgumentParser()
ap.add_argument("env_id")
ap.add_argument("variant", choices=["A", "G"])
ap.add_argument("out")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--daily", action="store_true", help="everyday objects instead of re-skinned primitives")
a = ap.parse_args()

if a.variant == "G":
    sys.path.insert(0, VISER_ROOT)
    import types

    _pkg = types.ModuleType("VISER_env")
    _pkg.__path__ = [VISER_ROOT + "/VISER_env"]
    sys.modules["VISER_env"] = _pkg
    from VISER_env.rt_shader_pack import RT_SOFT_AO_SHADER_CONFIG, apply_rt_soft_ao_runtime

    apply_rt_soft_ao_runtime()
    cfg = dict(shader_config=RT_SOFT_AO_SHADER_CONFIG)
else:
    cfg = dict(shader_pack="minimal")
cfg.update(width=256, height=256)

env = make_env(a.env_id, a.variant, daily=a.daily, obs_mode="rgb+segmentation", num_envs=1, sim_backend="cpu",
               robot_uids="panda_wristcam", control_mode="pd_ee_delta_pose", sensor_configs=cfg)
obs, _ = env.reset(seed=a.seed)
data = {}
for k, v in obs["sensor_data"].items():
    data[k] = v["rgb"][0].cpu().numpy()
    data[k + "__seg"] = v["segmentation"][0, ..., 0].cpu().numpy()
data["seg_names"] = np.array([f"{int(i)}:{o.name}" for i, o in env.segmentation_id_map.items()])
np.savez(a.out, **data)
print(a.out, {k: v.shape for k, v in data.items() if "seg" not in k})
env.close()
