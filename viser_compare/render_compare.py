"""Render one task frame under a given shader. Usage: render_compare.py <env_id> <shader> <out.npz> [seed]"""
import sys

sys.path.insert(0, "/home/Chenyang/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation")
import gymnasium as gym
import numpy as np
import mani_skill.envs  # noqa: F401
import types
# Bypass VISER_env/__init__.py (its Bridge envs need a forked ManiSkill); load only Franka submodules.
_pkg = types.ModuleType("VISER_env")
_pkg.__path__ = ["/home/Chenyang/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation/VISER_env"]
sys.modules["VISER_env"] = _pkg

env_id, shader, out = sys.argv[1], sys.argv[2], sys.argv[3]
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0

if "FrankaOpenPI" in env_id:
    import VISER_env.franka_openpi_pick_env  # noqa: F401
    import VISER_env.franka_openpi_extra_envs  # noqa: F401

kw = dict(obs_mode="rgb", render_mode="rgb_array", num_envs=1, sim_backend="cpu")
if shader == "rt_soft_ao":
    from VISER_env.rt_shader_pack import RT_SOFT_AO_SHADER_CONFIG, apply_rt_soft_ao_runtime

    apply_rt_soft_ao_runtime()
    cfg = dict(shader_config=RT_SOFT_AO_SHADER_CONFIG)
else:
    cfg = dict(shader_pack=shader)
kw["sensor_configs"] = cfg
kw["human_render_camera_configs"] = cfg
if "FrankaOpenPI" in env_id:
    kw["control_mode"] = "pd_ee_target_delta_pose"

env = gym.make(env_id, **kw)
obs, _ = env.reset(seed=seed)
imgs = {k: v["rgb"][0].cpu().numpy() for k, v in obs["sensor_data"].items()}
imgs["render_camera"] = env.render()[0].cpu().numpy()
np.savez(out, **imgs)
print(env_id, shader, {k: v.shape for k, v in imgs.items()})
env.close()
