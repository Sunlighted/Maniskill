"""Peak glass-coaster contact force vs downward impact speed (glass released 1 mm above the coaster)."""
import sys, gymnasium as gym, numpy as np, torch, mani_skill.envs
backend = sys.argv[1]; vs = [0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.45]
n = len(vs) if backend != "physx_cpu" else 1
env = gym.make("PlaceFragile-v1", num_envs=n, obs_mode="state", sim_backend=backend); u = env.unwrapped
def run(idx_v):
    env.reset(seed=0)
    top = u.coaster_top.clone(); p = top.clone(); p[:, 2] += u.GLASS_HALF_H + 0.001
    u.glass.set_pose(Pose.create_from_pq(p))
    v = torch.zeros((n, 3), device=u.device); v[:, 2] = -torch.tensor(idx_v, device=u.device)
    u.glass.set_linear_velocity(v)
    if u.gpu_sim_enabled: u.scene._gpu_apply_all()
    u.peak_force[:] = 0
    for _ in range(10): env.step(None)
    return u.peak_force.cpu().numpy()
from mani_skill.utils.structs import Pose
if n == 1:
    out = [run([v])[0] for v in vs]
else:
    out = run(vs)
for v, f in zip(vs, out): print(f"{backend} impact {v:.2f} m/s (free-fall from {v**2/19.62*1000:.1f} mm): peak {f:7.1f} N")
