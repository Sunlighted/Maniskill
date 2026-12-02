import sys, gymnasium as gym, numpy as np, torch, mani_skill.envs
from mani_skill.utils.structs import Pose
vs = [0.0, 0.05, 0.1, 0.2, 0.3, 0.45]; hs = [0.0, 0.001, 0.002, 0.004, 0.008, 0.02]
n = len(vs)
env = gym.make("PlaceFragile-v1", num_envs=n, obs_mode="state", sim_backend="gpu"); u = env.unwrapped
for name, dz, vz in [("speed", [0.001] * n, vs), ("drop", hs, [0.0] * n)]:
    env.reset(seed=0)
    p = u.coaster_top.clone(); p[:, 2] += u.GLASS_HALF_H + torch.tensor(dz, device=u.device)
    u.glass.set_pose(Pose.create_from_pq(p))
    v = torch.zeros((n, 3), device=u.device); v[:, 2] = -torch.tensor(vz, device=u.device)
    u.glass.set_linear_velocity(v)
    if u.gpu_sim_enabled: u.scene._gpu_apply_all()
    u._in_contact[:] = False; u._prev_vel[:] = v
    for _ in range(15): env.step(None)
    ev = u.evaluate()
    for k in range(n):
        print(f"{name}: {'v0 %.2f' % vz[k] if name == 'speed' else 'h %.0f mm' % (dz[k]*1000)} -> impact {ev['impact_speed'][k].item():.3f} m/s, peak {ev['peak_force'][k].item():.1f} N, broken {bool(ev['broken'][k])}, placed {bool(ev['placed'][k])}")
