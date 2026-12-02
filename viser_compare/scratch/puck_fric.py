import sys, gymnasium as gym, numpy as np, torch, mani_skill.envs
backend, f = sys.argv[1], float(sys.argv[2])
n = 1 if backend == "physx_cpu" else 8
env = gym.make("SlidePuck-v1", num_envs=n, obs_mode="state", sim_backend=backend, board_friction=f)
env.reset(seed=0); u = env.unwrapped
for v0 in [0.2, 0.3, 0.4]:
    env.reset(seed=0)
    p0 = u.puck.pose.p.clone()
    u.puck.set_linear_velocity(torch.tensor([[v0, 0, 0]] * n, device=u.device, dtype=torch.float32))
    if u.gpu_sim_enabled: u.scene._gpu_apply_all()
    for t in range(150):
        env.step(None)
        if torch.linalg.norm(u.puck.linear_velocity, dim=1).max() < 1e-3: break
    d = (u.puck.pose.p - p0)[:, 0].cpu().numpy()
    print(backend, "f", f, "v0", v0, "slide", d.round(3)[:3], "-> mu_eff", (v0 ** 2 / (2 * 9.81 * d.mean())).round(4))
