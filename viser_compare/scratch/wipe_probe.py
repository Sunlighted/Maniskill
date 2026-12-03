"""Press force vs commanded depth below contact, holding the sponge (CPU, pd_ee_delta_pose via track)."""
import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import gymnasium as gym, numpy as np, torch, mani_skill.envs, human_oracle as ho
from transforms3d.quaternions import quat2mat
env = gym.make("WipeTable-v1", obs_mode="state", control_mode="pd_ee_delta_pose", sim_backend="physx_cpu")
u = env.unwrapped; env.reset(seed=0)
def go(P, Q, g, n=60, tol=0.002):
    for _ in range(n):
        env.step(ho.track(u, [P], [Q], [g]))
        if np.linalg.norm(u.agent.tcp.pose.p[0].numpy() - P) < tol: break
sp = u.sponge.pose.p[0].numpy(); R = quat2mat(u.sponge.pose.q[0].numpy())
Q = ho._top_down(R[:, 1])
go(sp + [0, 0, 0.08], Q, 1.0); go(sp + [0, 0, 0.003], Q, 1.0, tol=0.003)
for _ in range(10): env.step(ho.track(u, [sp + [0, 0, 0.003]], [Q], [-1.0]))
tcp0 = u.agent.tcp.pose.p[0].numpy().copy()
print("grasped", bool(u.agent.is_grasping(u.sponge).item()), "tcp z", tcp0[2].round(4))
for dz in [0.0, -0.005, -0.01, -0.02, -0.03, -0.05]:
    for _ in range(25): env.step(ho.track(u, [tcp0 + [0.02, 0, dz]], [Q], [-1.0]))
    print(f"cmd dz {dz:+.3f}: force {u.press_force().item():6.2f} N, tcp z {u.agent.tcp.pose.p[0,2].item():.4f}, sponge z {u.sponge.pose.p[0,2].item():.4f}, grasped {bool(u.agent.is_grasping(u.sponge).item())}")
# wipe sideways while pressing
for k in range(30):
    env.step(ho.track(u, [tcp0 + [0.02 + 0.004 * k, 0, -0.02]], [Q], [-1.0]))
print("moving at -0.02: force", u.press_force().item(), "sponge rel", (u.sponge.pose.p[0].numpy() - u.agent.tcp.pose.p[0].numpy()).round(4))
