"""Strike the puck straight along +x with a constant delta-pose command; puck travel vs command fraction."""
import gymnasium as gym, numpy as np, torch, mani_skill.envs, sys
from transforms3d.quaternions import mat2quat
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__)))); import human_oracle as ho
env = gym.make("SlidePuck-v1", obs_mode="state", control_mode="pd_ee_delta_pose", sim_backend="physx_cpu")
u = env.unwrapped
def go(P, Q, g=-1.0, n=40, tol=0.002):
    for _ in range(n):
        a = ho.track(u, [P], [Q], [g]); env.step(a)
        if np.linalg.norm(u.agent.tcp.pose.p[0].numpy() - P) < tol: break
for frac in [0.3, 0.45, 0.6, 0.75, 0.9]:
    env.reset(seed=1); puck0 = u.puck.pose.p[0].numpy().copy()
    z = puck0[2]
    Q = ho._top_down(np.array([0, 1.0, 0]))  # fingers close along y: flat front across the strike
    start = puck0 + [-0.03 - 0.06, 0, 0]
    go(start + [0, 0, 0.06], Q); go(start, Q, tol=0.0015)
    for _ in range(10): env.step(ho.track(u, [start], [Q], [-1.0]))
    vmax = 0; t = 0
    while u.agent.tcp.pose.p[0, 0].item() < puck0[0] + 0.02 and t < 40:
        a = ho.track(u, [u.agent.tcp.pose.p[0].numpy() + [0.1 * frac, 0, 0]], [Q], [-1.0])
        a[:, 2] = (start[2] - u.agent.tcp.pose.p[0, 2]) / 0.1
        env.step(a); t += 1
    hand_v = u.agent.tcp.linear_velocity[0, 0].item()
    stop = u.agent.tcp.pose.p[0].numpy().copy()
    for _ in range(25): env.step(ho.track(u, [stop], [Q], [-1.0]))
    pv = u.puck.linear_velocity[0, 0].item()
    for _ in range(120):
        env.step(ho.track(u, [stop + [-0.05, 0, 0.05]], [Q], [-1.0]))
        if np.linalg.norm(u.puck.linear_velocity[0].numpy()) < 0.005: break
    p1 = u.puck.pose.p[0].numpy()
    print(f"frac {frac}: hand v at release {hand_v:.2f}, puck v after 25 steps {pv:.2f}, travel {p1[0]-puck0[0]:.3f} m, dy {p1[1]-puck0[1]:+.3f}, z {p1[2]:.3f}")
