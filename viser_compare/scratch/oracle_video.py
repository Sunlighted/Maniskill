import sys, numpy as np, torch, gymnasium as gym, imageio
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho, daily_envs
task = sys.argv[1]; n = 4
env = gym.make(daily_envs.daily_id(task), num_envs=n, obs_mode="state", control_mode=ch.CONTROL_MODE, sim_backend="gpu",
               render_mode="rgb_array", max_episode_steps=ho.MAX_STEPS[task]).unwrapped
env.reset(seed=list(range(n)))
orc = [ho.HumanOracle(env, task, i, np.random.default_rng([i, 7])) for i in range(n)]
frames, done_at = [], None
for t in range(ho.MAX_STEPS[task]):
    snap = ho.Snapshot(env, ho.OBJECTS[task])
    P, Q, G = zip(*(o.act(snap, t) for o in orc))
    _, _, _, _, info = env.step(ho.track(env, P, Q, G))
    img = env.render().cpu().numpy()  # (n, H, W, 3)
    frames.append(np.concatenate([np.concatenate(img[:2], 1), np.concatenate(img[2:4], 1)], 0)[::2, ::2])
    if info["success"].cpu().numpy().all() and done_at is None: done_at = t
    if done_at is not None and t > done_at + 15: break
imageio.mimsave(f"renders_new_tasks/{task}_oracle.mp4", frames, fps=20)
imageio.imwrite(f"renders_new_tasks/{task}_start.png", frames[0]); imageio.imwrite(f"renders_new_tasks/{task}_end.png", frames[-1])
print(task, "frames", len(frames), "success", info["success"].cpu().numpy())
