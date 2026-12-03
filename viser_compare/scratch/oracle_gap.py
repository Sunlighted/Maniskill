"""Oracle success under a perturbed env (the oracle's skill is calibrated on the default env)."""
import sys, json, numpy as np, torch, gymnasium as gym
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho, daily_envs
task, kw = sys.argv[1], json.loads(sys.argv[2]); n = 256
env = gym.make(daily_envs.daily_id(task), num_envs=n, obs_mode="state", control_mode=ch.CONTROL_MODE, sim_backend="gpu",
               max_episode_steps=ho.MAX_STEPS[task], **kw).unwrapped
env.reset(seed=list(range(10000, 10000 + n)))
orc = [ho.HumanOracle(env, task, i, np.random.default_rng([10000 + i, 7])) for i in range(n)]
first = np.zeros(n, bool)
for t in range(ho.MAX_STEPS[task]):
    snap = ho.Snapshot(env, ho.OBJECTS[task])
    P, Q, G = zip(*(o.act(snap, t) for o in orc))
    _, _, _, _, info = env.step(ho.track(env, P, Q, G))
    first |= info["success"].cpu().numpy().astype(bool)
print(task, kw, "oracle success", first.mean().round(3))
