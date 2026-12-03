import sys, numpy as np, gymnasium as gym
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho, daily_envs
task = "PlaceFragile-v1"; n = 256
for drop in [0.0, 0.01, 0.02, 0.04]:
    for lim in [False, True]:
        env = gym.make(daily_envs.daily_id(task), num_envs=n, obs_mode="state", control_mode=ch.CONTROL_MODE, sim_backend="gpu",
                       impact_limit=lim).unwrapped
        env.reset(seed=list(range(n)))
        orc = [ho.HumanOracle(env, task, i, np.random.default_rng([i, 7])) for i in range(n)]
        for o in orc: o.place_drop = drop; o.mistake = False
        first = np.zeros(n, bool)
        for t in range(ho.MAX_STEPS[task]):
            snap = ho.Snapshot(env, ho.OBJECTS[task]); P, Q, G = zip(*(o.act(snap, t) for o in orc))
            _, _, _, _, info = env.step(ho.track(env, P, Q, G)); first |= info["success"].cpu().numpy().astype(bool)
        print(f"release {drop*100:.0f} cm above: success with impact_limit={lim}: {first.mean():.3f}  (broken {env.broken.float().mean().item():.3f})", flush=True)
        env.close()
