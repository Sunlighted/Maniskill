import sys, collections, numpy as np, torch, gymnasium as gym
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho, daily_envs
task = "PlaceFragile-v1"; n = 128
env = gym.make(daily_envs.daily_id(task), num_envs=n, obs_mode="state", control_mode=ch.CONTROL_MODE, sim_backend="gpu").unwrapped
env.reset(seed=list(range(n)))
orc = [ho.HumanOracle(env, task, i, np.random.default_rng([i, 7])) for i in range(n)]
for o in orc: o.mistake = False
when = {}; prev = env.broken.cpu().numpy().copy()
for t in range(250):
    snap = ho.Snapshot(env, ho.OBJECTS[task])
    P, Q, G = zip(*(o.act(snap, t) for o in orc))
    env.step(ho.track(env, P, Q, G))
    b = env.broken.cpu().numpy()
    for i in np.where(b & ~prev)[0]:
        o = orc[i]; ks = sorted(o.plan.key_step.items(), key=lambda kv: kv[1]) if o.plan else []
        cur = [k for k, st in ks if st <= o.plan.k][-1] if ks else None
        when[i] = (t, o._kind, cur, round(float(env.impact_speed[i]), 3), round(float(env.peak_force[i]), 1), round(float(env.glass.pose.p[i, 2]), 3), bool(snap.grasped["glass"][i]))
    prev = b.copy()
print("broken", len(when), "of", n, collections.Counter((w[1], w[2]) for w in when.values()))
for i, w in list(when.items())[:10]: print(i, w)
