"""CPU, no rendering: run the human oracle on one env per seed and keep every step's state dict + a few task metrics
(for picking characteristic frames of the sim-vs-real figure). Usage: fig_states.py TASK OUT.pkl [seeds...]"""
import sys, json, pickle, numpy as np, torch, gymnasium as gym
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho, daily_envs
from mani_skill.utils import common
task, out = sys.argv[1], sys.argv[2]
seeds = [int(x) for x in sys.argv[3:]] or [0, 1, 2, 3]
kw = dict(board_friction=1 / 3) if task == "SlidePuck-v1" else {}  # CPU applies the full coefficient: match GPU
env = gym.make(daily_envs.daily_id(task), num_envs=1, obs_mode="state", control_mode=ch.CONTROL_MODE,
               sim_backend="physx_cpu", max_episode_steps=ho.MAX_STEPS[task], **kw).unwrapped
res = {}
for seed in seeds:
    env.reset(seed=seed)
    orc = ho.HumanOracle(env, task, 0, np.random.default_rng([seed, 7]))
    states, mets, first = [], [], -1
    for t in range(ho.MAX_STEPS[task]):
        states.append(common.to_numpy(common.batch(env.get_state_dict())) if False else
                      {k: (v if not isinstance(v, dict) else {kk: vv.cpu().numpy() for kk, vv in v.items()})
                       for k, v in env.get_state_dict().items()})
        snap = ho.Snapshot(env, ho.OBJECTS[task])
        P, Q, G = orc.act(snap, t)
        _, _, _, _, info = env.step(ho.track(env, [P], [Q], [G]))
        m = {k: float(v.reshape(-1)[0]) for k, v in info.items() if torch.is_tensor(v) and v.numel() == 1}
        m["tcp"] = env.agent.tcp.pose.p[0].cpu().numpy()
        for n in ho.OBJECTS[task]:
            m[n] = getattr(env, n).pose.p[0].cpu().numpy()
        mets.append(m)
        if m.get("success", 0) and first < 0:
            first = t
        if first >= 0 and t > first + 15:
            break
    print(task, "seed", seed, "success step", first, "len", len(states), flush=True)
    res[seed] = dict(states=states, mets=mets, first=first)
    if first >= 0 and sum(r["first"] >= 0 for r in res.values()) >= 2:
        break
pickle.dump(res, open(out, "wb"))
