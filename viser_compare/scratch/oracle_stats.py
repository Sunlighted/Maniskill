"""Run the human oracle on GPU (no files written): success, lengths, segment outcomes."""
import sys, json, collections, numpy as np, torch, gymnasium as gym
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho, daily_envs
task = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
env = gym.make(daily_envs.daily_id(task), num_envs=n, obs_mode="state", control_mode=ch.CONTROL_MODE, sim_backend="gpu",
               max_episode_steps=ho.MAX_STEPS[task], **kw).unwrapped
env.reset(seed=list(range(n)))
orc = [ho.HumanOracle(env, task, i, np.random.default_rng([i, 7])) for i in range(n)]
first = np.full(n, -1); extra = collections.defaultdict(list)
for t in range(ho.MAX_STEPS[task]):
    snap = ho.Snapshot(env, ho.OBJECTS[task])
    P, Q, G = zip(*(o.act(snap, t) for o in orc))
    _, _, _, _, info = env.step(ho.track(env, P, Q, G))
    s = info["success"].cpu().numpy().astype(bool)
    first[(first < 0) & s] = t
    if (first >= 0).all(): break
ev = env.evaluate()
ok = first >= 0
print(task, kw, f"success {ok.mean():.3f}  median len {np.median(first[ok]) if ok.any() else -1:.0f}  p90 {np.percentile(first[ok], 90) if ok.any() else -1:.0f}")
c = collections.Counter((seg["kind"], seg["success"]) for o in orc for seg in o.segments)
print(sorted(c.items(), key=str))
for k in ("broken", "impact_speed", "placed"):
    if k in ev: print(k, "mean", ev[k].float().mean().item())
