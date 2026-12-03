import sys, numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import collect_human as ch, human_oracle as ho
task = "SlidePuck-v1"; n = 128
env = ch.make_env(task, n); env.reset(seed=list(range(n)))
orc = [ho.HumanOracle(env, task, i, np.random.default_rng([i, 7])) for i in range(n)]
vs = np.linspace(0.10, 0.42, n)
for i, o in enumerate(orc): o.v_override = float(vs[i])
p0 = env.puck.pose.p.cpu().numpy().copy()
for t in range(ho.MAX_STEPS[task]):
    snap = ho.Snapshot(env, ho.OBJECTS[task])
    P, Q, G = zip(*(o.act(snap, t) for o in orc))
    env.step(ho.track(env, P, Q, G))
p1 = env.puck.pose.p.cpu().numpy(); spd = torch.linalg.norm(env.puck.linear_velocity, dim=1).cpu().numpy()
travel = np.linalg.norm(p1[:, :2] - p0[:, :2], axis=1)
for i in range(0, n, 8): print(f"v {vs[i]:.3f} travel {travel[i]:.3f} still_moving {spd[i]:.3f} z {p1[i,2]:.3f}")
ok = (spd < 0.01) & (p1[:, 2] > 0.01)
c = np.sum(travel[ok] * vs[ok] ** 2) / np.sum(vs[ok] ** 4)
print("fit C", c, "resid std", np.std(travel[ok] - c * vs[ok] ** 2))
okk = ok & (p1[:, 2] > 0.015)
A = np.c_[vs[okk], np.ones(okk.sum())]; k, b = np.linalg.lstsq(A, travel[okk], rcond=None)[0]
print("linear fit travel = %.3f v + %.3f, resid std %.4f, n %d" % (k, b, np.std(travel[okk] - A @ [k, b]), okk.sum()))
A2 = np.c_[vs[okk] ** 2, vs[okk], np.ones(okk.sum())]; c2 = np.linalg.lstsq(A2, travel[okk], rcond=None)[0]
print("quad fit", c2.round(3), "resid std %.4f" % np.std(travel[okk] - A2 @ c2))
