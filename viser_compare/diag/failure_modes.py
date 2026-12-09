"""Where flow policies fail, and whether they retry: grasp events of the task's first object on the EVAL episodes.

Per episode (up to its first success): close events = open -> closed crossings of the gripper command; a close "works"
when the object is grasped within GRASP_WINDOW steps of it; the object is "lost" when a grasp ends before success.
Failures are split into: no grasp ever / lost and never re-closed / lost, re-closed in vain / still holding at the end.
Retry: among episodes whose first close did not work, the share that closes again and the share that still succeeds.
Usage: diag/failure_modes.py <Task> <run>[:<ckpt>] ... [--episodes 100]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from human_oracle import OBJECTS  # noqa: E402

GRASP_WINDOW = 15


class Recorder:
    """step_hook: logs the gripper command and the grasp state of `obj` before every control step."""

    def __init__(self, obj):
        self.obj, self.batches, self.cur = obj, [], None

    def reset(self, env, seeds):
        self.env = env
        self.cur = dict(grip=[], grasped=[])
        self.batches.append(self.cur)

    def __call__(self, t, a):
        u = self.env.unwrapped
        self.cur["grip"].append(a[:, -1].float().cpu().numpy())
        self.cur["grasped"].append(u.agent.is_grasping(getattr(u, self.obj)).cpu().numpy())
        return a, torch.zeros(len(a), dtype=torch.bool)


def episode_stats(grip, grasped, T, success):
    g, h = grip[:T] < 0, grasped[:T].astype(bool)
    closes = np.flatnonzero(g[1:] & ~g[:-1]) + 1
    if g[0]:
        closes = np.r_[0, closes]
    works = [h[c:c + GRASP_WINDOW].any() for c in closes]
    ends = np.flatnonzero(h[:-1] & ~h[1:]) + 1  # grasp lost at these steps
    lost = len(ends) > 0 and not (success or h[-1])
    reclosed = lost and (closes > ends[-1] - 1).any()
    if success:
        kind = "success"
    elif not h.any():
        kind = "no grasp"
    elif h[-1]:
        kind = "holding at end"
    else:
        kind = "lost, re-closed" if reclosed else "lost, no re-close"
    first_failed = len(works) > 0 and not works[0]
    return dict(kind=kind, closes=len(closes), first_failed=first_failed,
                retried=first_failed and len(closes) > 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--episodes", type=int, default=100)
    a = ap.parse_args()
    task = f"{a.task}-v1"
    rollout = Rollout(task, 50, history=0)
    kinds = ["success", "no grasp", "lost, no re-close", "lost, re-closed", "holding at end"]
    print(f"{'run':52s} " + " ".join(f"{k:>17s}" for k in kinds) + "  first close failed: retried / succeeded")
    for spec in a.runs:
        run, _, ck = spec.partition(":")
        agent, _ = PolicyAgent.load(ROOT / "rl_runs" / "fp" / run / (ck or "last.pt"))
        agent.policy.eval().requires_grad_(False)

        @torch.no_grad()
        def act(raw, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                f = agent.policy.features(agent.obs_batch(raw)).float()
            x = agent.policy.sample(None, noise=torch.randn(len(f), agent.policy.act_dim, device="cuda"), feat=f)
            return agent.act_norm.inv(x.float().view(len(x), -1, ACT_DIM)).clamp(-1, 1)

        rec = Recorder(OBJECTS[task][0])
        torch.manual_seed(0)
        res = rollout.run(act, a.episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS, step_hook=rec)
        grip = np.concatenate([np.stack(b["grip"], 1) for b in rec.batches])[:a.episodes]
        grasped = np.concatenate([np.stack(b["grasped"], 1) for b in rec.batches])[:a.episodes]
        st = [episode_stats(grip[i], grasped[i], int(res["length"][i]), bool(res["success"][i]))
              for i in range(a.episodes)]
        frac = {k: np.mean([s["kind"] == k for s in st]) for k in kinds}
        ff = [s for s in st if s["first_failed"]]
        retry = f"{len(ff):3d} eps: {np.mean([s['retried'] for s in ff]) if ff else 0:.2f} / " \
                f"{np.mean([s['kind'] == 'success' for s in ff]) if ff else 0:.2f}"
        print(f"{spec:52s} " + " ".join(f"{frac[k]:17.2f}" for k in kinds) + f"  {retry}", flush=True)


if __name__ == "__main__":
    main()
