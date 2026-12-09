"""Training set of motion-planner demos in the human demos' format (make_mp_demos.sh, step 3).

Like the human-like oracle's demos (collect_human.py), each episode ends at its first success and must fit in
human_oracle.MAX_STEPS; duplicate initial states (seeds the parallel planner workers both reached) are dropped.
Usage: prep_mp_demos.py <Task>Daily-v1 [--episodes 1000]
Reads  demos_mp/raw/<env>/motionplanning/trajectory.state.pd_ee_delta_pose.physx_cpu.{h5,json}
Writes demos_mp/train/<env>/trajectory.state.pd_ee_delta_pose.{h5,json}
"""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from human_oracle import MAX_STEPS  # noqa: E402


def copy_sliced(src, dst, n):
    """Copy group src into dst, every dataset cut to its first n entries."""
    for k, v in src.items():
        if isinstance(v, h5py.Group):
            copy_sliced(v, dst.create_group(k), n)
        else:
            dst.create_dataset(k, data=v[:n])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env_id")
    ap.add_argument("--episodes", type=int, default=1000)
    a = ap.parse_args()
    src = ROOT / "demos_mp" / "raw" / a.env_id / "motionplanning" / "trajectory.state.pd_ee_delta_pose.physx_cpu"
    dst = ROOT / "demos_mp" / "train" / a.env_id / "trajectory.state.pd_ee_delta_pose"
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = json.load(open(f"{src}.json"))
    limit = MAX_STEPS[a.env_id.replace("Daily-v1", "-v1")]
    kept, seeds, why = [], set(), dict(fail=0, long=0, dup=0)
    with h5py.File(f"{src}.h5") as fi, h5py.File(f"{dst}.h5", "w") as fo:
        for e in sorted(meta["episodes"], key=lambda e: e["episode_seed"]):
            g = fi[f"traj_{e['episode_id']}"]
            succ = g["success"][:]
            if not succ.any():
                why["fail"] += 1
                continue
            T = int(np.argmax(succ)) + 1  # actions up to and including the first successful step
            if T > limit:
                why["long"] += 1
                continue
            if e["episode_seed"] in seeds:
                why["dup"] += 1
                continue
            seeds.add(e["episode_seed"])
            go = fo.create_group(f"traj_{e['episode_id']}")
            for k in ("actions", "success", "terminated", "truncated"):
                go.create_dataset(k, data=g[k][:T])
            go.create_dataset("obs", data=g["obs"][:T + 1])
            copy_sliced(g["env_states"], go.create_group("env_states"), T + 1)
            kept.append(dict(e, elapsed_steps=T, success=True,
                             reset_kwargs=dict(e["reset_kwargs"], options=e["reset_kwargs"].get("options") or {})))
            if len(kept) == a.episodes:
                break
    json.dump(dict(meta, episodes=kept, source="motion planner (daily_mp.py), cut at the first success"),
              open(f"{dst}.json", "w"), indent=1)
    L = np.array([e["elapsed_steps"] for e in kept])
    print(f"{a.env_id}: kept {len(kept)} (dropped {why}), len {L.mean():.0f} (max {L.max()}, limit {limit})")
    if len(kept) < a.episodes:
        sys.exit(f"only {len(kept)} < {a.episodes} episodes: generate more")


if __name__ == "__main__":
    main()
