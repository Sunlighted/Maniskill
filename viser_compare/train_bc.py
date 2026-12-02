"""1a: flow behavioral cloning on human-like demos (optionally proprio-history conditioned), evaluated in variant A.

Usage: train_bc.py <Task>-v1 --demos 200 [--history 0] [--steps 100000] [--seed 0] [--wandb]
Saves rl_runs/fp/<run>/ckpt_<step>.pt and eval.csv (success rate of the EMA policy on EVAL episodes).
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.data import DemoDataset  # noqa: E402
from fp.policy import EMA  # noqa: E402
from fp.rollout import Rollout  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--demos", type=int, default=200)
    ap.add_argument("--history", type=int, default=0, help="number of past proprio frames (0: Markovian)")
    ap.add_argument("--history-interval", type=int, default=2)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--eval-envs", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--prune-ckpts", action="store_true", help="keep only the best-success and the latest checkpoint")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    name = a.name or f"{a.task.replace('-v1', '')}_bc_d{a.demos}_h{a.history}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)

    data = DemoDataset(a.task, "train", a.demos, history=a.history, history_interval=a.history_interval)
    agent = PolicyAgent.build(data, history=a.history)
    ema = EMA(agent.policy)
    opt = torch.optim.AdamW(agent.policy.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    rollout = Rollout(a.task, a.eval_envs, history=a.history, history_interval=a.history_interval)
    print(f"{name}: {len(data.episodes)} demos, {data.num_steps} steps, "
          f"{sum(p.numel() for p in agent.policy.parameters()) / 1e6:.1f}M params", flush=True)
    if a.wandb:
        import wandb

        wandb.init(project="ManiSkill-Daily-FP", name=name, config=vars(a))
    log = open(out / "eval.csv", "w", newline="")
    w = csv.writer(log)
    w.writerow(["step", "success", "mean_len", "loss", "time"])
    t0, losses = time.time(), []
    scores = {}  # step -> success of the checkpoints still on disk (--prune-ckpts)
    for step in range(1, a.steps + 1):
        batch = data.sample(a.batch)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = agent.policy.loss(batch)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.0)
        opt.step()
        sched.step()
        ema.update(agent.policy)
        losses.append(loss.item())
        if step % a.eval_every == 0 or step == a.steps:
            res = rollout.run(agent.act_fn(ema.model), a.eval_episodes, exec_steps=EXEC_STEPS)
            sr, ml = float(res["success"].mean()), float(res["length"][res["success"]].mean()) if res["success"].any() else 0.0
            row = [step, sr, ml, float(np.mean(losses[-1000:])), time.time() - t0]
            w.writerow(row)
            log.flush()
            print(f"{name} step {step}: success {sr:.3f}  len {ml:.0f}  loss {row[3]:.4f}  {row[4]:.0f}s", flush=True)
            if a.wandb:
                wandb.log(dict(success=sr, mean_len=ml, loss=row[3]), step=step)
            agent.save(out / f"ckpt_{step}.pt", ema.model, extra=dict(args=vars(a), step=step, success=sr))
            if a.prune_ckpts:  # disk is tight: each checkpoint is ~150 MB
                scores[step] = sr
                best = max(scores, key=lambda k: (scores[k], k))
                for k in list(scores):
                    if k not in (best, step):
                        (out / f"ckpt_{k}.pt").unlink(missing_ok=True)
                        del scores[k]


if __name__ == "__main__":
    main()
