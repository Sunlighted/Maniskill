"""1a: flow behavioral cloning on human-like demos (optionally proprio-history conditioned), evaluated in variant A.

--init <SFT checkpoint>: offline distillation (teacher-student, privileged knowledge enters as data): the SFT policy
(its weights, normalizers and history setting) fine-tuned on --demos episodes of the privileged human-like oracle
(human_oracle.py, the expert DAgger's takeovers use), the SFT's own demos included.
--clean: only the oracle's retry-free demos (fp.data.is_clean: no re-planned subtask), i.e. without recovery behavior.
--demo-root demos_mp: motion-planner demos instead (make_mp_demos.sh: pure planning, open loop, no retries).
--demo-root demos_ours: our method's stage-1 demos (ours_stage1.sh: spawn-scale DR, visual-DR rendering).
--demo-root demos_dr: baseline A2's demos (collect_human.py --dr-prior: every xi ~ dr.PRIOR, visual-DR rendering).
--cotrain demos_real/<Task>_<cell>: baseline C1, sim + real co-training (Maddukuri et al. 2025): every batch mixes
  --cotrain-ratio real samples (the cell's 10 real episodes, collect_real.py --images; successful ones unless
  --cotrain-all) into the sim demos. Run <Task>_cotrain_<cell>_d<D>_h0_s0.

Usage: train_bc.py <Task>-v1 --demos 200 [--history 0] [--steps 100000] [--seed 0] [--wandb]
       train_bc.py <Task>-v1 --init rl_runs/fp/<SFT run>/ckpt_50000.pt --demos 1000 --steps 120000 --lr 1e-4
Saves rl_runs/fp/<run>/ckpt_<step>.pt and eval.csv (success rate of the EMA policy on EVAL episodes).
"""
import argparse
import csv
import ctypes
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.data import CAMS, DemoDataset, TrajDataset, load_demos  # noqa: E402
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
    ap.add_argument("--no-pin", action="store_true", help="images in pageable CPU memory (less RAM than pinned)")
    ap.add_argument("--init", default=None, help="SFT checkpoint to fine-tune (offline distillation)")
    ap.add_argument("--clean", action="store_true", help="retry-free oracle demos only (no recovery behavior)")
    ap.add_argument("--demo-root", default="demos_human", choices=["demos_human", "demos_mp", "demos_ours", "demos_dr"])
    ap.add_argument("--cotrain", default=None, help="real-data root (demos_real/<Task>_<cell>): sim + real co-training")
    ap.add_argument("--cotrain-ratio", type=float, default=0.25, help="fraction of real samples in every batch")
    ap.add_argument("--cotrain-all", action="store_true", help="also the failed real episodes")
    ap.add_argument("--prune-ckpts", action="store_true", help="keep only the best-success and the latest checkpoint")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    init = None
    if a.init:
        agent, init = PolicyAgent.load(a.init)
        a.history, a.history_interval = init["args"]["history"], init["args"]["history_interval"]
    task = a.task.replace('-v1', '')
    tag = ("clean" if a.clean else "") + {"demos_mp": "mp", "demos_ours": "ours", "demos_dr": "dr"}.get(a.demo_root, "")
    name = a.name or (f"{task}_distill{tag}_n{a.demos}_d{init['args']['demos']}_h{a.history}_s{a.seed}" if init else
                      f"{task}_bc{tag}_d{a.demos}_h{a.history}_s{a.seed}")
    if a.cotrain and not a.name:  # d<D>: the SFT's demo count, as the other runs of the task
        cell = Path(a.cotrain).name.split("_", 1)[1]
        m = re.search(r"_d(\d+)_h", Path(a.init).parent.name) if init else None
        name = f"{task}_cotrain{tag}_{cell}_d{m.group(1) if m else a.demos}_h{a.history}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)

    data = DemoDataset(a.task, "train", a.demos, history=a.history, history_interval=a.history_interval,
                       norms=agent.norms if init else None, pin=not a.no_pin, clean=a.clean,
                       root=a.demo_root)  # fine-tuning keeps the SFT's normalizers
    for t in data.trajs:  # the dataset holds its own copy of the images: drop the loaded ones (RAM)
        for c in CAMS:
            t.pop(c, None)
    ctypes.CDLL("libc.so.6").malloc_trim(0)  # hand the freed heap back to the OS
    if not init:
        agent = PolicyAgent.build(data, history=a.history)
    real = None
    if a.cotrain:
        trajs = [t for t in load_demos(a.task, "train", None, root=a.cotrain) if a.cotrain_all or t["success"].any()]
        print(f"co-training: {len(trajs)} real episodes from {a.cotrain}, ratio {a.cotrain_ratio}", flush=True)
        if trajs:
            real = TrajDataset(trajs, history=a.history, history_interval=a.history_interval, norms=agent.norms,
                               pin=not a.no_pin)
    n_real = int(round(a.cotrain_ratio * a.batch)) if real is not None else 0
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
        batch = data.sample(a.batch - n_real)
        if n_real:  # sim + real co-training: concatenate a real batch
            rb = real.sample(n_real)
            batch = {k: ([torch.cat([x, y]) for x, y in zip(v, rb[k])] if isinstance(v, list) else torch.cat([v, rb[k]]))
                     for k, v in batch.items()}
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
