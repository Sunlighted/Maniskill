"""Iterated improvement of an SFT flow policy from its own rollouts in variant A (privileged knowledge enters as data):

  rft     1b  rejection-sampled SFT: fine-tune on demos + the policy's successful rollouts; ReST-EM-style options:
              --rft-k attempts per initial state, --rft-max-per-state successes kept per state (balances easy and
              hard states), --rft-restart fine-tunes from the SFT weights on demos + the latest round's successes
  succ    2   success-conditioned: all rollouts, condition = episode success (demos = 1)
  recap   2   RECAP: condition = 1[n-step advantage > threshold] under a privileged V(s) fit on MC returns
  dagger  2   HG-DAgger: the human-like oracle takes over at a random time; fine-tune on its corrections

Conditioned policies are trained with condition dropout (-> unconditional) and act with condition 1; they are also
evaluated with classifier-free guidance (--cfg weights), which gives the succ -> RECAP -> RECAP+CFG chain.

Usage: train_iter.py <Task>-v1 --method recap --sft rl_runs/fp/<run>/ckpt_50000.pt [--rounds 3] [--rollouts 200]
"""
import argparse
import csv
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import human_oracle as ho  # noqa: E402
from fp.agent import EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import ValueModel, mc_returns, nstep_advantages  # noqa: E402
from fp.data import Normalizer, TrajDataset, load_demos  # noqa: E402
from fp.policy import EMA  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402

COLLECT_SEED = 2 * 10 ** 7  # rollout seeds (eval: EVAL_SEED, demos: < 2 * 10 ** 6)
POS, NEG, UNCOND = 1, 0, 2


class Takeover:
    """Rollout step hook: in a fraction of the episodes the oracle takes over at a random step and finishes them."""

    def __init__(self, task, p, frac=(0.1, 0.6), seed=0):
        self.task, self.p, self.frac = task, p, frac
        self.rng = np.random.default_rng(seed)

    def reset(self, env, seeds):
        self.env, self.seeds, n = env, seeds, len(seeds)
        T = ho.MAX_STEPS[self.task]
        take = self.rng.uniform(size=n) < self.p
        self.t0 = np.where(take, (self.rng.uniform(*self.frac, size=n) * T).astype(int), 10 ** 9)
        snap = ho.Snapshot(env, ho.OBJECTS[self.task])
        name = ho.OBJECTS[self.task][0]
        self.rest_z = snap.pose[name][0][:, 2].copy()
        self.oracles = [None] * n

    def __call__(self, t, a):
        active = t >= self.t0
        if not active.any():
            return a, torch.zeros(len(a), dtype=torch.bool)
        snap = ho.Snapshot(self.env, ho.OBJECTS[self.task])
        P, Q, G = snap.tcp_p.copy(), snap.tcp_q.copy(), np.ones(len(a))
        for i in np.flatnonzero(active):
            if self.oracles[i] is None:
                rng = np.random.default_rng([self.seeds[i], 11])
                self.oracles[i] = ho.HumanOracle.takeover(self.env, self.task, i, rng, snap, self.rest_z[i])
            P[i], Q[i], G[i] = self.oracles[i].act(snap, t - self.t0[i])
        m = torch.as_tensor(active, device=a.device)
        return torch.where(m[:, None], ho.track(self.env, P, Q, G), a), m.cpu()


def cut(traj, t0):
    """The part of a trajectory from step t0 on (frames t0..T, actions t0..T-1)."""
    out = {k: v[t0:].copy() for k, v in traj.items() if isinstance(v, np.ndarray)}  # no views of the full rollout
    return {**traj, **out}


def label(pool, method, agent, a, log):
    """Per-step condition labels for the conditioned methods (in place)."""
    if method == "succ":
        for tr in pool:
            tr["cond"] = np.full(len(tr["actions"]), POS if tr["success"].any() else NEG)
        return {}
    dev = "cuda"
    priv_norm = Normalizer.from_state_dict(agent.norms["priv"])
    priv = torch.cat([priv_norm(torch.as_tensor(tr["priv"][:-1], device=dev)) for tr in pool])
    ret = torch.cat([torch.as_tensor(mc_returns(tr), device=dev) for tr in pool])
    value = ValueModel(priv.shape[1]).to(dev).fit(priv, ret, steps=a.value_steps, log=log)
    adv = [nstep_advantages(value, tr, priv_norm, n=a.adv_horizon) for tr in pool]
    thr = float(np.quantile(np.concatenate(adv), 1 - a.pos_frac))
    for tr, ad in zip(pool, adv):
        tr["cond"] = np.where(ad > thr, POS, NEG)
    demo_pos = np.mean(np.concatenate([tr["cond"] for tr in pool if tr.get("source") == "demo"]))
    return dict(adv_thr=thr, demo_pos=float(demo_pos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--method", required=True, choices=["rft", "succ", "recap", "dagger"])
    ap.add_argument("--sft", required=True, help="SFT checkpoint (train_bc.py)")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--rollouts", type=int, default=200, help="episodes collected per round")
    ap.add_argument("--steps", type=int, default=10_000, help="fine-tuning steps per round")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--cond-dropout", type=float, default=0.3)
    ap.add_argument("--pos-frac", type=float, default=0.3, help="RECAP: fraction of steps labeled positive")
    ap.add_argument("--adv-horizon", type=int, default=16)
    ap.add_argument("--value-steps", type=int, default=20_000)
    ap.add_argument("--rft-k", type=int, default=1, help="RFT: attempts per initial state (rollouts = states)")
    ap.add_argument("--rft-max-per-state", type=int, default=0, help="RFT: successes kept per state (0: all)")
    ap.add_argument("--rft-restart", action="store_true",
                    help="RFT: every round from the SFT weights on demos + that round's successes (ReST-EM)")
    ap.add_argument("--p-takeover", type=float, default=0.5, help="DAgger: fraction of episodes the oracle takes over")
    ap.add_argument("--cfg", type=float, nargs="*", default=[1.5, 3.0], help="CFG weights evaluated (conditioned)")
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    agent, ck = PolicyAgent.load(a.sft, num_conditions=2 if a.method in ("succ", "recap") else None)
    sft_args = ck["args"]
    hist, hint = sft_args["history"], sft_args["history_interval"]
    name = a.name or f"{a.task.replace('-v1', '')}_{a.method}_d{sft_args['demos']}_h{hist}_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def log(msg):
        print(f"{name}: {msg}", flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    conditioned = a.method in ("succ", "recap")
    ema = EMA(agent.policy)
    rollout = Rollout(a.task, a.envs, history=hist, history_interval=hint)
    pos = torch.full((a.envs,), POS, device="cuda")

    def evaluate(row, r):
        configs = [("", {})] + ([("_pos", dict(cond=pos))] + [(f"_cfg{w}", dict(cond=pos, cfg=w)) for w in a.cfg]
                                if conditioned and r > 0 else [])
        for tag, kw in configs:
            res = rollout.run(agent.act_fn(ema.model, **kw), a.eval_episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
            row[f"success{tag}"] = float(res["success"].mean())
        log(f"round {r} eval: " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith("success")))

    demos = load_demos(a.task, "train", sft_args["demos"])
    pool = list(demos)
    sft_state = {k: v.clone() for k, v in agent.policy.state_dict().items()}
    rows, t0 = [], time.time()
    takeover = Takeover(a.task, a.p_takeover, seed=a.seed) if a.method == "dagger" else None
    for r in range(a.rounds + 1):
        row = dict(round=r)
        evaluate(row, r)
        row["time"] = time.time() - t0
        rows.append(row)
        if r == a.rounds:
            break
        # ---- collect with the current policy (conditioned ones act positively once trained)
        kw = dict(cond=pos) if conditioned and r > 0 else {}
        trajs, succ, kept = [], [], {}
        for k in range(a.rft_k if a.method == "rft" else 1):  # the same initial states every attempt
            res = rollout.run(agent.act_fn(ema.model, **kw), a.rollouts,
                              seed=COLLECT_SEED + 10 ** 5 * r + a.seed * 10 ** 4, exec_steps=EXEC_STEPS, record=True,
                              step_hook=takeover)
            for i, tr in enumerate(res["trajs"]):
                tr["source"], tr["state"] = f"round{r}", i
                if a.method != "rft":
                    trajs.append(tr)
                elif tr["success"].any() and (a.rft_max_per_state == 0 or kept.get(i, 0) < a.rft_max_per_state):
                    trajs.append(tr)  # RFT keeps only successes (at most --rft-max-per-state per initial state)
                    kept[i] = kept.get(i, 0) + 1
            succ.append(res["success"])
            del res
        row["collect_success"] = float(np.concatenate(succ).mean())
        if a.method == "rft":
            new = trajs
            row["states_solved"] = len(kept)
        elif a.method == "dagger":
            new = []
            for tr in trajs:
                ex = np.flatnonzero(tr["expert"])
                if len(ex) and tr["success"].any():
                    new.append(cut(tr, int(ex[0])))
            row["takeover_success"] = len(new) / max(1, sum(tr["expert"].any() for tr in trajs))
        else:
            new = trajs
        if a.method == "rft" and a.rft_restart:  # ReST-EM: from the SFT weights on demos + this round's data
            pool = demos + new
            agent.policy.load_state_dict(sft_state)
            ema = EMA(agent.policy)
        else:
            pool += new
        del trajs  # rollouts not kept in the pool
        row["added"] = len(new)
        if conditioned:
            row.update(label(pool, a.method, agent, a, log))
        log(f"round {r} collect: " + "  ".join(f"{k} {v}" for k, v in row.items() if not k.startswith("success")))
        # ---- fine-tune on the pool (normalizers stay the SFT policy's)
        data = TrajDataset(pool, chunk=agent.chunk, history=hist, history_interval=hint, norms=agent.norms)
        opt = torch.optim.AdamW(agent.policy.parameters(), lr=a.lr, weight_decay=1e-4)
        losses = []
        for step in range(a.steps):
            b = data.sample(a.batch)
            c = None
            if conditioned:
                c = torch.where(torch.rand(a.batch, device="cuda") < a.cond_dropout, UNCOND, b["cond"])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = agent.policy.loss(b, cond=c)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.policy.parameters(), 1.0)
            opt.step()
            ema.update(agent.policy)
            losses.append(loss.item())
        log(f"round {r} fine-tune: {data.num_steps} steps of data, loss {np.mean(losses[-1000:]):.4f}")
        del data
        gc.collect()
        torch._C._host_emptyCache()  # pinned image buffers grow every round and are never reused by the cache
        agent.save(out / f"ckpt_round{r + 1}.pt", ema.model, extra=dict(args=vars(a), sft_args=sft_args, round=r + 1))
    with open(out / "eval.csv", "w", newline="") as f:
        keys = sorted({k for row in rows for k in row}, key=lambda k: (k != "round", k))
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
