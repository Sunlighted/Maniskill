"""RFT with Q-guided steering: the deployed policy is the steered policy pi_s = steer(pi_theta, Q_vis, coeff)
(train_qpilots.steered_sample: universal guidance by the gradient of a deployable visual critic), pi_theta improved by
rejection-sampled fine-tuning on pi_s's successes. Every round:

  1. collect --rollouts episodes with pi_s (round 0: no critic yet, i.e. the SFT policy), --expl-noise on the executed
     part of the normalized chunk (action coverage for the critic);
  2. RFT: fine-tune pi_theta's velocity field on the SFT demos + every successful rollout so far (the SFT's IMPALA
     encoder stays frozen, so pi_theta and Q_vis share its features; flow-matching loss on stored features of
     --bc-aug random-shift augmentations of every frame, the SFT's training augmentation);
  3. evaluate the steered policy, not the data's behaviour mixture: Q_priv(s_priv, a) by fitted Q evaluation on all
     chunk transitions so far, y = r + gamma^E (1 - done) Q_priv_target(s', a'), a' ~ steer(pi_theta_new, Q_vis_old,
     coeff)(s') sampled afresh every round; an episode's last transition is terminal (success, or the step limit);
  4. distill Q_vis(features, a) <- Q_priv on pi_theta's chunks (+ --expl-noise) at the visited states;
  5. evaluate pi_s (--coeff) and pi_theta alone (coeff 0); the last round also --eval-coeffs.
Saves ckpt_round{r+1}.pt (pi_theta, EMA weights) and critics_round{r}.pt; diag/unified_eval.py "<run>@rfts<coeff>"
deploys the last pair. Collection seeds, rounds, rollouts and fine-tuning match train_iter.py --method rft.

Usage: train_rft_steer.py <Task>-v1 --sft rl_runs/fp/<run>/ckpt_50000.pt [--rounds 6] [--coeff 0.1]
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import GAMMA, QModel, act_norm_chunk, hold_pad  # noqa: E402
from fp.data import CAMS, Normalizer, load_demos  # noqa: E402
from fp.policy import EMA  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from train_bon import Critic, fit  # noqa: E402
from train_iter import COLLECT_SEED  # noqa: E402
from train_qpilots import QMean, steered_sample  # noqa: E402

E = EXEC_STEPS * ACT_DIM


class FeatData:
    """Flow-BC samples from trajectories with per-frame features of augmented images (feat_aug: (copies, T + 1, D)):
    (features of a random copy at step t, normalized action chunk from t, hold-padded past the episode end like
    fp.data.TrajDataset)."""

    def __init__(self, trajs, act_norm, chunk, dev="cuda"):
        lens = np.array([len(t["actions"]) for t in trajs])
        self.F = torch.from_numpy(np.concatenate([t["feat_aug"][:, :-1] for t in trajs], 1)).to(dev)
        self.A = torch.from_numpy(np.concatenate([t["actions"] for t in trajs])).to(dev, torch.float32)
        self.start = torch.tensor(np.r_[0, np.cumsum(lens)[:-1]], device=dev)
        self.lens = torch.tensor(lens, device=dev)
        self.ep = torch.repeat_interleave(torch.arange(len(trajs), device=dev), self.lens)
        self.n, self.act_norm, self.chunk, self.dev = int(lens.sum()), act_norm, chunk, dev

    def sample(self, b):
        i = torch.randint(self.n, (b,), device=self.dev)
        ep = self.ep[i]
        tt = (i - self.start[ep])[:, None] + torch.arange(self.chunk, device=self.dev)
        valid = tt < self.lens[ep][:, None]
        a = self.A[self.start[ep][:, None] + torch.minimum(tt, self.lens[ep][:, None] - 1)]
        hold = torch.zeros_like(a)
        hold[..., -1] = a[..., -1]
        a = torch.where(valid[..., None], a, hold)
        return self.F[torch.randint(len(self.F), (b,), device=self.dev), i].float(), self.act_norm(a).flatten(1)


def transitions(tr):
    """Chunk transitions of a recorded trajectory with features (the last one terminal)."""
    T = len(tr["actions"])
    ts = np.arange(0, T, EXEC_STEPS)
    nxt = np.minimum(ts + EXEC_STEPS, T)
    last = (nxt == T).astype(np.float32)
    return dict(P=tr["priv"][ts], NP=tr["priv"][nxt], Fs=tr["feat"][ts], NF=tr["feat"][nxt], D=last,
                R=last * float(tr["success"].any()),
                A=np.stack([hold_pad(tr["actions"][t:t + EXEC_STEPS], EXEC_STEPS).reshape(-1) for t in ts]))


def fit_fqe(P, A, R, NP, NA, D, steps, batch=512, lr=3e-4, heads=2, log=None, tag=""):
    """Fitted Q evaluation of the policy that chose NA at the next states (Polyak target, ensemble mean)."""
    q = QModel(P.shape[1], A.shape[1], n=heads, width=512, depth=3).to(P.device)
    opt = torch.optim.AdamW(q.net.parameters(), lr=lr, weight_decay=1e-4)
    g = GAMMA ** EXEC_STEPS
    for k in range(steps):
        i = torch.randint(len(P), (batch,), device=P.device)
        with torch.no_grad():
            y = R[i] + g * (1 - D[i]) * q(NP[i], NA[i], target=True).mean(0)
        loss = F.mse_loss(q(P[i], A[i]), y.expand(heads, -1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        q.update_target()
        if log and (k + 1) % 10000 == 0:
            log(f"{tag} step {k + 1}: td mse {loss.item():.5f}  mean Q {y.mean().item():.3f}")
    return QMean(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--sft", required=True)
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--rollouts", type=int, default=200, help="episodes collected per round")
    ap.add_argument("--coeff", type=float, default=0.1, help="steering coeff of the collected and deployed policy")
    ap.add_argument("--expl-noise", type=float, default=0.03, help="std of the collection noise (normalized chunk)")
    ap.add_argument("--steps", type=int, default=10_000, help="RFT fine-tuning steps per round")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--bc-aug", type=int, default=8, help="random-shift copies of every RFT frame")
    ap.add_argument("--q-steps", type=int, default=50_000)
    ap.add_argument("--distill-steps", type=int, default=30_000)
    ap.add_argument("--distill-samples", type=int, default=8, help="policy chunks sampled per state (each round)")
    ap.add_argument("--q-heads", type=int, default=5, help="Q_vis ensemble size")
    ap.add_argument("--q-batch", type=int, default=512)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--eval-coeffs", type=float, nargs="*", default=[0.05, 0.2], help="extra coeffs, last round")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = "cuda"
    agent, ck = PolicyAgent.load(a.sft)
    sft_args = ck["args"]
    assert sft_args["history"] == 0, "features are per frame: Markovian SFT policies only"
    pol = agent.policy
    pol.enc.requires_grad_(False)
    ema = EMA(pol)
    name = a.name or f"{a.task.replace('-v1', '')}_rftsteer_c{a.coeff:g}_d{sft_args['demos']}_h0_s{a.seed}"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "a")

    def log(msg):
        print(f"{name}: {msg}", flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    priv_norm = Normalizer.from_state_dict(agent.norms["priv"])
    rollout = Rollout(a.task, a.envs)

    @torch.no_grad()
    def feats(imgs, prop, augment=False):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return ema.model.features(dict(imgs=imgs, proprio=agent.prop_norm(prop)), augment).float()

    def traj_feats(tr, aug=False, bs=1024):
        """Per-frame features of a recorded trajectory (frozen encoder; aug: also --bc-aug augmented copies, for RFT);
        its images are dropped."""
        f, fa = [], []
        for i in range(0, len(tr["proprio"]), bs):
            imgs = [torch.from_numpy(tr[c][i:i + bs]).to(dev) for c in CAMS]
            prop = torch.from_numpy(tr["proprio"][i:i + bs]).to(dev)
            f.append(feats(imgs, prop).half().cpu())
            if aug:
                fa.append(torch.stack([feats(imgs, prop, True).half().cpu() for _ in range(a.bc_aug)]))
        for c in CAMS:
            del tr[c]
        tr["feat"] = torch.cat(f).numpy()
        if aug:
            tr["feat_aug"] = torch.cat(fa, 1).numpy()
        return tr

    def steer(f, q_vis, coeff):
        """Normalized chunks of the steered policy at features f (plain pi_theta without a critic)."""
        if q_vis is None or coeff == 0:
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                return ema.model.sample(None, feat=f).float()
        return steered_sample(ema.model, f, f, q_vis, coeff)

    def act_fn(q_vis, coeff, noise=0.0):
        def act(raw, t):
            x = steer(feats(raw["imgs"], raw["proprio"]), q_vis, coeff)
            if noise:
                x[:, :E] += noise * torch.randn_like(x[:, :E])
            return agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
        return act

    def evaluate(q_vis, coeff):
        torch.manual_seed(0)
        return float(rollout.run(act_fn(q_vis, coeff), a.eval_episodes, seed=EVAL_SEED,
                                 exec_steps=EXEC_STEPS)["success"].mean())

    demos = [traj_feats(t, aug=True) for t in load_demos(a.task, "train", sft_args["demos"])]
    succ_pool, trans = [], {k: [] for k in ("P", "NP", "Fs", "NF", "D", "R", "A")}
    q_vis, rows, t0 = None, [], time.time()
    for r in range(a.rounds):
        # ---- 1. collect with the steered policy (batch by batch: images are turned into features right away)
        coeff = a.coeff if q_vis is not None else 0.0
        succ, added = [], 0
        seed0 = COLLECT_SEED + 10 ** 5 * r + a.seed * 10 ** 4
        for s0 in range(seed0, seed0 + a.rollouts, a.envs):
            res = rollout.run(act_fn(q_vis, coeff, a.expl_noise), min(a.envs, seed0 + a.rollouts - s0), seed=s0,
                              exec_steps=EXEC_STEPS, record=True)
            succ.append(res["success"])
            for tr in res["trajs"]:
                tr = traj_feats(tr, aug=bool(tr["success"].any()))
                for k, v in transitions(tr).items():
                    trans[k].append(v)
                if tr["success"].any():
                    succ_pool.append(dict(feat_aug=tr["feat_aug"], actions=tr["actions"]))
                    added += 1
            del res
        collect_success = float(np.concatenate(succ).mean())
        log(f"round {r} collect (coeff {coeff}): success {collect_success:.3f}, added {added}  "
            f"{time.time() - t0:.0f}s")
        # ---- 2. RFT on the demos + all successes (velocity field only)
        data = FeatData(demos + succ_pool, agent.act_norm, agent.chunk)
        pol.train()
        opt = torch.optim.AdamW(pol.field.parameters(), lr=a.lr, weight_decay=1e-4)
        losses = []
        for _ in range(a.steps):
            f, x1 = data.sample(a.batch)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x0 = torch.randn_like(x1)
                t = pol.sample_t(len(x1), dev)
                loss = ((pol.field(f, (1 - t) * x0 + t * x1, t, None) - (x1 - x0)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pol.field.parameters(), 1.0)
            opt.step()
            ema.update(pol)
            losses.append(loss.item())
        log(f"round {r} RFT: {data.n} steps of data, loss {np.mean(losses[-1000:]):.4f}")
        del data
        agent.save(out / f"ckpt_round{r + 1}.pt", ema.model, extra=dict(args=vars(a), sft_args=sft_args, round=r + 1))
        # ---- 3. fitted Q evaluation of steer(pi_theta_new, Q_vis_old) on all transitions so far
        T = {k: torch.as_tensor(np.concatenate(v), device=dev).float() for k, v in trans.items()}
        P, NP = priv_norm(T["P"]), priv_norm(T["NP"])
        A = act_norm_chunk(agent.act_norm, T["A"])
        NA = torch.zeros_like(A)
        live = torch.nonzero(T["D"] == 0)[:, 0]
        for j in range(0, len(live), 4096):
            i = live[j:j + 4096]
            x = steer(T["NF"][i], q_vis, coeff=a.coeff)
            NA[i] = act_norm_chunk(agent.act_norm,
                                   agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)[:, :EXEC_STEPS].flatten(1))
        q_priv = fit_fqe(P, A, T["R"], NP, NA, T["D"], a.q_steps, a.q_batch, log=log, tag=f"r{r} FQE Q_priv")
        q_priv.eval().requires_grad_(False)
        # ---- 4. distill the deployable Q_vis(features, a) <- Q_priv around pi_theta's chunks
        Fs, K = T["Fs"], a.distill_samples
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):  # K chunks of pi_theta per state, once
            X = torch.cat([ema.model.sample(None, feat=Fs[j:j + 2048].repeat_interleave(K, 0)).float()[:, :E]
                           for j in range(0, len(Fs), 2048)])

        def s_vis():
            i = torch.randint(len(P), (a.q_batch,), device=dev)
            x = X[i * K + torch.randint(K, (a.q_batch,), device=dev)]
            x = x + a.expl_noise * torch.randn_like(x)
            with torch.no_grad():
                y = q_priv(P[i], x)
            return Fs[i], x, y

        q_vis = fit(Critic(Fs.shape[1] + E, n=a.q_heads).to(dev), s_vis, a.distill_steps, log=log,
                    tag=f"r{r} Q_vis").eval().requires_grad_(False)
        torch.save(dict(q_priv=q_priv.state_dict(), q_vis=q_vis.state_dict(), sft=a.sft, args=vars(a), round=r),
                   out / f"critics_round{r}.pt")
        del T, P, NP, A, NA, Fs, X
        # ---- 5. evaluate pi_s and pi_theta
        row = dict(round=r + 1, collect_success=collect_success, added=added,
                   success_policy=evaluate(None, 0.0), success_steered=evaluate(q_vis, a.coeff))
        if r == a.rounds - 1:
            for c in a.eval_coeffs:
                row[f"success_c{c:g}"] = evaluate(q_vis, c)
        row["time"] = time.time() - t0
        rows.append(row)
        log(f"round {r + 1} eval: " + "  ".join(f"{k} {v:.3f}" for k, v in row.items() if k.startswith("success")))
        keys = sorted({k for rw in rows for k in rw}, key=lambda k: (k != "round", k))
        with open(out / "eval.csv", "w", newline="") as fo:
            w = csv.DictWriter(fo, keys)
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
