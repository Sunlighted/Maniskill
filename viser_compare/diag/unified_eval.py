"""Evaluate SFT and fine-tuned policies of any method on one common set of episodes (seeds EVAL_SEED ...).

Each policy is given as <run name>[:<checkpoint file>] under rl_runs/fp/. Flow-policy checkpoints (SFT, ReinFlow, FPO++,
QF3, iterative methods) are run with ODE sampling from random noise ("ode") and zero noise ("zero"); residual / DSRL
runs (train_rl.py, train_ours.py) with their deterministic actor on the SFT policy (A7 object-pose residuals with
beta's pose estimator, C3 VLaRL residuals without their training-time mapper); "_rma_" runs (train_rma.py) with
their actor and adaptation module; "<QF3 run>@qgs<coeff>" is Q-guided steering: the
frozen SFT policy of that QF3 run, steered at test time by its privileged critic (train_qpilots.steered_sample). The sampling noise is seeded, so a policy gets the
same numbers every time.
"<qpilots run>@iqls<coeff>": the frozen SFT policy steered the same way by that run's deployable visual critic Q_vis
(train_qpilots.py --critic-loss iql, the critics of its last round). "<rftsteer run>@rfts<coeff>": the RFT-trained policy
of a train_rft_steer.py run steered by its Q_vis (the last round's pair: the deployed steered policy). --variant Z1 / Z2 / Z3 / G / G+ evaluates under the visual gap (graded levels: realism.LEVELS;
G / G+ use ray-traced cameras on GPU PhysX, gpu_rt).
--gap applies one non-visual gap axis (gaps.py: rho:s, friction:f, mass:m, delay:k, gain:g, tol:k).
Results are appended to rl_runs/fp/unified_eval.csv (last columns: variant, gap).
Usage: diag/unified_eval.py <Task> <run>[:<ckpt>] ... [--episodes 400] [--variant G] [--gap delay:2] [--modes ode]
"""
import argparse
import csv
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import gaps  # noqa: E402
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import QModel  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from train_bon import Critic  # noqa: E402
from train_qpilots import steered_sample  # noqa: E402
from train_rl import DSRL, Residual  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("task")
ap.add_argument("runs", nargs="+")
ap.add_argument("--episodes", type=int, default=400)
ap.add_argument("--variant", default="A", choices=["A", "Z1", "Z2", "Z3", "G", "G+"])
ap.add_argument("--gap", default=None, help="one non-visual gap, e.g. rho:1.5 (gaps.py)")
ap.add_argument("--envs", type=int, default=None, help="default: 50 (rasterized), 16 (G), 8 (G+)")
ap.add_argument("--csv", default="unified_eval.csv", help="results file under rl_runs/fp (diagnostics: another one)")
ap.add_argument("--modes", nargs="+", default=["ode", "zero"], choices=["ode", "zero"], help="flow-policy sampling")
a = ap.parse_args()
R = ROOT / "rl_runs" / "fp"
if a.variant in ("G", "G+"):
    import gpu_rt  # noqa: E402

    gpu_rt.enable()
with gaps.build(f"{a.task}-v1", a.gap):
    rollout = Rollout(f"{a.task}-v1", a.envs or {"G": 16, "G+": 8}.get(a.variant, 50), variant=a.variant, history=0)
gaps.attach(rollout.env, f"{a.task}-v1", a.gap)
hook = gaps.step_hook(a.gap)
out = open(R / a.csv, "a", newline="")
w = csv.writer(out)


def flow_act(agent, zero):
    @torch.no_grad()
    def act(raw, t):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = agent.policy.features(agent.obs_batch(raw)).float()
        n = (torch.zeros if zero else torch.randn)(len(f), agent.policy.act_dim, device="cuda")
        x = agent.policy.sample(None, noise=n, feat=f).float()
        return agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
    return act


def run(name, mode, act):
    torch.manual_seed(0)
    s = rollout.run(act, a.episodes, seed=EVAL_SEED, exec_steps=EXEC_STEPS, step_hook=hook)["success"].astype(float)
    se = s.std() / np.sqrt(len(s))
    print(f"{name:40s} {a.variant:3s} {a.gap or '-':12s} {mode:5s} {s.mean():.3f} +- {se:.3f}", flush=True)
    w.writerow([time.strftime("%m-%d %H:%M"), a.task, name, mode, a.episodes, f"{s.mean():.4f}", f"{se:.4f}",
                a.variant, a.gap or ""])
    out.flush()


def qgs_act(qf3_dir, coeff):
    """Frozen SFT policy of a QF3 run steered by that run's (privileged) critic."""
    qf3_args = torch.load(qf3_dir / "last.pt", weights_only=False)["args"]
    base, _ = PolicyAgent.load(qf3_args["sft"])
    base.policy.eval().requires_grad_(False)
    priv_norm = Normalizer.from_state_dict(base.norms["priv"])
    qf = QModel(base.norms["priv"]["lo"].shape[0], EXEC_STEPS * ACT_DIM, n=qf3_args.get("heads", 10), width=512,
                depth=4).cuda()
    qf.load_state_dict(torch.load(qf3_dir / "critic.pt", weights_only=False))
    qf.eval().requires_grad_(False)

    def act(raw, t):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = base.policy.features(base.obs_batch(raw)).float()
        x = steered_sample(base.policy, f, priv_norm(raw["priv"]), lambda s, x: qf(s, x).mean(0), coeff)
        return base.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
    return act


def iqls_act(run_dir, coeff):
    """Frozen SFT policy steered by the visual critic (SFT features, executed chunk) of a train_qpilots run."""
    ck = max(run_dir.glob("critics_round*.pt"), key=lambda p: int(p.stem.split("round")[1]))
    c = torch.load(ck, weights_only=False)
    base, _ = PolicyAgent.load(c["sft"])
    base.policy.eval().requires_grad_(False)
    qv = Critic(c["q_vis"]["net.nets.0.inp.weight"].shape[1], n=c["args"]["q_heads"]).cuda()
    qv.load_state_dict(c["q_vis"])
    qv.eval().requires_grad_(False)
    print(f"steering critic: {ck}", flush=True)

    def act(raw, t):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = base.policy.features(base.obs_batch(raw)).float()
        x = steered_sample(base.policy, f, f, qv, coeff)
        return base.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
    return act


def rfts_act(run_dir, coeff):
    """The steered policy of a train_rft_steer run: its last RFT policy steered by the last round's visual critic."""
    ck = max(run_dir.glob("critics_round*.pt"), key=lambda p: int(p.stem.split("round")[1]))
    c = torch.load(ck, weights_only=False)
    agent, _ = PolicyAgent.load(run_dir / f"ckpt_round{c['round'] + 1}.pt")
    agent.policy.eval().requires_grad_(False)
    qv = Critic(c["q_vis"]["net.nets.0.inp.weight"].shape[1], n=c["args"]["q_heads"]).cuda()
    qv.load_state_dict(c["q_vis"])
    qv.eval().requires_grad_(False)
    print(f"steered policy: ckpt_round{c['round'] + 1}.pt + {ck.name}", flush=True)

    def act(raw, t):
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            f = agent.policy.features(agent.obs_batch(raw)).float()
        x = steered_sample(agent.policy, f, f, qv, coeff)
        return agent.act_norm.inv(x.view(len(x), -1, ACT_DIM)).clamp(-1, 1)
    return act


for spec in a.runs:
    spec, _, rfts = spec.partition("@rfts")
    if rfts:
        run(f"{spec}@rfts{rfts}", "rfts", rfts_act(R / spec, float(rfts)))
        continue
    spec, _, iqls = spec.partition("@iqls")
    if iqls:
        run(f"{spec}@iqls{iqls}", "iqls", iqls_act(R / spec, float(iqls)))
        continue
    spec, _, qgs = spec.partition("@qgs")
    name, _, ck = spec.partition(":")
    d = R / name
    if qgs:
        run(f"{name}@qgs{qgs}", "qgs", qgs_act(d, float(qgs)))
        continue
    if "_rma_" in name:  # baseline A6 (train_rma.py): residual actor + adaptation module phi(history)
        from train_rma import RMA

        rk = torch.load(d / (ck or "last.pt"), weights_only=False)
        args = Namespace(**rk["args"])
        base, _ = PolicyAgent.load(args.sft)
        base.policy.eval()
        m = RMA(base, base.norms["priv"]["lo"].shape[0], args)
        m.actor.load_state_dict(rk["actor"])
        m.phi.load_state_dict(rk["phi"])
        rma_act = m.act_fn(adapt=True, deterministic=True)
        run(name, "det", lambda raw, t: rma_act(raw, t)[0])
        continue
    if "_residual" in name or "_dsrl" in name:
        res_ck = torch.load(d / (ck or "last.pt"), weights_only=False)
        args = Namespace(**res_ck["args"])
        base, _ = PolicyAgent.load(args.sft)
        base.policy.eval()
        if getattr(args, "residual_obs", "feat") == "objpose":  # A7: object poses from beta's pose estimator
            from bl_vla_residual import ObjPoseResidual

            m = ObjPoseResidual(base, base.norms["priv"]["lo"].shape[0], args).bind(rollout.env.unwrapped, "beta")
        else:  # residual / DSRL; C3 (VLaRL) runs here too: its mapper is dropped at deployment
            m = (Residual if "_residual" in name else DSRL)(base, base.norms["priv"]["lo"].shape[0], args)
        m.actor.load_state_dict(res_ck["actor"])
        run(name, "det", lambda raw, t: m.act_fn(deterministic=True)(raw, t)[0])
        continue
    if ck == "" and not (d / "last.pt").exists():  # SFT runs and iterative methods: the latest numbered checkpoint
        ck = max(d.glob("ckpt_*.pt"), key=lambda p: int("".join(filter(str.isdigit, p.stem)))).name
    agent, _ = PolicyAgent.load(d / (ck or "last.pt"))
    agent.policy.eval()
    for mode in a.modes:
        run(f"{name}:{ck or 'last.pt'}", mode, flow_act(agent, mode == "zero"))
