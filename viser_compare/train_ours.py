"""Our method, stage 2 (gap-specific simulation training) for one benchmark cell: residual RL on the frozen stage-1
base policy (ours_stage1.sh) in the calibrated simulator (calibrate.py), i.e. per-env xi ~ p(xi) (dr.py, physics /
control / spawn / success tolerance) plus visual DR, objective

    max E_{xi ~ p(xi)} J(pi; M_xi) - lambda_1 E||residual||^2 (KL to the reference = base policy, as residual size)
                                    - lambda_2 E[upsilon(s, a)]  (dynamics uncertainty under p(xi))

upsilon(s, a) = sum_i Var_{xi ~ p(xi)}[f_xi(s, a)_i] over the task objects' positions (cm^2) after one executed chunk,
across K simulators with different contact parameters xi_Tp ~ p(xi) started from the same state (the robot is
observed and controlled; the controller parameters are identified separately), regressed by a small MLP on states
the base policy visits in the calibrated sim (cached per cell). It enters the reward as -lambda_2 * upsilon_hat / q90.

Residual RL = train_rl.py's TD3 residual (privileged critic, deterministic correction of the executed chunk, actor
on frozen features); rollouts release the object before every reset (fp.rollout RELEASE_STEPS); the env is
reconfigured every --reconf-every iterations (new xi and visual draws).
Usage: train_ours.py <Task> <cell> [--lambda-u 0.01] [--res-l2 0.01] [--iters 200]
Run: rl_runs/fp/<Task>_<prefix>_residual_<cell>[_<tag>]_d<D>_h0_s0/last.pt (diag/unified_eval.py loads it as a residual)

The same trainer serves the baselines and ablations that only swap a module (BASELINES.md):
  --calib nominal          the nominal simulator, no DR (A7 / C3: frozen base + sim residual, bl_vla_residual.py)
  --residual-obs objpose   A7 Object-Centric Residual RL: the actor reads noisy object poses + proprio, not images
  --mapper PATH            C3 VLaRL: encoder features mapped toward the cell's real features during training
  --calib prior            p(xi) = the broad prior dr.PRIOR (A4 DR + residual with --base sft --lambda-u 0;
                           A5 SPiDR-style = ours without calibration, stage-1 base, lambda_u > 0); cell name "prior"
  --calib-dir DIR          another calibration (B1 / B2 / B3 from bl_*.py, D2 from make_true_calib.py, ablations)
  --base sft | stage1 | dr | P   base policy: the SFT checkpoint, our stage-1 policy (default), baseline A2's DR policy
                           or a checkpoint path (a base whose encoder never saw visual DR needs --visual none: with
                           visual DR the frozen SFT features are out of distribution and the sparse reward never fires)
  --visual random | none   visual DR (default random; specs with dr.VIS_PARAMS keys get the parametric visual DR)
"""
import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import dr  # noqa: E402
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent  # noqa: E402
from fp.critic import Replay, act_norm_chunk, chunk_transitions  # noqa: E402
from fp.data import Normalizer  # noqa: E402
from fp.nets import ResMLP  # noqa: E402
from fp.rollout import EVAL_SEED, Rollout  # noqa: E402
from human_oracle import OBJECTS  # noqa: E402
from train_rl import COLLECT_SEED, Residual  # noqa: E402

DEMOS = {"PickCube-v1": 50, "StackCube-v1": 200, "PullCubeTool-v1": 50}
UNC_SEED = 6 * 10 ** 7
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


class UncModel(nn.Module):
    """log upsilon(priv_norm(s), normalized executed chunk)."""

    def __init__(self, din):
        super().__init__()
        self.net = ResMLP(din, 1, 256, 2)

    def forward(self, s, a):
        return self.net(torch.cat([s, a], -1))[..., 0]


def tdyn_spec(spec):
    """The contact-dynamics part of p(xi) for upsilon (build-time T_p parameters)."""
    return {k: spec[k] for k in dr.BUILD_PARAMS if k in spec}


def load_calib(task, cell, calib=None, calib_dir=None):
    """(calib dict, spec): 'prior' -> the broad prior; else <calib_dir or rl_runs/ours/calib>/<Task>_<cell>.json or
    an explicit json path."""
    if calib in ("prior", "nominal"):
        spec = dr.prior_spec() if calib == "prior" else {}
        return dict(task=f"{task}-v1", cell=cell, spec=dr.spec_to_dict(spec), diag=dict(source=calib)), spec
    path = Path(calib) if calib else Path(calib_dir or ROOT / "rl_runs" / "ours" / "calib") / f"{task}_{cell.replace(':', '')}.json"
    c = json.load(open(path))
    return c, dr.spec_from_dict(c["spec"])


def base_checkpoint(task, base):
    D = DEMOS[f"{task}-v1"]
    if base in (None, "stage1"):
        return str(ROOT / "rl_runs" / "fp" / f"{task}_distillours_n1000_d{D}_h0_s0" / "ckpt_120000.pt")
    if base == "sft":
        return str(ROOT / "rl_runs" / "fp" / f"{task}_bc_d{D}_h0_s0" / "ckpt_50000.pt")
    if base == "dr":  # baseline A2's policy (DR(prior) demos, visual-DR rendering, distilled into the SFT policy)
        return str(ROOT / "rl_runs" / "fp" / f"{task}_distilldr_n1000_d{D}_h0_s0" / "ckpt_120000.pt")
    return base


def fit_uncertainty(task, spec, base, priv_norm, cache, n_states=1024, K=8, B=128, visual=True):  # noqa: C901
    """Collect (s, a) on the base policy's occupancy in the calibrated sim, label upsilon with K-clone sims, fit."""
    if cache.exists():
        c = torch.load(cache, weights_only=False)
        m = UncModel(c["din"]).cuda()
        m.load_state_dict(c["state"])
        log(f"uncertainty model from {cache} (q90 {c['q90']:.4g})")
        return m.eval().requires_grad_(False), c["q90"]
    env = dr.make_dr_env(task, 50, spec, seed=11, visual=visual)
    u = env.unwrapped
    states, chunks, privs = [], [], []
    act = base.act_fn()

    def rec_act(raw, t):
        a = act(raw, t)
        states.append({k: {kk: vv.clone() for kk, vv in v.items()} for k, v in u.get_state_dict().items()})
        chunks.append(a[:, :EXEC_STEPS].clone())
        privs.append(raw["priv"].float().clone())
        return a

    ro = Rollout(task, 50, env=env, release_before_reset=True)
    while sum(len(c) for c in chunks) < 4 * n_states:
        ro.run(rec_act, 50, seed=UNC_SEED + 50 * len(chunks), exec_steps=EXEC_STEPS)
    env.close()
    rng = np.random.default_rng(0)
    pool = [(i, j) for i in range(len(chunks)) for j in range(len(chunks[i]))]
    pick = [pool[k] for k in rng.choice(len(pool), n_states, replace=False)]
    # K-clone sims: B states x K simulators, every env its own xi ~ p(xi) (dynamics part)
    envk = dr.make_dr_env(task, B * K, tdyn_spec(spec), seed=12, obs_mode="state", calibrate_rho=False)
    uk = envk.unwrapped
    envk.reset(seed=list(range(B * K)))
    hook = uk.dr_control
    X, A, Y = [], [], []
    for b0 in range(0, n_states, B):
        sel = pick[b0:b0 + B]
        keys = {name: set(grp) for name, grp in uk.get_state_dict().items()}
        st = {name: {kk: torch.stack([states[i][name][kk][j] for i, j in sel for _ in range(K)]).to(uk.device)
                     for kk in grp if kk in keys.get(name, ())} for name, grp in states[0].items()}
        uk.set_state_dict(st)
        hook.reset(envk, None)
        a = torch.stack([chunks[i][j] for i, j in sel]).to(uk.device)  # (B, 8, 7)
        for t in range(EXEC_STEPS):
            envk.step(hook(t, a.repeat_interleave(K, 0)[:, t])[0])
        p1 = torch.stack([getattr(uk, n).pose.p for n in OBJECTS[task]], 1) * 100  # (B K, objects, 3) cm
        Y.append(p1.view(len(sel), K, -1).var(1).sum(1).cpu())
        X.append(torch.stack([privs[i][j] for i, j in sel]).cpu())
        A.append(a.reshape(len(sel), -1).cpu())
    envk.close()
    Y = torch.cat(Y)
    X = priv_norm(torch.cat(X).cuda())
    A = act_norm_chunk(base.act_norm, torch.cat(A).cuda())
    m = UncModel(X.shape[1] + A.shape[1]).cuda()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    y = torch.log(Y.cuda() + 1e-6)
    perm = torch.randperm(len(y), device="cuda")
    tr, va = perm[len(y) // 5:], perm[:len(y) // 5]  # 20% held out to report the fit
    for k in range(3000):
        i = tr[torch.randint(len(tr), (256,), device="cuda")]
        loss = F.mse_loss(m(X[i], A[i]), y[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    q90 = float(torch.quantile(Y, 0.9))
    with torch.no_grad():
        full = F.mse_loss(m(X[va], A[va]), y[va]).item()
    log(f"uncertainty: {len(Y)} states, upsilon [cm^2] median {Y.median():.4g} q90 {q90:.4g} max {Y.max():.4g}, "
        f"held-out mse(log) {full:.3f} (target var {y[va].var().item():.3f})")
    torch.save(dict(state=m.state_dict(), din=X.shape[1] + A.shape[1], q90=q90, y=Y), cache)
    return m.eval().requires_grad_(False), q90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cell")
    ap.add_argument("--base", default=None, help="stage1 (default: the task's distillours run) | sft | dr | a checkpoint")
    ap.add_argument("--calib", default=None, help="'prior' | 'nominal' | a calibration json "
                                                  "(default: <calib-dir>/<Task>_<cell>.json)")
    ap.add_argument("--residual-obs", default="feat", choices=["feat", "objpose"],
                    help="residual actor input: frozen SFT features | object poses (A7)")
    ap.add_argument("--mapper", default=None, help="C3: latent mapper (bl_vla_residual.py) used in training only")
    ap.add_argument("--calib-dir", default=None, help="default rl_runs/ours/calib")
    ap.add_argument("--prefix", default="ours", help="method name in the run name")
    ap.add_argument("--visual", default="random", choices=["random", "none"], help="visual DR in training")
    ap.add_argument("--lambda-u", type=float, default=0.01, help="lambda_2: uncertainty penalty per chunk")
    ap.add_argument("--res-l2", type=float, default=0.01, help="lambda_1: residual size penalty (KL to the base)")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--utd", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--res-scale", type=float, default=0.2)
    ap.add_argument("--expl-noise", type=float, default=0.15)
    ap.add_argument("--capacity", type=int, default=500_000)
    ap.add_argument("--envs", type=int, default=50)
    ap.add_argument("--reconf-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=20)
    ap.add_argument("--eval-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--unc-states", type=int, default=2048, help="states labelled for the uncertainty model")
    a = ap.parse_args()
    task, D = f"{a.task}-v1", DEMOS[f"{a.task}-v1"]
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    celltag = a.cell.replace(":", "")
    calib, spec = load_calib(a.task, a.cell, a.calib, a.calib_dir)
    visual = a.visual == "random"
    base_ck = base_checkpoint(a.task, a.base)
    base, _ = PolicyAgent.load(base_ck)
    base.policy.eval().requires_grad_(False)
    priv_norm = Normalizer.from_state_dict(base.norms["priv"])
    name = f"{a.task}_{a.prefix}_residual_{celltag}{'_' + a.tag if a.tag else ''}_d{D}_h0_s0"
    out = ROOT / "rl_runs" / "fp" / name
    out.mkdir(parents=True, exist_ok=True)
    unc_dir = ROOT / "rl_runs" / "ours" / "unc"
    unc_dir.mkdir(parents=True, exist_ok=True)
    key = json.dumps(calib["spec"], sort_keys=True) + ("" if visual else "|novis")  # existing caches: visual DR
    h = hashlib.sha1(key.encode()).hexdigest()[:8]
    cache = unc_dir / f"{a.task}_{celltag}__{Path(base_ck).parent.name}__{h}.pt"  # per cell, base policy and p(xi)
    unc, q90 = (fit_uncertainty(task, spec, base, priv_norm, cache, a.unc_states, visual=visual) if a.lambda_u > 0
                else (None, 1.0))
    a.method, a.sft, a.name = "residual", base_ck, name  # what diag/unified_eval.py needs to rebuild the actor
    env = dr.make_dr_env(task, a.envs, spec, seed=a.seed, visual=visual)
    rollout = Rollout(task, a.envs, env=env, release_before_reset=True)
    priv_dim = base.norms["priv"]["lo"].shape[0]
    if a.residual_obs == "objpose":  # A7
        from bl_vla_residual import ObjPoseResidual

        m = ObjPoseResidual(base, priv_dim, a).bind(env.unwrapped, "train")
    elif a.mapper:  # C3
        from bl_vla_residual import MappedResidual, load_mapper

        m = MappedResidual(base, priv_dim, a, load_mapper(a.mapper))
    else:
        m = Residual(base, priv_dim, a)
    buf = Replay(a.capacity)
    logf = open(out / "eval.csv", "w", newline="")
    w = csv.writer(logf)
    w.writerow(["iter", "env_steps", "success", "collect_success", "q_loss", "penalty", "time"])
    t0, env_steps, stats = time.time(), 0, {}
    for it in range(a.iters + 1):
        if it % a.eval_every == 0:
            if a.residual_obs == "objpose":  # A7 is monitored with beta's pose estimator (deployment)
                m.bind(env.unwrapped, "beta")
            res = rollout.run(m.act_fn(deterministic=True, base_noise=it == 0), a.eval_episodes, seed=EVAL_SEED,
                              exec_steps=EXEC_STEPS)
            if a.residual_obs == "objpose":
                m.bind(env.unwrapped, "train")
            sr = float(res["success"].mean())
            w.writerow([it, env_steps, sr, stats.get("collect_success", ""), stats.get("q_loss", ""),
                        stats.get("penalty", ""), time.time() - t0])
            logf.flush()
            log(f"{name} iter {it} ({env_steps} env steps): calibrated-sim success {sr:.3f}  "
                + "  ".join(f"{k} {v:.4g}" for k, v in stats.items()))
            torch.save(dict(actor=m.actor.state_dict(), q=m.q.state_dict(), args=vars(a), sft=base_ck, iter=it,
                            calib=calib), out / "last.pt")
        if it == a.iters:
            break
        if it and it % a.reconf_every == 0:
            env.reset(seed=it, options=dict(reconfigure=True))  # new xi / visual draws per env
        res = rollout.run(m.act_fn(base_noise=it < a.warmup), a.envs, seed=COLLECT_SEED + it * a.envs + a.seed * 10 ** 6,
                          exec_steps=EXEC_STEPS, record=True, record_images=False)
        env_steps += int(res["length"].sum())
        n, pen = 0, []
        for tr in res["trajs"]:
            c = chunk_transitions(tr)
            ex = torch.as_tensor(tr["extra"], device="cuda")
            inp = act_norm_chunk(base.act_norm, torch.as_tensor(c["act"], device="cuda"))
            priv = priv_norm(torch.as_tensor(c["priv"], device="cuda"))
            reward = torch.as_tensor(c["reward"], device="cuda")
            if unc is not None:
                with torch.no_grad():
                    p = (unc(priv, inp).exp() / q90).clamp(max=3.0)
                reward = reward - a.lambda_u * p
                pen.append(p.mean().item())
            done = torch.as_tensor(c["done"], device="cuda")
            done[-1] = 1.0
            buf.add(priv=priv, next_priv=priv_norm(torch.as_tensor(c["next_priv"], device="cuda")), inp=inp, feat=ex,
                    next_feat=torch.cat([ex[1:], ex[-1:]]), reward=reward, done=done)
            n += len(c["t"])
        stats = dict(collect_success=float(res["success"].mean()))
        if pen:
            stats["penalty"] = float(np.mean(pen))
        if it + 1 < a.warmup:
            continue
        acc = {}
        for _ in range(int(a.utd * n)):
            for k, v in m.update(buf.sample(a.batch)).items():
                acc.setdefault(k, []).append(v)
        stats.update({k: float(np.mean(v)) for k, v in acc.items()})
    (out / "done").write_text(f"{a.iters} iters, {env_steps} env steps, {time.time() - t0:.0f}s\n")


if __name__ == "__main__":
    main()
