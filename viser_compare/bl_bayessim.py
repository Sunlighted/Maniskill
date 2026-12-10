"""Baseline B2: BayesSim (Ramos, Possas & Fox, RSS 2019): a likelihood-free posterior over ALL of xi_all from summary
statistics of the real data, with one conditional density estimator (mixture density network, MDN) for every gap
axis, then domain randomization over that posterior and our stage-2 training.

  1. simulate (per task, cell independent): S datasets, each = 10 episodes of beta (the same human-like oracle with the
     same noisy perception as the real data, collect_real.py) under one xi ~ prior (dr.PRIOR + parametric visual
     prior, bl_common.xi_space); its frame-0 images are rendered under xi's visual parameters
  2. summary statistics of a 10-episode dataset (stats()): commanded-vs-realized TCP motion cross-correlation at lags
     0..5 and the motion gain (T_c; BayesSim's cross-correlation statistics), episode length / success / retries,
     initial object offsets from the nominal spawn centre (rho_0), object displacements start -> end (T_p),
     task success margin of successes and failures (R), PCA of the mean frame-0 SFT-encoder image features (Z)
  3. MDN q(xi | stats) trained on the S simulated (xi, stats) pairs (uniform prior: q is the posterior)
  4. per cell: posterior at the real data's statistics -> factorized p(xi) (marginal histograms on the prior grids)
Train: train_ours.py <Task> <cell> --calib-dir rl_runs/ours/calib_bayessim --prefix bayessim   (uncertainty penalty
under the BayesSim posterior, as ours)

Usage: bl_bayessim.py <Task> [cells ...] [--sets 1000]   (steps 1-3 cached in rl_runs/ours/bayessim/)
Output: rl_runs/ours/calib_bayessim/<Task>_<cell>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import bl_common as bl  # noqa: E402
import dr  # noqa: E402
import human_oracle as ho  # noqa: E402

CACHE = ROOT / "rl_runs" / "ours" / "bayessim"
OUT = ROOT / "rl_runs" / "ours" / "calib_bayessim"
EPISODES, N_IMG, LAGS, PCA_DIM = 10, 5, 6, 8
SIM_SEED = 8 * 10 ** 7
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


# ---------------------------------------------------------------------------------------------------------------------
def simulate_beta(task, xi, seed):
    """beta (noisy perception, as collect_real.py) for one episode per env under per-env xi {name: (N,) array} of
    dr.PRIOR's parameters: episode dicts in the real data's format."""
    from collect_real import NoisySnapshot, Perception

    N = len(next(iter(xi.values())))
    env = dr.make_dr_env(task, N, {k: np.asarray(v, dtype=np.float64) for k, v in xi.items()}, seed=seed,
                         obs_mode="state")
    u, objects = env.unwrapped, ho.OBJECTS[task]
    seeds = list(range(seed, seed + N))
    env.reset(seed=seeds)
    hook = u.dr_control
    hook.reset(env, seeds)
    rng = np.random.default_rng([seed, 3])
    perc = Perception(objects, N, rng)
    oracles = [ho.HumanOracle(u, task, i, np.random.default_rng([seeds[i], 7])) for i in range(N)]
    robot = lambda: (u.agent.robot.get_qpos().cpu().numpy(), u.agent.tcp.pose.raw_pose.cpu().numpy())
    perceived = lambda: {n: np.concatenate(perc(n, getattr(u, n).pose.p.cpu().numpy(),
                                                getattr(u, n).pose.q.cpu().numpy()), -1) for n in objects}
    goal = u.goal_site.pose.p.cpu().numpy() if hasattr(u, "goal_site") else None
    base = u.agent.robot.get_links()[0].pose.p[:, :2].cpu().numpy()
    rec, acts, start = [robot()], [], perceived()
    end = {n: np.zeros((N, 7)) for n in objects}
    first = np.full(N, -1)
    for t in range(ho.MAX_STEPS[task]):
        snap = NoisySnapshot(u, objects, perc)
        P, Q, G = zip(*(o.act(snap, t) for o in oracles))
        a = ho.track(u, P, Q, G)
        acts.append(a.cpu().numpy())
        _, _, _, _, info = env.step(hook(t, a)[0])
        rec.append(robot())
        s = info["success"].cpu().numpy().astype(bool)
        new = (first < 0) & s
        first[new] = t
        if new.any():
            pe = perceived()
            for n in objects:
                end[n][new] = pe[n][new]
        if (first >= 0).all():
            break
    pe = perceived()
    for n in objects:
        end[n][first < 0] = pe[n][first < 0]
    env.close()
    out = []
    for i in range(N):
        T = first[i] + 1 if first[i] >= 0 else len(acts)
        out.append(dict(success=bool(first[i] >= 0), T=int(T), qpos0=rec[0][0][i],
                        tcp_pose=np.stack([r[1][i] for r in rec[:T + 1]]),
                        actions=np.stack([x[i] for x in acts[:T]]).astype(np.float32),
                        obj_start={n: start[n][i] for n in objects}, obj_end={n: end[n][i] for n in objects},
                        goal=None if goal is None else goal[i], base=base[i], retries=oracles[i].retries))
    return out


def margin_stat(task, e):
    if task == "PickCube-v1":
        return float(np.linalg.norm(e["obj_end"]["cube"][:3] - e["goal"]))
    if task == "StackCube-v1":
        return float(np.linalg.norm(e["obj_end"]["cubeA"][:2] - e["obj_end"]["cubeB"][:2]))
    d0 = np.linalg.norm(e["obj_start"]["cube"][:2] - e["base"])
    return float((d0 - np.linalg.norm(e["obj_end"]["cube"][:2] - e["base"])) / max(d0 - 0.6, 1e-3))


def stats(task, eps, centre):
    """Summary statistics (without the image part) of one dataset of episodes."""
    objects = ho.OBJECTS[task]
    cc, gain = [], []
    for e in eps:
        dc = e["actions"][:, :3] * ho.POS_SCALE
        dt = np.diff(e["tcp_pose"][:, :3], axis=0)
        T = len(dc)
        row = []
        for k in range(LAGS):
            x, y = dc[:T - k], dt[k:T]
            row.append((x * y).sum() / np.sqrt((x ** 2).sum() * (y ** 2).sum() + 1e-12))
        cc.append(row)
        k = int(np.argmax(row))
        gain.append((dc[:T - k] * dt[k:T]).sum() / ((dc[:T - k] ** 2).sum() + 1e-12))
    s = list(np.mean(cc, 0)) + [np.mean(gain)]
    L = np.array([e["T"] for e in eps]) / ho.MAX_STEPS[task]
    s += [L.mean(), L.std(), np.mean([e["success"] for e in eps]), np.mean([e["retries"] for e in eps])]
    for j, n in enumerate(objects):
        r0 = np.array([np.linalg.norm(e["obj_start"][n][:2] - centre[2 * j:2 * j + 2]) for e in eps])
        dxy = np.array([np.linalg.norm(e["obj_end"][n][:2] - e["obj_start"][n][:2]) for e in eps])
        dz = np.array([e["obj_end"][n][2] - e["obj_start"][n][2] for e in eps])
        s += [r0.mean(), r0.std(), dxy.mean(), dxy.std(), dz.mean()]
    m = np.array([margin_stat(task, e) for e in eps])
    ok = np.array([e["success"] for e in eps])
    s += [m[ok].mean() if ok.any() else 0.0, m[~ok].mean() if (~ok).any() else 0.0]
    return np.array(s, dtype=np.float64)


def simulate(task, sets, batch_envs=500, seed=0):
    """S simulated datasets: unit-cube xi (S, d), statistics (S, k), mean frame-0 image features (S, F)."""
    space = bl.xi_space()
    rng = np.random.default_rng([seed, 21])
    X = rng.uniform(size=(sets, len(space)))
    xi = bl.from_unit(space, X)
    centre = bl.RhoLik(task, [dict(obj_start={n: np.zeros(7) for n in ho.OBJECTS[task]})]).c
    enc = bl.Encoder(task)
    per = batch_envs // EPISODES
    S, F = [], []
    for b0 in range(0, sets, per):
        idx = np.arange(b0, min(b0 + per, sets))
        env_xi = {k: np.repeat(xi[k][idx], EPISODES) for k in dr.PRIOR}
        eps = simulate_beta(task, env_xi, SIM_SEED + seed * 10 ** 6 + b0 * EPISODES)
        groups = [eps[i * EPISODES:(i + 1) * EPISODES] for i in range(len(idx))]
        S += [stats(task, g, centre) for g in groups]
        states = [e for g in groups for e in g[:N_IMG]]
        vis = {k: np.repeat(xi[k][idx], N_IMG) for k in dr.VIS_PARAMS}
        base, hand = bl.render_states(task, states, vis, seed=b0)
        f = enc(base, hand).reshape(len(idx), N_IMG, -1).mean(1)
        F.append(f)
        log(f"simulated {idx[-1] + 1}/{sets} datasets")
    return dict(X=X, S=np.stack(S), F=np.concatenate(F), centre=centre, names=list(space))


# ---------------------------------------------------------------------------------------------------------------------
class MDN(nn.Module):
    def __init__(self, din, dout, K=6, width=256):
        super().__init__()
        self.K, self.d = K, dout
        self.net = nn.Sequential(nn.Linear(din, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                                 nn.Linear(width, K * (1 + 2 * dout)))

    def forward(self, s):
        h = self.net(s)
        logit, mu, log_sd = h[:, :self.K], h[:, self.K:self.K * (1 + self.d)], h[:, self.K * (1 + self.d):]
        return (logit.log_softmax(-1), mu.view(-1, self.K, self.d),
                log_sd.view(-1, self.K, self.d).clamp(-7, 2))

    def nll(self, s, x):
        lw, mu, ls = self(s)
        lp = (-0.5 * ((x[:, None] - mu) / ls.exp()) ** 2 - ls - 0.5 * np.log(2 * np.pi)).sum(-1)
        return -(lw + lp).logsumexp(-1).mean()

    @torch.no_grad()
    def sample(self, s, n, gen):
        lw, mu, ls = self(s)
        k = torch.multinomial(lw[0].exp(), n, replacement=True, generator=gen)
        eps = torch.randn(n, self.d, generator=gen, device=s.device)
        return mu[0, k] + ls[0, k].exp() * eps


def features_in(sim, pca=None):
    """Statistics + PCA of the image features -> MDN input (before standardization)."""
    F = sim["F"]
    if pca is None:
        m = F.mean(0)
        _, _, Vt = np.linalg.svd(F - m, full_matrices=False)
        pca = dict(mean=m, V=Vt[:PCA_DIM])
    return pca


def mdn_input(S, F, pca):
    Z = (F - pca["mean"]) @ pca["V"].T
    return np.concatenate([S, Z, np.linalg.norm(F, axis=1, keepdims=True)], 1)


def fit(sim, steps=6000, seed=0):
    torch.manual_seed(seed)
    pca = features_in(sim)
    Xin = mdn_input(sim["S"], sim["F"], pca)
    mu, sd = Xin.mean(0), Xin.std(0) + 1e-6
    s = torch.as_tensor((Xin - mu) / sd, dtype=torch.float32, device="cuda")
    x = torch.as_tensor(sim["X"], dtype=torch.float32, device="cuda")
    n = len(s)
    perm = torch.randperm(n, device="cuda")
    va, tr = perm[:n // 10], perm[n // 10:]
    m = MDN(s.shape[1], x.shape[1]).cuda()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
    best, state = np.inf, None
    for k in range(steps):
        i = tr[torch.randint(len(tr), (256,), device="cuda")]
        loss = m.nll(s[i], x[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if k % 200 == 0:
            with torch.no_grad():
                v = m.nll(s[va], x[va]).item()
            if v < best:
                best, state = v, {kk: vv.clone() for kk, vv in m.state_dict().items()}
    m.load_state_dict(state)
    log(f"MDN: {n} datasets, held-out nll {best:.3f} (uniform prior: 0)")
    return dict(state=state, din=s.shape[1], dout=x.shape[1], mu=mu, sd=sd, pca=pca, val_nll=best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cells", nargs="*", default=[])
    ap.add_argument("--sets", type=int, default=1000, help="simulated datasets (10 episodes each)")
    ap.add_argument("--batch-envs", type=int, default=500)
    ap.add_argument("--samples", type=int, default=20000, help="posterior samples per cell")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task = f"{a.task}-v1"
    CACHE.mkdir(parents=True, exist_ok=True)
    simp, mdnp = CACHE / f"{a.task}_sims{a.sets}_s{a.seed}.pt", CACHE / f"{a.task}_mdn{a.sets}_s{a.seed}.pt"
    if simp.exists():
        sim = torch.load(simp, weights_only=False)
    else:
        sim = simulate(task, a.sets, a.batch_envs, a.seed)
        torch.save(sim, simp)
    if mdnp.exists():
        fitted = torch.load(mdnp, weights_only=False)
    else:
        fitted = fit(sim, seed=a.seed)
        torch.save(fitted, mdnp)
    m = MDN(fitted["din"], fitted["dout"]).cuda()
    m.load_state_dict(fitted["state"])
    m.eval()
    space = bl.xi_space(sim["names"])
    enc = bl.Encoder(task)
    OUT.mkdir(parents=True, exist_ok=True)
    for cell in a.cells:
        eps, img_eps = bl.load_real(task, cell)
        assert img_eps is not None, f"run collect_real.py {a.task} {cell} --images first"
        S = stats(task, eps, sim["centre"])[None]
        F = bl.real_features(enc, img_eps[:N_IMG]).mean(0, keepdims=True)
        s = torch.as_tensor((mdn_input(S, F, fitted["pca"]) - fitted["mu"]) / fitted["sd"], dtype=torch.float32,
                            device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(a.seed)
        X = m.sample(s, a.samples, gen).clamp(0, 1).cpu().numpy()
        samples = bl.from_unit(space, X)
        spec = bl.marginal_spec(space, samples)
        post_mean = {k: float(np.mean(v)) for k, v in samples.items()}
        tag = f"{a.task}_{cell.replace(':', '')}"
        json.dump(dict(task=task, cell=cell, spec=dr.spec_to_dict(spec),
                       diag=dict(method="B2 BayesSim (MDN over xi_all)", posterior_mean=post_mean,
                                 sets=a.sets, val_nll=fitted["val_nll"], stats=S[0].tolist())),
                  open(OUT / f"{tag}.json", "w"), indent=1)
        log(f"{tag}: posterior mean " + " ".join(f"{k}={post_mean[k]:.3g}" for k in dr.PRIOR))


if __name__ == "__main__":
    main()
