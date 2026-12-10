"""Baseline B1: point system identification of xi_all (black-box sim calibration in the style of Chebotar et al.
2019 / SimOpt's objective, without its iterative real rollouts): ONE estimator (CMA-ES on one discrepancy) for every
gap axis, no priority, no identifiability test, no posterior.

  minimize over xi_all (bl_common.xi_space: T_p, T_c, rho_0, R and the parametric visual parameters, unit cube)
     L(xi) = L_replay(T_p, T_c) + L_rho(rho) + L_R(tol) + L_img(vis)
  L_replay  mean multiple-shooting TCP mse + mean squared final object-pose error of the real commanded actions
            (calibrate.replay, the same replay our calibration scores)
  L_rho     -log-likelihood of the perceived initial positions (calibrate's KDE) / episode
  L_R       -log P(success labels | perceived final poses, tol) / episode
  L_img     mean squared distance of frozen SFT-encoder features, real frame-0 images vs sim renders of the same
            (perceived) initial states under the candidate visual parameters (dr.py parametric visual DR)
  Every term is divided by its median over the first generation (equal weight).
The result is a point mass for every parameter (a single simulator, no DR); training is our stage 2 on it:
  train_ours.py <Task> <cell> --calib-dir rl_runs/ours/calib_sysid --prefix sysid --lambda-u 0

Usage: bl_sysid.py <Task> <cell> [--gens 30] [--pop 16]   needs rl_runs/ours/real/<Task>_<cell>{.pkl,.images.pkl}
       (Z cells: the A cell's .pkl and the Z cell's .images.pkl; collect_real.py [--images])
Output: rl_runs/ours/calib_sysid/<Task>_<cell>.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import bl_common as bl  # noqa: E402
import calibrate  # noqa: E402
import dr  # noqa: E402

OUT = ROOT / "rl_runs" / "ours" / "calib_sysid"
log = lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("cell")
    ap.add_argument("--gens", type=int, default=30)
    ap.add_argument("--pop", type=int, default=16)
    ap.add_argument("--sigma", type=float, default=0.25)
    ap.add_argument("--particles", type=int, default=calibrate.PARTICLES)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    task, tag = f"{a.task}-v1", f"{a.task}_{a.cell.replace(':', '')}"
    eps, img_eps = bl.load_real(task, a.cell)
    assert img_eps is not None, f"run collect_real.py {a.task} {a.cell} --images first"
    space = bl.xi_space()
    rho_lik = bl.RhoLik(task, eps)
    enc = bl.Encoder(task)
    f_real = bl.real_features(enc, img_eps)
    E = len(eps)

    def terms(X):
        xi = bl.from_unit(space, X)
        C = len(X)
        cands = [{k: float(xi[k][c]) for k in bl.DYN} for c in range(C)]
        r = calibrate.replay(task, eps, cands, particles=a.particles, seed=a.seed)
        rep = np.stack([r["tcp_mse"].mean((1, 2)), (r["obj_err"] ** 2).mean((1, 2))], 1)
        base, hand = bl.render_initial(task, img_eps, {k: xi[k] for k in dr.VIS_PARAMS}, seed=a.seed)
        f = enc(base.reshape(-1, *base.shape[2:]), hand.reshape(-1, *hand.shape[2:])).reshape(C, len(img_eps), -1)
        img = ((f - f_real[None]) ** 2).sum(-1).mean(1)
        return np.stack([rep[:, 0], rep[:, 1], -rho_lik(xi["rho"]) / E, -bl.tol_loglik(task, eps, xi["tol"]) / E,
                         img], 1)  # (C, 5)

    es = bl.CMAES(bl.to_unit(space, bl.nominal_xi()), a.sigma, a.pop, a.seed)
    scale, hist, t0 = None, [], time.time()
    for g in range(a.gens):
        X = es.ask()
        T = terms(X)
        if scale is None:
            scale = np.median(T, 0) + 1e-9
        f = (T / scale).sum(1)
        es.tell(X, f)
        best = bl.from_unit(space, es.best[1])
        hist.append(dict(gen=g, best=es.best[0], median=float(np.median(f)), sigma=float(es.sigma)))
        log(f"gen {g}: best {es.best[0]:.3f} median {np.median(f):.3f} sigma {es.sigma:.3f}  "
            + " ".join(f"{k}={float(best[k]):.3g}" for k in list(dr.PRIOR)))
    xi = {k: float(v) for k, v in bl.from_unit(space, es.best[1]).items()}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(task=task, cell=a.cell, spec=dr.spec_to_dict(bl.point_spec(xi)),
                   diag=dict(method="B1 point SysID (CMA-ES over xi_all)", map=xi, history=hist,
                             term_scale=scale.tolist(), minutes=(time.time() - t0) / 60)),
              open(OUT / f"{tag}.json", "w"), indent=1)
    log("wrote", OUT / f"{tag}.json", xi)


if __name__ == "__main__":
    main()
