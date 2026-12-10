"""Reference D2 ("ours with the true xi"): the calibration json our stage 2 would get from a perfect calibration.

Every parameter is a point mass at the cell's true value (the nominal value for the parameters the cell does not
perturb), except rho_0, which gets our coverage rule applied to the true scale s (uniform over [min(1, s),
max(1, 1.1 s)], calibrate.calib_rho). The visual cells (A, Z1 ... G+) have the nominal physics: one json for A.
Train with train_ours.py <Task> <cell> --calib-dir rl_runs/ours/calib_true --prefix true --lambda-u 0
(a point-mass p(xi) has no dynamics uncertainty).

Usage: make_true_calib.py [--tasks PickCube StackCube PullCubeTool]
Output: rl_runs/ours/calib_true/<Task>_<cell>.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import dr  # noqa: E402
import gaps  # noqa: E402

OUT = ROOT / "rl_runs" / "ours" / "calib_true"
CELLS = ("A rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 tol:1.5 "
         "tol:2.5").split()


def true_spec(cell):
    kind, v = gaps.parse(None if cell == "A" else cell)
    spec = {k: float(dr.NOMINAL[k]) for k in dr.NOMINAL}
    if kind == "rho":
        grid = dr.PRIOR["rho"].points
        lo, hi = min(1.0, v), max(1.0, 1.1 * v)
        spec["rho"] = dr.Dist(grid, ((grid >= lo - 1e-9) & (grid <= hi + 1e-9)).astype(float))
    elif kind is not None:
        spec[kind] = float(v)
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["PickCube", "StackCube", "PullCubeTool"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for t in a.tasks:
        for c in CELLS:
            spec = true_spec(c)
            path = OUT / f"{t}_{c.replace(':', '')}.json"
            json.dump(dict(task=f"{t}-v1", cell=c, spec=dr.spec_to_dict(spec),
                           diag=dict(source="true xi (reference D2)",
                                     map={k: (float(v) if not isinstance(v, dr.Dist) else float(np.max(v.points)))
                                          for k, v in spec.items()})),
                      open(path, "w"), indent=1)
    print(f"wrote {len(a.tasks) * len(CELLS)} files to {OUT}")


if __name__ == "__main__":
    main()
