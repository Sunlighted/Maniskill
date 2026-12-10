"""Print the calibrated training distributions of rl_runs/ours/calib/*.json: per parameter mean and 5-95% range.
Usage: calib_summary.py [glob, default *]"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
import dr  # noqa: E402

for f in sorted((ROOT / "rl_runs/ours/calib").glob((sys.argv[1] if len(sys.argv) > 1 else "*") + ".json")):
    d = json.load(open(f))
    spec, g = dr.spec_from_dict(d["spec"]), d["diag"]
    parts = []
    for k in ("rho", "delay", "gain", "friction", "mass", "restitution", "finger", "tol"):
        v = spec[k]
        cal = ("" if k not in dr.BUILD_PARAMS or k in g.get("identified_Tp", g["calibrated_Tp"]) else
               "(unid.)" if k in g["calibrated_Tp"] else "(prior)")  # selected by priority but not identifiable
        parts.append(f"{k} {v.mean():.2f} [{v.quantile(0.05):.2f},{v.quantile(0.95):.2f}]{cal}")
    print(f"{d['task'][:-3]:12s} {d['cell']:9s} real SR {g['real_success']:.1f} | " + "  ".join(parts)
          + f" | beta agree cal/nom {g['beta_agreement_calibrated']:.2f}/{g['beta_agreement_nominal']:.2f}")
