"""Run the transfer-gap evaluation (gap_eval.sh's grid) as many small unified_eval.py jobs over several shared GPUs.

One job = one task x one gap setting x one checkpoint, so jobs of every length interleave. A job starts on the GPU of
--gpus (in priority order) that has the most free memory, when that is above --need-gb and the GPU runs fewer than
--max-per-gpu of our jobs; after a launch the GPU is skipped for --settle seconds so its memory use shows up.
Jobs that already have a log (finished or still running) are skipped on restart; delete a log to rerun it.
--methods restricts the grid; a job whose training has not finished yet (FINAL: the run's last file) waits for it.
Logs: rl_runs/fp/logs/gap/<job>.log.
Usage: python gap_runner.py --gpus 5 1 3 4 [--episodes 50] [--z first|last|skip]
Baselines (BASELINES.md / BASELINES_RUN.md): --methods distilldr_n1000 dr_residual_prior spidr_residual_prior rma
  ocres_residual_nominal sysid bayessim asid dropo cotrain rlco vlarl true; ablations: ours_noprio ours_noident ours_nou ours_nokl ours_s2only
  distillours_n1000 (stage 1 only).
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
LOGS = ROOT / "rl_runs" / "fp" / "logs" / "gap"
GAPS = {"PickCube": "rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 "
                    "tol:1.5 tol:2.5",
        "StackCube": "rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 "
                     "tol:1.5 tol:2.5",
        "PullCubeTool": "rho:1.5 rho:2 friction:0.5 friction:0.25 mass:2 mass:5 delay:2 delay:4 gain:0.7 gain:1.5 "
                        "tol:1.5 tol:2.5"}
DEMOS = {"PickCube": 50, "StackCube": 200, "PullCubeTool": 50}
RT = ["G"]  # ray-traced Z jobs (slow); G+ left out while every method already fails in G
QGS = 0.2  # Q-guided steering: frozen SFT + the QF3 run's privileged critic at test time (unified_eval "@qgs")
# IQL steering (V-GPS-style): frozen SFT steered by the deployable visual IQL critic of train_qpilots.py (oracle-takeover
# + SFT data, 2 rounds); coeff per task = the best on the 100-episode eval of that run
IQLS = {"PickCube": 0.2, "StackCube": 0.2, "PullCubeTool": 0.05}
# RFT + Q steering (train_rft_steer.py): the RFT policy steered by its visual critic, coeff = the training one
RFTS = {"PickCube": 0.05, "StackCube": 0.1, "PullCubeTool": 0.05}  # best deployed (train = deploy coeff), 100-episode eval
# distill_n1000: offline distillation, the SFT policy fine-tuned on 1000 oracle demos (train_bc.py --init);
# distillclean: on 1000 retry-free oracle demos (--clean); distillmp: on 1000 motion-planner demos (--demo-root demos_mp)
COTRAIN_STEPS = 30000  # baseline C1's co-training steps (BASELINES_RUN.md)
FINAL = {"distill_n1000": "ckpt_120000.pt", "distillclean_n1000": "ckpt_120000.pt", "distillmp_n1000": "ckpt_120000.pt",
         "rfts": "critics_round5.pt",  # written when training is done
         # baselines (BASELINES.md), one policy per task
         "distilldr_n1000": "ckpt_120000.pt", "distillours_n1000": "ckpt_120000.pt", "dr_residual_prior": "done",
         "spidr_residual_prior": "done", "rma": "done", "ocres_residual_nominal": "done",
         # one policy per cell
         "ours": "done", "true": "done", "sysid": "done", "bayessim": "done", "asid": "done",
         "cotrain": f"ckpt_{COTRAIN_STEPS}.pt", "rlco": "done", "dropo": "done", "vlarl": "done",
         "ours_noprio": "done", "ours_noident": "done", "ours_nou": "done", "ours_nokl": "done", "ours_s2only": "done"}
VISUAL = ("A", "Z1", "Z2", "Z3", "G", "G+")
# per-cell methods whose visual cells reuse the A cell's policy (nominal physics, no estimate of Z: ours covers Z by
# visual DR, D2 / ASID / E-DROPO (T only) / the ablations have the same A-cell data); the others estimate or use the Z
# cell's own images
SHARE_A = ("ours", "true", "asid", "dropo", "ours_noprio", "ours_noident", "ours_nou", "ours_nokl", "ours_s2only")
PER_CELL = SHARE_A + ("sysid", "bayessim", "cotrain", "rlco", "vlarl")


def cell_run(m, t, g):
    """Run of a per-cell method (trained on / calibrated from that cell's real data) for evaluation setting g."""
    c, D = g.replace(":", ""), DEMOS[t]
    if m in SHARE_A:
        return f"{t}_{m}_residual_{'A' if g in VISUAL else c}_d{D}_h0_s0"
    if m in ("sysid", "bayessim", "vlarl"):
        return f"{t}_{m}_residual_{c}_d{D}_h0_s0"
    if m == "cotrain":
        return f"{t}_cotrain_{c}_d{D}_h0_s0:ckpt_{COTRAIN_STEPS}.pt"
    return f"{t}_rlco_{c}_d{D}_h0_s0"


def ours_run(t, g):
    return cell_run("ours", t, g)
METHODS = ["bc", "distill_n1000", "distillclean_n1000", "distillmp_n1000", "dagger_r12", "fpo_l05n06", "qf3_lb003",
           "residual_rs02en15", "iqls", "rfts", "qgs"]


def jobs(episodes, z_order="first", methods=METHODS):
    out = []
    for z in {"first": (True, False), "last": (False, True), "skip": (False,)}[z_order]:
        for t in GAPS:
            for m in methods:
                run = (None if m in PER_CELL else f"{t}_qf3_lb003_d{DEMOS[t]}_h0_s0@qgs{QGS}" if m == "qgs" else
                       f"{t}_qpilots_iqlvgps_d{DEMOS[t]}_h0_s0@iqls{IQLS[t]}" if m == "iqls" else
                       f"{t}_rftsteer_c{RFTS[t]:g}_d{DEMOS[t]}_h0_s0@rfts{RFTS[t]:g}" if m == "rfts" else
                       f"{t}_{m}_d{DEMOS[t]}_h0_s0" + (":ckpt_50000.pt" if m == "bc" else ""))
                base = [sys.executable, "diag/unified_eval.py", t, run or "", "--episodes", str(episodes), "--modes", "ode"]
                # A: the nominal sim on the same episodes (paired baseline of the transfer gap)
                for g in (RT if z else ["A", "Z1", "Z2", "Z3"] + GAPS[t].split()):
                    arg = ["--variant", g] if z or g in ("A", "Z1", "Z2", "Z3") else ["--gap", g]
                    r = cell_run(m, t, g) if m in PER_CELL else run
                    cmd = base[:3] + [r] + base[4:] + arg if m in PER_CELL else base + arg
                    done = ROOT / "rl_runs" / "fp" / r.split("@")[0].split(":")[0] / FINAL[m] if m in FINAL else None
                    out.append((f"{t}_{m}_{g.replace(':', '')}", cmd, done))
    return out


def free_mb():
    q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout
    return {r.split(",")[0].strip(): int(r.split(",")[1]) - int(r.split(",")[2]) for r in q.strip().splitlines()}


def started(name):
    return (LOGS / f"{name}.log").exists()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", nargs="+", default=["5", "1", "3", "4"])
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--need-gb", type=float, default=4.0)
    ap.add_argument("--max-per-gpu", type=int, default=4)
    ap.add_argument("--z", default="first", choices=["first", "last", "skip"], help="when to run the G / G+ jobs")
    ap.add_argument("--settle", type=int, default=90)
    ap.add_argument("--methods", nargs="+", default=METHODS)
    a = ap.parse_args()
    LOGS.mkdir(parents=True, exist_ok=True)
    todo = [j for j in jobs(a.episodes, a.z, a.methods) if not started(j[0])]
    print(f"{len(todo)} jobs to run", flush=True)
    running, last = {}, {}
    while todo or running:
        for name, (p, g) in list(running.items()):
            if p.poll() is not None:
                print(f"{time.strftime('%H:%M')} done {name} gpu {g} rc {p.returncode}", flush=True)
                del running[name]
        free = free_mb()
        nxt = next((j for j in todo if j[2] is None or j[2].exists()), None)  # trained runs only
        need = a.need_gb * (2 if nxt and nxt[0].endswith(("_G", "_G+")) else 1)  # ray tracing: ~6 GB steady, more at start
        ok = [g for g in a.gpus if free.get(g, 0) > need * 1024 and time.time() - last.get(g, 0) > a.settle
              and sum(gg == g for _, gg in running.values()) < a.max_per_gpu]
        if nxt and ok:
            g = ok[0]  # priority order of --gpus
            todo.remove(nxt)
            name, cmd, _ = nxt
            log = open(LOGS / f"{name}.log", "w")
            running[name] = (subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                              env={**__import__("os").environ, "CUDA_VISIBLE_DEVICES": g}), g)
            last[g] = time.time()
            print(f"{time.strftime('%H:%M')} start {name} gpu {g} free {free[g] / 1024:.1f} GB "
                  f"({len(todo)} left, {len(running)} running)", flush=True)
        time.sleep(10)


if __name__ == "__main__":
    sys.exit(main())
