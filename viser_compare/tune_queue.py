"""Memory-aware job queue for hyperparameter sweeps (sweep_methods.sh job syntax, one job per line in a file).

A job is started when fewer than --max-jobs of ours run, fewer than --per-gpu run on the least-loaded GPU, and the
machine has more than --min-free-gb of available RAM; lines can be appended to the file while the queue runs.
Our training processes started outside the queue count too. Jobs whose log already exists are skipped. Usage: tune_queue.py jobs.txt [--gpus 0 2] [--max-jobs 4]
"""
import argparse
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).parent
D = dict(PickCube=50, StackCube=200, PullCubeTool=50)
ap = argparse.ArgumentParser()
ap.add_argument("jobs")
ap.add_argument("--gpus", nargs="+", default=["0", "2"])
ap.add_argument("--max-jobs", type=int, default=4)
ap.add_argument("--per-gpu", type=int, default=2)
ap.add_argument("--min-free-gb", type=float, default=60)
ap.add_argument("--max-heavy", type=int, default=1, help="concurrent image-pool (train_iter.py) jobs; they grow to ~60 GB")
a = ap.parse_args()


def avail_gb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1e6


def our_jobs():
    """(GPU, script) of all our running training processes (also those started outside this queue)."""
    gpus = []
    for pid in os.listdir("/proc"):
        try:
            args = open(f"/proc/{pid}/cmdline").read().split("\0")
            if len(args) > 1 and args[0].endswith("python") and args[1].startswith("train_") and "--name" in args:
                env = dict(e.split("=", 1) for e in open(f"/proc/{pid}/environ").read().split("\0") if "=" in e)
                gpus.append((env.get("CUDA_VISIBLE_DEVICES", "?"), args[1]))
        except (OSError, IndexError):
            pass
    return gpus


def command(job):
    t, m, tag, extra = (job.split(":", 3) + ["", ""])[:4]
    sft = f"rl_runs/fp/{t}_bc_d{D[t]}_h0_s0/ckpt_50000.pt"
    name = f"{t}_{m}{'_' + tag if tag else ''}_d{D[t]}_h0_s0"
    if m in ("rft", "succ", "recap", "dagger"):
        cmd = ["train_iter.py", f"{t}-v1", "--method", m, "--sft", sft]
    elif m in ("dsrl", "residual"):
        cmd = ["train_rl.py", f"{t}-v1", "--method", m, "--sft", sft]
    else:
        cmd = [f"train_{m}.py", f"{t}-v1", "--sft", sft]
    return name, cmd + (extra.split(",") if extra else []) + ["--name", name]


running, started = {}, set()
while True:
    jobs = [j.strip() for j in open(a.jobs) if j.strip() and not j.startswith("#")]
    for name, (p, g) in list(running.items()):
        if p.poll() is not None:
            print(time.strftime("%H:%M"), "done", name, p.returncode, flush=True)
            del running[name]
    todo = []
    for j in jobs:
        name, cmd = command(j)
        if name not in started and not (ROOT / "rl_runs/fp/logs" / f"{name}.log").exists():
            todo.append((name, cmd))
    ours = our_jobs()
    load = {g: sum(gg == g for gg, _ in ours) for g in a.gpus}
    heavy = sum(sc == "train_iter.py" for _, sc in ours)
    todo = [(n, c) for n, c in todo if c[0] != "train_iter.py" or heavy < a.max_heavy]
    g = min(a.gpus, key=load.get)
    if todo and len(ours) < a.max_jobs and load[g] < a.per_gpu and avail_gb() > a.min_free_gb:
        name, cmd = todo[0]
        log = open(ROOT / "rl_runs/fp/logs" / f"{name}.log", "w")
        p = subprocess.Popen(["conda", "run", "--no-capture-output", "-n", "maniskill", "python", *cmd], cwd=ROOT,
                             stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": g})
        running[name] = (p, g)
        started.add(name)
        print(time.strftime("%H:%M"), "start", name, "gpu", g, f"avail {avail_gb():.0f} GB", flush=True)
        time.sleep(180)  # let the new job allocate its memory before judging the next one
        continue
    if not todo and not running:
        break
    time.sleep(60)
