"""examples/baselines/diffusion_policy/train.py with the <Task>Daily-v1 envs registered (also in its forkserver
eval workers). Takes the same flags as train.py; runs/ is written under rl_runs/."""
import multiprocessing as mp
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DP = HERE.parent / "examples/baselines/diffusion_policy"
sys.path[:0] = [str(HERE), str(DP)]
os.environ["PYTHONPATH"] = f"{HERE}:{DP}:{os.environ.get('PYTHONPATH', '')}"
mp.set_forkserver_preload(["daily_envs"])
import daily_envs  # noqa: E402,F401

os.chdir(HERE / "rl_runs")
sys.argv[0] = str(DP / "train.py")
runpy.run_path(str(DP / "train.py"), run_name="__main__")
