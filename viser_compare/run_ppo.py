"""examples/baselines/ppo/ppo.py with the <Task>Daily-v1 envs registered. Takes the same flags as ppo.py."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import daily_envs  # noqa: E402,F401

PPO = Path(__file__).resolve().parents[1] / "examples/baselines/ppo/ppo.py"
sys.argv[0] = str(PPO)
runpy.run_path(str(PPO), run_name="__main__")
