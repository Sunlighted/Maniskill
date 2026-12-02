"""examples/baselines/rfcl/train.py with the <Task>Daily-v1 envs available, including inside RFCL's forkserver
vector-env workers. Run with the `rfcl` conda env; takes the same arguments as train.py.
`run_rfcl.py --rlpd ...` runs examples/baselines/rlpd/train_ms3.py instead (same rfcl_jax package and arguments)."""
import multiprocessing as mp
import os
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["PYTHONPATH"] = f"{HERE}:{os.environ.get('PYTHONPATH', '')}"  # workers resolve daily_envs too
mp.set_forkserver_preload(["daily_envs"])
import daily_envs  # noqa: E402,F401
import jax  # noqa: E402

import secrets  # noqa: E402

import wandb  # noqa: E402

# RFCL targets jax 0.4.28, but the 5090 (sm_120) needs a newer jax, which removed jax.tree_map in v0.6
jax.tree_map = jax.tree_util.tree_map
# ...and the newer wandb dropped wandb.util.generate_id, which RFCL's logger uses for run ids
if not hasattr(wandb.util, "generate_id"):
    wandb.util.generate_id = lambda length=8: secrets.token_hex((length + 1) // 2)[:length]

RLPD = sys.argv[1:2] == ["--rlpd"]
if RLPD:
    del sys.argv[1]
TRAIN = HERE.parent / ("examples/baselines/rlpd/train_ms3.py" if RLPD else "examples/baselines/rfcl/train.py")
os.chdir(TRAIN.parent)  # the scripts resolve configs/ relative to their own directory
sys.argv[0] = str(TRAIN)
runpy.run_path(str(TRAIN), run_name="__main__")
