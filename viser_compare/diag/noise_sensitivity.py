"""How much can the initial flow noise move the SFT policy's executed chunk (what DSRL and best-of-N can steer)?

On SFT-visited states: RMS per coordinate (normalized executed chunk) of a(w) - a(0) for w ~ N(0, I) and for w on
the DSRL box boundary (sign(N(0,I)) * bound), against the trained TD3 residual's correction |d|.
Usage: diag/noise_sensitivity.py <Task> <D> [bounds...]
"""
import argparse, sys
from argparse import Namespace
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent
from fp.rollout import EVAL_SEED, Rollout
from train_rl import Residual

ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("demos")
ap.add_argument("bounds", nargs="*", type=float, default=[1.0, 1.5, 2.5]); a = ap.parse_args()
R = ROOT / "rl_runs" / "fp"
sft, _ = PolicyAgent.load(R / f"{a.task}_bc_d{a.demos}_h0_s0/ckpt_50000.pt"); sft.policy.eval()
res_ck = torch.load(R / f"{a.task}_residual_d{a.demos}_h0_s0/last.pt", weights_only=False)
res = Residual(sft, sft.norms["priv"]["lo"].shape[0], Namespace(**res_ck["args"])); res.actor.load_state_dict(res_ck["actor"])
E, D = EXEC_STEPS * ACT_DIM, sft.policy.act_dim
S = {}
rms = lambda v: v.pow(2).mean().sqrt().item()

@torch.no_grad()
def act(raw, t):
    f = sft.policy.features(sft.obs_batch(raw)).float()
    samp = lambda w: sft.policy.sample(None, noise=w, feat=f).float()[:, :E]
    a0 = samp(torch.zeros(len(f), D, device="cuda"))
    S.setdefault("gauss", []).append(rms(samp(torch.randn(len(f), D, device="cuda")) - a0))
    for b in a.bounds:
        S.setdefault(f"box{b}", []).append(rms(samp(b * torch.randn(len(f), D, device="cuda").sign()) - a0))
    S.setdefault("residual_d", []).append(rms(res.actor(torch.cat([f, a0], -1))[0]))
    return sft.act_norm.inv(sft.policy.sample(None, feat=f).view(len(f), -1, ACT_DIM)).clamp(-1, 1)

Rollout(f"{a.task}-v1", 50, history=0).run(act, 100, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
for k, v in S.items(): print(f"{a.task} {k:12s} {np.mean(v):.4f}")
