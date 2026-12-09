"""Compare how far fine-tuned policies move the executed chunk away from the SFT policy, on states visited by SFT.

All quantities are RMS per coordinate of the executed part of the normalized chunk (EXEC_STEPS x 7).
Usage: diag/action_drift.py <Task> <D>
"""
import argparse, sys
from argparse import Namespace
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from fp.agent import ACT_DIM, EXEC_STEPS, PolicyAgent
from fp.rollout import EVAL_SEED, Rollout
from train_reinflow import NoiseNet
from train_rl import Residual

ap = argparse.ArgumentParser(); ap.add_argument("task"); ap.add_argument("demos"); a = ap.parse_args()
R = ROOT / "rl_runs" / "fp"
sft, ck = PolicyAgent.load(R / f"{a.task}_bc_d{a.demos}_h0_s0/ckpt_50000.pt")
rf, rck = PolicyAgent.load(R / f"{a.task}_reinflow_d{a.demos}_h0_s0/last.pt")
hp = rf.policy.hparams; ra = rck["args"]
sig = NoiseNet(rf.policy.enc.out_dim + hp["prop_dim"] + hp["history_dim"], rf.policy.act_dim, ra["sigma_min"],
               ra["sigma_max"], [int(h) for h in ra.get("noise_hidden", "256,256").split(",")], ra.get("noise_init", "low")).cuda()
sig.load_state_dict(torch.load(R / f"{a.task}_reinflow_d{a.demos}_h0_s0/sigma.pt"))
res_ck = torch.load(R / f"{a.task}_residual_d{a.demos}_h0_s0/last.pt", weights_only=False)
res = Residual(sft, sft.norms["priv"]["lo"].shape[0], Namespace(**res_ck["args"]))
res.actor.load_state_dict(res_ck["actor"])
for m in (sft.policy, rf.policy): m.eval()
E, D, K = EXEC_STEPS * ACT_DIM, sft.policy.act_dim, sft.policy.flow_steps
S = {k: [] for k in ["sft_spread", "rf_drift", "rf_sde_noise", "res_d", "res_expl", "cos_rf_res", "rf_feat_diff"]}

def sde(f, x, s):
    for k in range(K):
        x = x + rf.policy.field(f, x, torch.full((len(f), 1), k / K, device="cuda")) / K + s * torch.randn_like(x)
    return x

@torch.no_grad()
def act(raw, t):
    b = sft.obs_batch(raw)
    f0 = sft.policy.features(b).float(); f1 = rf.policy.features(b).float()
    z, z2 = torch.randn(len(f0), D, device="cuda"), torch.randn(len(f0), D, device="cuda")
    a0 = sft.policy.sample(None, noise=z, feat=f0)[:, :E]
    a0b = sft.policy.sample(None, noise=z2, feat=f0)[:, :E]
    a1 = rf.policy.sample(None, noise=z, feat=f1)[:, :E]
    a1s = sde(f1, z.clone(), sig(f1))[:, :E]
    d = res.actor(torch.cat([f0, a0], -1))[0]
    rms = lambda v: v.pow(2).mean().sqrt().item()
    S["sft_spread"].append(rms(a0 - a0b) / np.sqrt(2)); S["rf_drift"].append(rms(a1 - a0))
    S["rf_sde_noise"].append(rms(a1s - a1)); S["res_d"].append(rms(d))
    S["res_expl"].append(res.a.expl_noise * res.a.res_scale)
    S["cos_rf_res"].append(torch.nn.functional.cosine_similarity(a1 - a0, d, -1).mean().item())
    S["rf_feat_diff"].append(rms(f1 - f0))
    return sft.act_norm.inv(sft.policy.sample(None, noise=z, feat=f0).view(len(z), -1, ACT_DIM)).clamp(-1, 1)

Rollout(f"{a.task}-v1", 50, history=0).run(act, 100, seed=EVAL_SEED, exec_steps=EXEC_STEPS)
for k, v in S.items(): print(f"{k:14s} {np.mean(v):.4f}")
