"""Glue between a FlowPolicy, the dataset normalizers and Rollout: build, act, save / load."""
import torch

from .data import Normalizer
from .policy import FlowPolicy

CHUNK, EXEC_STEPS, ACT_DIM = 16, 8, 7


class PolicyAgent:
    def __init__(self, policy, norms, chunk=CHUNK):
        self.policy, self.chunk = policy, chunk
        self.act_norm = Normalizer.from_state_dict(norms["act"])
        self.prop_norm = Normalizer.from_state_dict(norms["prop"])
        self.norms = norms

    @classmethod
    def build(cls, dataset, history=0, num_conditions=0, **kw):
        prop_dim = dataset.proprio.shape[1]
        policy = FlowPolicy(prop_dim, dataset.chunk * ACT_DIM, history * prop_dim, num_conditions, **kw)
        return cls(policy.to(dataset.device), dataset.norm_state(), dataset.chunk)

    def obs_batch(self, raw):
        b = dict(imgs=raw["imgs"], proprio=self.prop_norm(raw["proprio"]))
        if "history" in raw:
            b["history"] = self.prop_norm(raw["history"]).flatten(1)
        return b

    def act_fn(self, policy=None, **sample_kw):
        """Rollout callback: raw observations -> raw (N, chunk, 7) actions, clipped to the action space."""
        policy = policy or self.policy

        def act(raw, t):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                x = policy.sample(self.obs_batch(raw), **sample_kw)
            a = self.act_norm.inv(x.float().view(len(x), self.chunk, ACT_DIM))
            return a.clamp(-1, 1)

        return act

    def save(self, path, policy=None, extra=None):
        torch.save(dict(state=(policy or self.policy).state_dict(), hparams=self.policy.hparams, norms=self.norms,
                        chunk=self.chunk, **(extra or {})), path)

    @classmethod
    def load(cls, path, device="cuda", num_conditions=None):
        """num_conditions: add a condition input to an unconditional (SFT) checkpoint; its input weights start at
        zero, so the new policy initially acts exactly like the checkpoint."""
        ck = torch.load(path, map_location=device, weights_only=False)
        hp, state = dict(ck["hparams"]), ck["state"]
        if num_conditions is not None and num_conditions != hp["num_conditions"]:
            assert hp["num_conditions"] == 0, "can only add conditions to an unconditional policy"
            hp["num_conditions"] = num_conditions
            policy = FlowPolicy(**hp).to(device)
            new = policy.state_dict()
            w = new["field.net.inp.weight"].zero_()
            w[:, :state["field.net.inp.weight"].shape[1]] = state["field.net.inp.weight"]  # cond columns come last
            state = {**state, "field.net.inp.weight": w}
            state.update({k: v for k, v in new.items() if k.startswith("cond.")})
        else:
            policy = FlowPolicy(**hp).to(device)
        policy.load_state_dict(state)
        return cls(policy, ck["norms"], ck["chunk"]), ck
