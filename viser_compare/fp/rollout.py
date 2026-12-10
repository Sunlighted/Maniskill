"""Batched policy rollouts in a Daily task (variant A by default) on GPU PhysX, for evaluation and data collection.

The policy is queried every `exec_steps` control steps for an action chunk (receding horizon). Each env runs one
episode per rollout; an episode counts as a success if the task succeeds at any step (demos end at first success),
and recorded trajectories are cut there, like the demos.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import mani_skill.envs  # noqa: E402,F401
import human_oracle  # noqa: E402
from mani_skill.envs.utils.observations import parse_obs_mode_to_struct  # noqa: E402
from mani_skill.utils import common  # noqa: E402
from realism import make_env, shader_config  # noqa: E402

CAMS = ("base_camera", "hand_camera")
STATE_STRUCT = parse_obs_mode_to_struct("state")
EVAL_SEED = 10 ** 7  # eval episode seeds start here (demo seeds are < 2 * 10 ** 6)
RELEASE_STEPS = 20


def make_rollout_env(task, num_envs, variant="A"):
    # no TimeLimit wrapper: Rollout itself stops at human_oracle.MAX_STEPS
    return make_env(task, variant, daily=True, num_envs=num_envs, obs_mode="rgb", sim_backend="gpu",
                    control_mode="pd_ee_delta_pose", sensor_configs=shader_config(variant))


def proprio(obs):
    """Same non-privileged vector as render_dataset.py."""
    return torch.cat([common.flatten_state_dict(obs["agent"], use_torch=True),
                      common.flatten_state_dict(obs["extra"], use_torch=True)], 1)


def privileged(env, info):
    """The state-mode observation the demos store as "obs" (privileged: object poses etc.)."""
    mode, struct = env._obs_mode, env.obs_mode_struct
    env._obs_mode, env.obs_mode_struct = "state", STATE_STRUCT  # some tasks check obs_mode_struct.use_state
    try:
        return common.flatten_state_dict(env._get_obs_state_dict(info), use_torch=True)
    finally:
        env._obs_mode, env.obs_mode_struct = mode, struct


class Rollout:
    def __init__(self, task, num_envs, variant="A", history=0, history_interval=1, dense=False, env=None,
                 release_before_reset=False):
        """dense: also record the task's normalized dense reward of every recorded state (traj["phi"]).
        env: a prebuilt env (e.g. dr.make_dr_env); its dr_control hook (per-env delay / gain) is applied after
        step_hook. release_before_reset: before every batch after the first, open the gripper and lift for
        RELEASE_STEPS (a GPU PhysX reset while the gripper still holds an object degrades the next batch)."""
        self.task, self.n, self.dense = task, num_envs, dense
        self.env = env if env is not None else make_rollout_env(task, num_envs, variant)
        self.dr_hook = getattr(self.env.unwrapped, "dr_control", None)
        self.release, self._batches = release_before_reset, 0
        self.max_steps = human_oracle.MAX_STEPS[task]
        self.history, self.history_interval = history, history_interval

    def run(self, act_fn, num_episodes, seed=EVAL_SEED, exec_steps=8, record=False, step_hook=None,
            record_images=True):
        """act_fn(obs dict with imgs / proprio [/ history] / priv raw tensors, step) -> (N, H, 7) raw action chunks, or
        (chunks, extra) with an (N, ...) tensor recorded per decision step (traj["extra"], one row per chunk).
        step_hook(t, actions) -> (actions, expert mask): called every control step after the policy's action is picked
        and before env.step, e.g. for expert takeover (recorded as traj["expert"]); it is told about resets through
        step_hook.reset(env, seeds) when it has that method.

        record_images=False keeps only proprio / priv / actions (e.g. when act_fn already returns features).

        Returns dict(success (E,) bool, length (E,), trajs list of per-episode dicts if record).
        """
        succ, lens, trajs = [], [], []
        for s0 in range(seed, seed + num_episodes, self.n):
            out = self._run_batch(act_fn, list(range(s0, s0 + self.n)), exec_steps, record, step_hook,
                                  record_images)
            k = min(self.n, seed + num_episodes - s0)
            succ.append(out["success"][:k])
            lens.append(out["length"][:k])
            trajs += out["trajs"][:k]
        return dict(success=np.concatenate(succ), length=np.concatenate(lens), trajs=trajs)

    def release_and_lift(self):
        a = torch.zeros(self.n, 7, device=self.env.device)
        a[:, -1], a[:, 2] = 1, 0.5
        for _ in range(RELEASE_STEPS):
            self.env.step(a)

    def _run_batch(self, act_fn, seeds, exec_steps, record, step_hook=None, record_images=True):
        env, n = self.env, self.n
        if self.release and self._batches:
            self.release_and_lift()
        self._batches += 1
        obs, info = env.reset(seed=seeds)
        if hasattr(step_hook, "reset"):
            step_hook.reset(env, seeds)
        if self.dr_hook is not None:
            self.dr_hook.reset(env, seeds)
        extras, expert = [], []
        prop = proprio(obs)
        hist = [prop] * (self.history * self.history_interval)
        first = torch.full((n,), -1, device=env.device)
        rec = {k: [] for k in ("base_camera", "hand_camera", "proprio", "priv", "actions", "success", "phi")}
        phi = lambda: env.unwrapped.compute_normalized_dense_reward(obs=None, action=None, info=info).cpu()
        chunk = None
        for t in range(self.max_steps):
            imgs = [obs["sensor_data"][c]["rgb"] for c in CAMS]
            if record:
                for c, im in zip(CAMS, imgs if record_images else []):
                    rec[c].append(im.cpu())
                rec["proprio"].append(prop.cpu())
                rec["priv"].append(privileged(env, info).cpu())
                if self.dense:
                    rec["phi"].append(phi())
            if t % exec_steps == 0:
                batch = dict(imgs=imgs, proprio=prop, priv=privileged(env, info))  # priv: for privileged critics
                if self.history:
                    batch["history"] = torch.stack(hist[::-1][self.history_interval - 1::self.history_interval], 1)
                chunk = act_fn(batch, t)
                if isinstance(chunk, tuple):
                    chunk, ex = chunk
                    extras.append(ex.cpu())
            a = chunk[:, t % exec_steps]
            if step_hook is not None:
                a, ex_mask = step_hook(t, a)
                expert.append(ex_mask.cpu())
            if record:
                rec["actions"].append(a.cpu())  # commanded (what the policy / expert sent)
            if self.dr_hook is not None:
                a = self.dr_hook(t, a)[0]
            obs, _, _, _, info = env.step(a)
            hist = (hist + [prop])[-self.history * self.history_interval:] if self.history else hist
            prop = proprio(obs)
            s = info["success"].bool()
            first[(first < 0) & s] = t
            if record:
                rec["success"].append(s.cpu())
            if (first >= 0).all():
                break
        T = len(rec["actions"]) if record else t + 1
        first = first.cpu().numpy()
        length = np.where(first >= 0, first + 1, T)
        trajs = []
        if record:
            # final frame after the last kept action
            for c in CAMS if record_images else []:
                rec[c].append(obs["sensor_data"][c]["rgb"].cpu())
            rec["proprio"].append(prop.cpu())
            rec["priv"].append(privileged(env, info).cpu())
            if self.dense:
                rec["phi"].append(phi())
            stacked = {k: torch.stack(v, 1) for k, v in rec.items() if v}
            for i in range(n):
                L = int(length[i])
                # copies: a view would keep the whole padded batch of images alive as long as any trajectory is kept
                trajs.append(dict(**{c: stacked[c][i, :L + 1].numpy().copy() for c in CAMS if c in stacked},
                                  proprio=stacked["proprio"][i, :L + 1].numpy(),
                                  priv=stacked["priv"][i, :L + 1].numpy(),
                                  actions=stacked["actions"][i, :L].numpy(),
                                  success=stacked["success"][i, :L].numpy(), seed=seeds[i]))
                if "phi" in stacked:
                    trajs[-1]["phi"] = stacked["phi"][i, :L + 1].numpy()
                if extras:
                    trajs[-1]["extra"] = torch.stack(extras, 1)[i, :(L + exec_steps - 1) // exec_steps].numpy()
                if expert:
                    trajs[-1]["expert"] = torch.stack(expert, 1)[i, :L].numpy()
        return dict(success=first >= 0, length=length, trajs=trajs)
