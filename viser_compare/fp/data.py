"""Demo datasets for the flow-policy methods: rendered observations (render_dataset.py) + actions + privileged state.

Episodes are the first `num_episodes` of a pool, so smaller datasets are nested in larger ones (clean=True: of its
retry-free episodes, see is_clean; those beyond the rendered pool are in CLEAN_EXTRA). Everything is held as
torch tensors (on the GPU when it fits); one frame per step t = 0..T, one action per step t = 0..T-1.
"""
import json
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
CAMS = ("base_camera", "hand_camera")
CLEAN_EXTRA = "obs_A_clean_extra.h5"  # retry-free demos rendered past obs_A.h5's pool (render_dataset.py --clean)


def is_clean(e):
    """An oracle demo without recovery behavior: no deliberate put-down mistake and no re-planned (retried) subtask."""
    h = e.get("human", {})
    return not h.get("mistake", False) and h.get("retries", 0) == 0


def demo_paths(task, split, root="demos_human"):
    """root: demos_human (the human-like oracle, collect_human.py) or demos_mp (the motion planner, make_mp_demos.sh)."""
    d = ROOT / root / split / task.replace("-v1", "Daily-v1")
    return d / "trajectory.state.pd_ee_delta_pose.h5", d / "obs_A.h5"


class Normalizer:
    """Affine map of each dimension; actions use the 1st / 99th percentiles -> [-1, 1] (OCBench), clipped at +-5."""

    def __init__(self, lo, hi, clip=None):
        self.lo, self.hi, self.clip = lo, hi, clip

    @classmethod
    def percentile(cls, x, q=1.0, clip=5.0):
        lo, hi = torch.quantile(x, q / 100, 0), torch.quantile(x, 1 - q / 100, 0)
        return cls(lo, torch.maximum(hi, lo + 1e-3), clip)

    @classmethod
    def standard(cls, x):
        m, s = x.mean(0), x.std(0).clamp(min=1e-3)
        return cls(m - s, m + s, 10.0)

    def __call__(self, x):
        y = 2 * (x - self.lo) / (self.hi - self.lo) - 1
        return y.clamp(-self.clip, self.clip) if self.clip else y

    def inv(self, y):
        return (y + 1) / 2 * (self.hi - self.lo) + self.lo

    def state_dict(self):
        return dict(lo=self.lo, hi=self.hi, clip=self.clip)

    @classmethod
    def from_state_dict(cls, d):
        return cls(d["lo"], d["hi"], d["clip"])


def load_demos(task, split="train", num_episodes=None, clean=False, root="demos_human"):
    """Demo trajectories as dicts (see TrajDataset), in pool order. clean: retry-free episodes only (is_clean)."""
    traj_path, obs_path = demo_paths(task, split, root)
    meta = json.load(open(str(traj_path).replace(".h5", ".json")))
    paths = [obs_path] + ([obs_path.with_name(CLEAN_EXTRA)] if clean else [])
    fos = [h5py.File(p) for p in paths if p.exists()]
    trajs = []
    try:
        with h5py.File(traj_path) as ft:
            src = lambda e: next((fo for fo in fos if f"traj_{e['episode_id']}" in fo), None)
            eps = [(e, fo) for e in meta["episodes"] if not clean or is_clean(e)
                   for fo in [src(e)] if fo is not None][:num_episodes]
            for e, fo in eps:
                go, gt = fo[f"traj_{e['episode_id']}"], ft[f"traj_{e['episode_id']}"]
                trajs.append(dict(**{c: go[c][:] for c in CAMS}, proprio=go["proprio"][:], priv=gt["obs"][:],
                                  actions=gt["actions"][:], success=gt["success"][:], source="demo",
                                  id=e["episode_id"]))
    finally:
        for fo in fos:
            fo.close()
    return trajs


class TrajDataset:
    """Trajectories: dicts with base_camera / hand_camera (T+1, H, W, 3) uint8, proprio / priv (T+1, D),
    actions (T, 7), success (T,) per-step task success flags. Normalizers come from `norms` (e.g. the SFT
    policy's) or are fitted to these trajectories."""

    def __init__(self, trajs, device="cuda", chunk=16, history=0, history_interval=1, norms=None, gpu_img_gb=4.0,
                 pin=True):
        self.trajs, self.chunk, self.history, self.history_interval = trajs, chunk, history, history_interval
        lens = np.array([len(t["actions"]) for t in trajs])
        self.num_steps = int(lens.sum())
        self.frame_start = torch.tensor(np.r_[0, np.cumsum(lens + 1)[:-1]], device=device)
        self.act_start = torch.tensor(np.r_[0, np.cumsum(lens)[:-1]], device=device)
        self.lens = torch.tensor(lens, device=device)
        cat = lambda k, dt=torch.float32: torch.from_numpy(np.concatenate([t[k] for t in trajs])).to(device, dt)
        # images stay in pinned CPU memory when they would take more than gpu_img_gb on the GPU (pin=False: pageable;
        # the pinned allocator rounds every buffer up to a power of two)
        img_gb = sum(t[c].nbytes for t in trajs for c in CAMS) / 2 ** 30
        self.img_device = device if img_gb <= gpu_img_gb else "cpu"
        self.imgs = {}
        for c in CAMS:  # filled in place: no intermediate concatenated copy next to the pinned one
            n = sum(len(t[c]) for t in trajs)
            buf = torch.empty((n,) + trajs[0][c].shape[1:], dtype=torch.from_numpy(trajs[0][c][:1]).dtype,
                              device=device if self.img_device != "cpu" else "cpu", pin_memory=pin and self.img_device == "cpu")
            i = 0
            for t in trajs:
                buf[i:i + len(t[c])].copy_(torch.from_numpy(t[c]))
                i += len(t[c])
            self.imgs[c] = buf
        self.proprio, self.priv, self.actions = cat("proprio"), cat("priv"), cat("actions")
        self.step_success = cat("success", torch.bool)
        self.ep_success = torch.tensor([bool(t["success"].any()) for t in trajs], device=device)
        # step -> (episode, t), for uniform sampling over steps
        self.step_ep = torch.repeat_interleave(torch.arange(len(trajs), device=device), self.lens)
        self.step_t = torch.cat([torch.arange(n, device=device) for n in lens])
        if norms is None:
            self.act_norm = Normalizer.percentile(self.actions)
            self.prop_norm = Normalizer.standard(self.proprio)
            self.priv_norm = Normalizer.standard(self.priv)
        else:
            self.act_norm, self.prop_norm, self.priv_norm = (Normalizer.from_state_dict(norms[k])
                                                             for k in ("act", "prop", "priv"))
        # optional per-step condition labels (e.g. RECAP advantage indicators), -1 = unconditional
        self.cond = (cat("cond", torch.long) if all("cond" in t for t in trajs) else None)
        self.device = device

    def norm_state(self):
        return dict(act=self.act_norm.state_dict(), prop=self.prop_norm.state_dict(),
                    priv=self.priv_norm.state_dict())

    def hold_action(self, a):
        """Zero arm motion with the gripper command of `a` (pads chunks past the episode end)."""
        h = torch.zeros_like(a)
        h[..., -1] = a[..., -1]
        return h

    def gather(self, ep, t):
        """Batch at episode ep, step t (tensors of equal shape)."""
        f = self.frame_start[ep] + t
        fi = f.to(self.img_device)
        out = dict(imgs=[self.imgs[c][fi].to(self.device, non_blocking=True) for c in CAMS],
                   proprio=self.prop_norm(self.proprio[f]),
                   priv=self.priv_norm(self.priv[f]))
        k = torch.arange(self.chunk, device=self.device)
        tt = t[:, None] + k[None]
        valid = tt < self.lens[ep][:, None]
        a = self.actions[self.act_start[ep][:, None] + torch.minimum(tt, self.lens[ep][:, None] - 1)]
        a = torch.where(valid[..., None], a, self.hold_action(a))
        out["actions"] = self.act_norm(a).flatten(1)
        out["valid"] = valid
        if self.history:
            off = torch.arange(1, self.history + 1, device=self.device) * self.history_interval
            hf = self.frame_start[ep][:, None] + (t[:, None] - off[None]).clamp(min=0)
            out["history"] = self.prop_norm(self.proprio[hf]).flatten(1)
        # next frame after the chunk's first action, for TD critics
        out["next_priv"] = self.priv_norm(self.priv[f + 1])
        out["done"] = (t + 1 >= self.lens[ep]).float()
        if self.cond is not None:
            out["cond"] = self.cond[self.act_start[ep] + t]
        return out

    def sample(self, batch_size):
        i = torch.randint(self.num_steps, (batch_size,), device=self.device)
        return self.gather(self.step_ep[i], self.step_t[i])


class DemoDataset(TrajDataset):
    def __init__(self, task, split="train", num_episodes=None, clean=False, root="demos_human", **kw):
        super().__init__(load_demos(task, split, num_episodes, clean, root), **kw)
        self.episodes = self.trajs


def random_shift(imgs, pad=3):
    """DrQ / OCBench random-shift augmentation for a list of (B, H, W, 3) uint8 camera batches."""
    out = []
    for im in imgs:
        B, H, W, _ = im.shape
        x = F.pad(im.permute(0, 3, 1, 2).float(), (pad,) * 4, mode="replicate")
        dx, dy = torch.randint(0, 2 * pad + 1, (2, B), device=im.device)
        rows = (dy[:, None] + torch.arange(H, device=im.device))[:, None, :, None].expand(B, 3, H, W + 2 * pad)
        cols = (dx[:, None] + torch.arange(W, device=im.device))[:, None, None, :].expand(B, 3, H, W)
        x = x.gather(2, rows).gather(3, cols)
        out.append(x.permute(0, 2, 3, 1).to(torch.uint8))
    return out
