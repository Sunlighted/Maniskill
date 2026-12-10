"""Single-axis "real" environments M_real^{k, delta} for the sim-to-sim benchmark (paper Eq. 2): each differs from the
nominal training env (variant A) in one POMDP component only. Z is the visual gap (realism variants G / G+, passed as
the env variant); the others are applied here at evaluation time:

  rho:s        rho_0   task objects' xy spawn offsets from their nominal mean scaled by s (wider initial distribution)
  friction:f   T_p     static / dynamic friction of the task objects scaled by f
  mass:m       T_p     density (mass) of the task objects scaled by m
  delay:k      T_c     actions reach the controller k control steps late (20 Hz: 50 ms per step)
  gain:g       T_c     arm delta-pose commands scaled by g (controller gain mismatch); gripper untouched
  tol:k        R       task success criterion tightened by k: PickCube goal radius / k, StackCube xy alignment / k,
                       PullCubeTool required pull distance x k (cube-to-base distance below d0 - k (d0 - 0.6),
                       d0 the initial distance; the nominal criterion is k = 1)

Usage: with gaps.build(task, spec): env = ...;  gaps.attach(env, task, spec);  hook = gaps.step_hook(spec)
"""
import contextlib

import torch
from sapien import physx

from human_oracle import OBJECTS
from mani_skill.utils.building.actor_builder import ActorBuilder
from mani_skill.utils.structs.pose import Pose

AXES = {"rho": "rho0", "friction": "T_p", "mass": "T_p", "delay": "T_c", "gain": "T_c", "tol": "R"}


def parse(spec):
    """'rho:1.5' -> ('rho', 1.5); None / 'none' -> (None, None)."""
    if spec in (None, "", "none"):
        return None, None
    kind, v = spec.split(":")
    assert kind in AXES, spec
    return kind, float(v)


@contextlib.contextmanager
def build(task, spec):
    """T_p gaps: rewrite the task objects' collision materials / densities while the scene is built."""
    kind, v = parse(spec)
    if kind not in ("friction", "mass"):
        yield
        return
    names, orig = set(OBJECTS[task]), ActorBuilder.build

    def patched(builder, name):
        if name in names and kind == "mass":
            for r in builder.collision_records:
                r.density *= v
        actor = orig(builder, name)
        if name in names and kind == "friction":
            # on the built shapes: a new PhysxMaterial in the builder's collision records is ignored by the GPU solver
            # (the object is frictionless against the table whatever the value); fixed 2026-12-09, friction cells
            # evaluated before that date are invalid
            for o in actor._objs:
                for c in o.components:
                    if isinstance(c, physx.PhysxRigidBaseComponent):
                        for s in c.get_collision_shapes():
                            m = s.get_physical_material()
                            s.set_physical_material(physx.PhysxMaterial(m.static_friction * v, m.dynamic_friction * v,
                                                                        m.restitution))
        return actor

    ActorBuilder.build = patched
    try:
        yield
    finally:
        ActorBuilder.build = orig


def attach(env, task, spec, calib_seed=9 * 10 ** 7):
    """rho_0 and R gaps: patch the built env's episode initialization / success evaluation."""
    kind, v = parse(spec)
    u = env.unwrapped
    if kind == "rho":
        actors = [getattr(u, n) for n in OBJECTS[task]]
        # nominal spawn means from one batch of unperturbed resets
        env.reset(seed=list(range(calib_seed, calib_seed + u.num_envs)))
        means = [a.pose.p[:, :2].mean(0) for a in actors]
        orig = u._initialize_episode

        def init(env_idx, options):
            orig(env_idx, options)
            for a, c in zip(actors, means):
                p, q = a.pose.p[env_idx].clone(), a.pose.q[env_idx].clone()
                p[:, :2] = c + v * (p[:, :2] - c)
                a.set_pose(Pose.create_from_pq(p, q))

        u._initialize_episode = init
    elif kind == "tol":
        orig = u.evaluate
        if task == "PickCube-v1":
            u.goal_thresh = u.goal_thresh / v
        elif task == "StackCube-v1":
            from daily_envs import _half

            def evaluate():
                info = orig()
                hb = _half(u, "cubeB")
                off = u.cubeA.pose.p - u.cubeB.pose.p
                tight = torch.linalg.norm(off[..., :2], axis=1) <= torch.minimum(hb[0], hb[1]) / v
                info["success"] = info["success"] & tight
                return info

            u.evaluate = evaluate
        elif task == "PullCubeTool-v1":
            fresh = torch.ones(u.num_envs, dtype=torch.bool, device=u.device)
            d0 = torch.zeros(u.num_envs, device=u.device)
            orig_init = u._initialize_episode

            def init(env_idx, options):
                orig_init(env_idx, options)
                fresh[env_idx] = True

            def evaluate():
                info = orig()
                d = torch.linalg.norm(u.cube.pose.p[:, :2] - u.agent.robot.get_links()[0].pose.p[:, :2], dim=1)
                d0[fresh] = d[fresh]  # the first evaluation after a reset sees the initial state
                fresh[:] = False
                info["success"] = info["success"] & (d < d0 - v * (d0 - 0.6))
                return info

            u._initialize_episode, u.evaluate = init, evaluate
        else:
            raise NotImplementedError(f"tol gap for {task}")


class _Delay:
    def __init__(self, k):
        self.k = int(k)

    def reset(self, env, seeds):
        self.buf = []

    def __call__(self, t, a):
        self.buf.append(a.clone())
        if len(self.buf) > self.k:
            out = self.buf.pop(0)
        else:  # nothing has arrived yet: hold the arm, keep the current gripper command
            out = a.clone()
            out[:, :-1] = 0
        return out, torch.zeros(len(a), dtype=torch.bool)


class _Gain:
    def __init__(self, g):
        self.g = g

    def __call__(self, t, a):
        out = a.clone()
        out[:, :-1] = (out[:, :-1] * self.g).clamp(-1, 1)
        return out, torch.zeros(len(a), dtype=torch.bool)


def step_hook(spec):
    """T_c gaps: a Rollout step hook that alters the executed action."""
    kind, v = parse(spec)
    return {"delay": _Delay, "gain": _Gain}[kind](v) if kind in ("delay", "gain") else None
