"""Scripted waypoint experts for InsertKey-v1 and AssembleNut-v1 (feasibility check, CPU, one env).

Control mode pd_ee_pose (absolute TCP pose in the robot root frame, rotation as intrinsic XYZ euler angles). Each waypoint is approached in steps of at most
STEP_POS / STEP_ROT per control step; after the grasp the object's actual pose in the hand is re-measured before each
alignment waypoint, so slips and tilts in the hand are compensated. mplib is not used (its planner segfaults in the
maniskill conda env, numpy 2.4).

Usage: python precision_expert.py InsertKey-v1 --seeds 20 [--video out_dir]
"""
import argparse
import sys
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np
import sapien
import torch
from scipy.spatial.transform import Rotation
from transforms3d.quaternions import quat2axangle

import mani_skill.envs  # noqa: F401

STEP_POS = 0.008  # m per control step (0.16 m/s at 20 Hz)
STEP_ROT = 0.06  # rad per control step
OPEN, CLOSE = 1.0, -1.0


def _unit(v):
    return v / np.linalg.norm(v)


class Expert:
    def __init__(self, env, frames=None):
        self.env, self.u = env, env.unwrapped
        self.base = self.u.agent.robot.pose.sp
        self.grip = OPEN
        self.frames = frames
        self.info = None

    def tcp(self):
        return self.u.agent.tcp.pose.sp

    def _act(self, pose):
        rel = self.base.inv() * pose  # pd_ee_pose: root-frame position + intrinsic XYZ euler angles
        a = np.concatenate([rel.p, Rotation.from_quat(rel.q[[1, 2, 3, 0]]).as_euler("XYZ"), [self.grip]]).astype(np.float32)
        _, _, _, _, self.info = self.env.step(torch.from_numpy(a)[None])
        if self.frames is not None:
            self.frames.append(self.env.render()[0].cpu().numpy())

    def goto(self, target, max_steps=120, tol_p=0.002, tol_r=np.deg2rad(1.5), settle=3):
        """Interpolate the commanded pose toward `target`; stop when the measured TCP is within tolerance, or when
        the command has arrived and the TCP has stopped moving (a loaded arm sags 1-2 mm below a PD target)."""
        cmd = self.tcp()
        last = cmd.p
        for _ in range(max_steps):
            arrived = np.linalg.norm(target.p - cmd.p) < 1e-6 and _angle((cmd.inv() * target).q) < 1e-4
            if arrived and np.linalg.norm(self.tcp().p - last) < 1e-4:
                break
            last = self.tcp().p
            dp = target.p - cmd.p
            n = np.linalg.norm(dp)
            p = cmd.p + (dp if n <= STEP_POS else dp / n * STEP_POS)
            dq = (cmd.inv() * target).q
            ax, ang = quat2axangle(dq)
            ang = (ang + np.pi) % (2 * np.pi) - np.pi
            step = np.clip(ang, -STEP_ROT, STEP_ROT)
            q = (cmd * sapien.Pose(q=_axangle_q(ax, step))).q
            cmd = sapien.Pose(p, q)
            self._act(cmd)
            err = self.tcp().inv() * target
            if np.linalg.norm(target.p - self.tcp().p) < tol_p and abs(_angle(err.q)) < tol_r:
                break
        for _ in range(settle):
            self._act(target)

    def gripper(self, value, steps=12):
        self.grip = value
        cmd = self.tcp()
        for _ in range(steps):
            self._act(cmd)


def _axangle_q(ax, ang):
    ax = _unit(np.asarray(ax, dtype=np.float64))
    return np.array([np.cos(ang / 2), *(np.sin(ang / 2) * ax)])


def _angle(q):
    return 2 * np.arccos(np.clip(abs(q[0]), 0, 1))


def topdown(closing, center, ref=None):
    """TCP pose pointing down (approach -z) with the fingers closing along +-`closing` (horizontal); the sign is
    chosen closest to the reference pose's closing axis, so the wrist turns as little as possible."""
    z = np.array([0, 0, -1.0])
    y = _unit(np.array([closing[0], closing[1], 0.0]))
    if ref is not None and np.dot(y, ref.to_transformation_matrix()[:3, 1]) < 0:
        y = -y
    x = np.cross(y, z)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], 1)
    T[:3, 3] = center
    return sapien.Pose(T)


def key_goal(u, hole, depth):
    """Key pose with the blade on the (vertical) keyway axis, tip `depth` below the mouth: blade down (-hole x),
    key y = -hole y, key z = hole z, so a grasp made on the flat key ends up pointing along the lock's +x."""
    R = hole.to_transformation_matrix()[:3, :3]
    L = u.HEAD_HALF[0] + u.BLADE_LEN
    T = np.eye(4)
    T[:3, :3] = np.stack([-R[:, 0], -R[:, 1], R[:, 2]], 1)
    T[:3, 3] = hole.p + R[:, 0] * (L - depth)
    return sapien.Pose(T)


def solve_insert_key(ex: Expert):
    u = ex.u
    key = u.key.pose.sp
    Rk = key.to_transformation_matrix()[:3, :3]
    hole = u.keyhole_pose.sp

    # grasp with TCP y = +key y: the insertion pose then has TCP y = -hole y (fingers closing along the keyway's
    # long axis, TCP y toward -y for the default lock). The other sign needs TCP y = +hole y there, which the
    # Panda only reaches with joints 6 / 7 at their limits.
    grasp_x = min(u.KEY_COM_X, u.HEAD_HALF[0] - 0.008)  # at the center of mass, but on the head
    grasp = topdown(Rk[:, 1], (key * sapien.Pose([grasp_x, 0, 0.002])).p)
    ex.goto(sapien.Pose([0, 0, 0.08]) * grasp)
    ex.goto(grasp, tol_p=0.003)
    ex.gripper(CLOSE)
    ex.goto(sapien.Pose([0, 0, 0.10]) * grasp)

    # turn the wrist first (still pointing down, over the lock), then tilt the key blade-down: one combined
    # rotation sends the local IK into joint limits
    final = key_goal(u, hole, -0.06) * (u.key.pose.sp.inv() * ex.tcp())
    ex.goto(topdown(final.to_transformation_matrix()[:3, 1], final.p + np.array([-0.03, 0, 0.06])))
    for depth in (-0.06, -0.015, -0.015, -0.015):  # turn blade-down above the lock, then refine above the mouth
        tcp_in_key = u.key.pose.sp.inv() * ex.tcp()
        ex.goto(key_goal(u, hole, depth) * tcp_in_key, tol_p=0.001)
    for depth in np.linspace(-0.005, u.BLADE_LEN - 0.003, 6):  # push down, re-measuring the key in the hand
        tcp_in_key = u.key.pose.sp.inv() * ex.tcp()
        ex.goto(key_goal(u, hole, depth) * tcp_in_key, tol_p=0.001, max_steps=40)
    if not u.require_turn:
        return
    # turn the key counterclockwise (seen from above) about the keyway axis, carrying the plug to its stop
    axis = u.keyhole_pose.sp.p
    start = ex.tcp()
    # the blade has ~25 deg of play in the keyway, so the wrist turns past the plug's 90 deg; stop once it unlocks
    for a in np.linspace(0, u.TURN_LIMIT + np.deg2rad(30), 13)[1:]:
        rot = sapien.Pose(axis) * sapien.Pose(q=_axangle_q([0, 0, 1], a)) * sapien.Pose(-axis)
        ex.goto(rot * start, tol_p=0.002, tol_r=np.deg2rad(3), max_steps=30)
        if bool(u.evaluate()["success"].item()):
            break


def solve_assemble_nut(ex: Expert):
    u = ex.u
    nut = u.nut.pose.sp
    Rn = nut.to_transformation_matrix()[:3, :3]
    center = (nut * sapien.Pose([u.HANDLE_X + 0.005, 0, 0])).p
    grasp = topdown(Rn[:, 1], center, ex.tcp())
    ex.goto(sapien.Pose([0, 0, 0.08]) * grasp)
    ex.goto(grasp, tol_p=0.003)
    ex.gripper(CLOSE)
    ex.goto(sapien.Pose([0, 0, 0.26]) * grasp)

    # carry the nut with its handle toward the robot (within +-60 deg of -x): with the handle pointing away the
    # TCP would sit ~0.86 m from the base, beyond the Panda's reach
    cur = u.nut.pose.sp.to_transformation_matrix()
    yaw = np.arctan2(cur[1, 0], cur[0, 0])
    off = (yaw - np.pi + np.pi) % (2 * np.pi) - np.pi  # signed angle from the handle-toward-robot direction
    yaw_goal = np.pi + np.clip(off, -np.pi / 3, np.pi / 3)
    x = np.array([np.cos(yaw_goal), np.sin(yaw_goal), 0.0])

    def nut_at(z):
        T = np.eye(4)
        T[:3, :3] = np.stack([x, np.cross([0, 0, 1.0], x), [0, 0, 1.0]], 1)
        T[:3, 3] = u.peg.pose.sp.p + np.array([0, 0, z])
        return sapien.Pose(T)

    hover = u.PEG_HEIGHT + 0.03
    for _ in range(3):
        tcp_in_nut = u.nut.pose.sp.inv() * ex.tcp()
        ex.goto(nut_at(hover) * tcp_in_nut, tol_p=0.0015)
    for z in np.linspace(hover - 0.02, u.NUT_HALF_THICK + 0.01, 6):
        tcp_in_nut = u.nut.pose.sp.inv() * ex.tcp()
        ex.goto(nut_at(z) * tcp_in_nut, max_steps=40)
    ex.gripper(OPEN)
    ex.goto(sapien.Pose([0, 0, 0.1]) * ex.tcp())


SOLVERS = {"InsertKey-v1": solve_insert_key, "AssembleNut-v1": solve_assemble_nut}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("env_id", choices=list(SOLVERS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--video", default=None)
    ap.add_argument("--video-seeds", type=int, default=3)
    ap.add_argument("--env-kwargs", default="{}")
    args = ap.parse_args()
    env = gym.make(args.env_id, obs_mode="state", control_mode="pd_ee_pose", render_mode="rgb_array",
                   sim_backend="physx_cpu", max_episode_steps=10000, **eval(args.env_kwargs))
    wins, steps = [], []
    for seed in range(args.seeds):
        env.reset(seed=seed)
        frames = [] if args.video and seed < args.video_seeds else None
        ex = Expert(env, frames)
        n0 = env.unwrapped.elapsed_steps.item()
        SOLVERS[args.env_id](ex)
        info = env.unwrapped.evaluate()
        ok = bool(info["success"].item())
        wins.append(ok)
        steps.append(env.unwrapped.elapsed_steps.item() - n0)
        extra = {k: round(float(v.item()), 4) for k, v in info.items() if k != "success"}
        print(f"seed {seed}: success={ok} steps={steps[-1]} {extra}", flush=True)
        if frames:
            Path(args.video).mkdir(parents=True, exist_ok=True)
            imageio.mimsave(f"{args.video}/{args.env_id}_seed{seed}.mp4", frames, fps=20)
    print(f"{args.env_id}: {sum(wins)}/{len(wins)} success, median steps {int(np.median(steps))}")
    env.close()


if __name__ == "__main__":
    sys.exit(main())
