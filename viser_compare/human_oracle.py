"""Human-like scripted demonstrations (OCBench-style) for the Daily tasks, batched over GPU PhysX envs.

The oracle reads privileged state only when it (re)plans; between replans it plays back a time-indexed keyframe plan,
so its actions are not a function of the current observation (non-Markovian, like teleoperated demos):
  - per-episode speed (keyframe duration scale), keyframe-time jitter, random approach / lift heights, grasp yaw /
    tilt / contact-point noise, sideways-curved transfers, carry midpoints with overshoot, optional pause after
    grasping, random gripper-closing time;
  - gates: the plan clock stops at a waypoint until the TCP actually reaches it;
  - retries: a failed grasp (or a pull that left the box out of reach) is re-planned from the current state with
    less noise (at most MAX_RETRIES per episode);
  - high-level mistakes: with P_MISTAKE the object is first put down at a random spot, then re-picked.
Modeled on ocbench/oracles (Park & Levine, 2026). Actions are pd_ee_delta_pose tracking the plan from the current TCP
pose every step, so the demos replay under the physics they were made in.
"""
from collections import deque

import numpy as np
import torch
from transforms3d.euler import euler2mat
from transforms3d.quaternions import mat2quat, qinverse, qmult, quat2mat

from daily_envs import HAMMER_HANDLE_Y
from mani_skill.utils.geometry import rotation_conversions as rc

DT = 1 / 20  # control period (s)
PEAK_SPEED = 0.3  # m/s, TCP speed cap of a keyframe segment (OCBench target_peak_xyz_speed)
PEAK_ROT = 1.5  # rad/s
SEG_DT = (0.35, 0.75)  # per-episode keyframe duration scale (s)
P_MISTAKE = 0.1
MAX_RETRIES = 2
GATE_TIMEOUT = 40  # steps a gate may hold the plan clock
POS_SCALE, ROT_SCALE = 0.1, 0.1  # pd_ee_delta_pose: action 1 = 10 cm / 0.1 rad per step
OPEN, CLOSED = 1.0, -1.0
# episode limits for human-like demos (slower than the motion planner's)
MAX_STEPS = {"PickCube-v1": 250, "StackCube-v1": 350, "PullCubeTool-v1": 450, "InsertKey-v1": 500,
             "BalanceBar-v1": 700, "SlidePuck-v1": 250, "WipeTable-v1": 600,
             "PlaceFragile-v1": 300, "AssembleNut-v1": 450, "PushTee-v1": 900}
OBJECTS = {"PickCube-v1": ["cube"], "StackCube-v1": ["cubeA", "cubeB"], "PullCubeTool-v1": ["l_shape_tool", "cube"],
           "InsertKey-v1": ["key"], "BalanceBar-v1": ["bar"], "SlidePuck-v1": ["puck"], "WipeTable-v1": ["sponge"], "PlaceFragile-v1": ["glass"], "AssembleNut-v1": ["nut"], "PushTee-v1": ["tee"]}


def _slerp(q0, q1, u):
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + u * (q1 - q0)
        return q / np.linalg.norm(q)
    th = np.arccos(d)
    return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / np.sin(th)


def _smoother(u):
    return u ** 3 * (10 - 15 * u + 6 * u * u)


def _angle(q0, q1):
    return 2 * np.arccos(min(abs(float(q0 @ q1)), 1.0))


def _top_down(closing, tilt=(0.0, 0.0)):
    """TCP quaternion approaching straight down (tilted by small roll/pitch), fingers closing along `closing`."""
    a = np.array([0, 0, -1.0])
    c = np.array([closing[0], closing[1], 0.0])
    c /= np.linalg.norm(c)
    R = np.stack([np.cross(c, a), c, a], 1)
    return mat2quat(euler2mat(tilt[0], tilt[1], 0) @ R)


def _yaw_rot(q, yaw):
    return qmult(np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]), q)


class Plan:
    """Dense, time-indexed TCP plan built from keyframes (Hermite position, smootherstep rotation / gripper)."""

    def __init__(self, keys, rng, scale, gates=(), curve=True, abort=None):
        """abort: (gate name, steps): give the plan up (done) when that gate has held the clock this long."""
        # keys: [(name, p, q, grip, duration in units of the episode's keyframe scale, stop)]
        names = [k[0] for k in keys]
        P = [np.asarray(k[1], float) for k in keys]
        Q = [np.asarray(k[2], float) for k in keys]
        Gr = [k[3] for k in keys]
        times = [0.0]
        for i in range(1, len(keys)):
            d = keys[i][4] * scale * (1 + rng.uniform(-0.03, 0.03))
            d = max(d, 1.875 * np.linalg.norm(P[i] - P[i - 1]) / PEAK_SPEED,
                    1.875 * _angle(Q[i - 1], Q[i]) / PEAK_ROT, 2 * DT)
            times.append(times[-1] + d)
        tang = []
        for i, k in enumerate(keys):
            if i == 0 or i == len(keys) - 1 or k[5]:
                tang.append(np.zeros(3))
                continue
            m = (P[i + 1] - P[i - 1]) / (times[i + 1] - times[i - 1])
            vmax = 1.25 * max(np.linalg.norm(P[i] - P[i - 1]) / (times[i] - times[i - 1]),
                              np.linalg.norm(P[i + 1] - P[i]) / (times[i + 1] - times[i]))
            n = np.linalg.norm(m)
            tang.append(m * (vmax / n) if n > vmax else m)
        bumps = []  # sideways (and slightly upward) bow of long transfers
        for i in range(len(keys) - 1):
            d = P[i + 1] - P[i]
            xy = np.linalg.norm(d[:2])
            if curve and xy > 0.05:
                side = np.array([-d[1], d[0], 0]) / xy
                bumps.append(side * min(0.08, 0.45 * xy) * rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
                             + np.array([0, 0, rng.uniform(0.0, 0.03)]))
            else:
                bumps.append(np.zeros(3))
        n_steps = int(np.ceil(times[-1] / DT)) + 1
        self.p, self.q, self.g = np.zeros((n_steps, 3)), np.zeros((n_steps, 4)), np.zeros(n_steps)
        for k in range(n_steps):
            t = min(k * DT, times[-1])
            s = min(int(np.searchsorted(times, t, side="right")) - 1, len(times) - 2)
            dt = times[s + 1] - times[s]
            u = np.clip((t - times[s]) / dt, 0, 1)
            h = [2 * u ** 3 - 3 * u ** 2 + 1, u ** 3 - 2 * u ** 2 + u, -2 * u ** 3 + 3 * u ** 2, u ** 3 - u ** 2]
            self.p[k] = (h[0] * P[s] + h[1] * dt * tang[s] + h[2] * P[s + 1] + h[3] * dt * tang[s + 1]
                         + np.sin(np.pi * u) * bumps[s])
            r = _smoother(u)
            self.q[k] = _slerp(Q[s], Q[s + 1], r)
            self.g[k] = (1 - r) * Gr[s] + r * Gr[s + 1]
        self.key_step = {n: min(int(round(t / DT)), n_steps - 1) for n, t in zip(names, times)}
        self.gates = {self.key_step[n]: (P[names.index(n)], tol) for n, tol in gates}
        self.abort = (self.key_step[abort[0]], abort[1]) if abort else None
        self.k, self.waited = 0, 0

    @property
    def done(self):
        return self.k >= len(self.p) - 1

    def step(self, tcp_p):
        """Target for this control step; advances the clock unless a gate is not reached yet."""
        gate = self.gates.get(self.k)
        if gate is not None and np.linalg.norm(tcp_p - gate[0]) > gate[1] and self.waited < GATE_TIMEOUT:
            self.waited += 1
            if self.abort and self.k == self.abort[0] and self.waited >= self.abort[1]:
                self.k = len(self.p) - 1  # blocked: stop here, the caller re-plans
        else:
            self.waited = 0
            self.k = min(self.k + 1, len(self.p) - 1)
        return self.p[self.k], self.q[self.k], self.g[self.k]


class Traj(Plan):
    """A plan given directly as dense per-step targets (for motions whose speed profile matters, e.g. a strike)."""

    def __init__(self, P, Q, G):
        self.p, self.q, self.g = np.asarray(P, float), np.asarray(Q, float), np.asarray(G, float)
        self.key_step, self.gates, self.abort = {}, {}, None
        self.k, self.waited = 0, 0


# SlidePuck: the demonstrator's (practised) feel for the board: total puck travel ~= STRIKE_K * v - STRIKE_D0 for a
# commanded push speed v (push-and-release, fit on GPU over v = 0.10-0.42 m/s, default board; residual std 3.7 cm)
STRIKE_K, STRIKE_D0 = 1.156, 0.013
STRIKE_SPEED = (0.12, 0.42)  # m/s, the range a human-like strike uses


class Snapshot:
    """Privileged state of all envs as numpy, read once per control step."""

    def __init__(self, u, objects):
        self.tcp_p = u.agent.tcp.pose.p.cpu().numpy()
        self.tcp_q = u.agent.tcp.pose.q.cpu().numpy()
        self.pose = {n: (getattr(u, n).pose.p.cpu().numpy(), getattr(u, n).pose.q.cpu().numpy()) for n in objects}
        self.grasped = {n: u.agent.is_grasping(getattr(u, n)).cpu().numpy() for n in objects}


class HumanOracle:
    """One env's demonstrator: a queue of subtasks, each turned into a Plan from the state when it starts."""

    def __init__(self, env, task, i, rng):
        self.u, self.task, self.i, self.rng = env, task, i, rng
        self.scale = rng.uniform(*SEG_DT)
        self.mistake = bool(rng.uniform() < P_MISTAKE)
        self.retries, self.noise = 0, 1.0
        self.segments = []
        self.plan, self.hold, self._kind = None, None, None
        self._grasp_x, self.regrasps = 0.0, 0  # BalanceBar: grasp point along the bar, regrasps made
        self._stroke, self.v_override = None, None  # SlidePuck: pending stroke; fixed strike speed (calibration)
        self.place_drop = 0.0  # PlaceFragile: let go this high above the coaster (careless placement)
        if self.task == "PickCube-v1":
            q = [("pick", "cube"), ("put_random", "cube")] if self.mistake else []
            self.queue = deque(q + [("pick", "cube"), ("carry_to_goal", "cube")])
        elif self.task == "StackCube-v1":
            q = [("pick", "cubeA"), ("put_random", "cubeA")] if self.mistake else []
            self.queue = deque(q + [("pick", "cubeA"), ("stack", "cubeA")])
        elif self.task == "PullCubeTool-v1":
            q = [("pick", "l_shape_tool"), ("put_random", "l_shape_tool")] if self.mistake else []
            self.queue = deque(q + [("pick", "l_shape_tool"), ("hook_pull", "l_shape_tool")])
        elif self.task == "InsertKey-v1":
            q = [("pick", "key"), ("put_random", "key")] if self.mistake else []
            self.queue = deque(q + [("pick", "key"), ("orient", "key"), ("insert", "key"), ("turn", "key")])
        elif self.task == "PushTee-v1":  # push, look, push again until it is in place
            self.queue = deque([("push", "tee")])
        elif self.task == "AssembleNut-v1":
            q = [("pick", "nut"), ("put_random", "nut")] if self.mistake else []
            self.queue = deque(q + [("pick", "nut"), ("over_peg", "nut"), ("lower_nut", "nut")])
        elif self.task == "PlaceFragile-v1":
            q = [("pick", "glass"), ("put_random", "glass")] if self.mistake else []
            self.queue = deque(q + [("pick", "glass"), ("place_gently", "glass")])
        elif self.task == "WipeTable-v1":
            q = [("pick", "sponge"), ("put_random", "sponge")] if self.mistake else []
            self.queue = deque(q + [("pick", "sponge"), ("wipe", "sponge")])
        elif self.task == "SlidePuck-v1":  # one strike; a puck beyond the reach limit cannot be helped
            self.queue = deque([("strike", "puck")])
        elif self.task == "BalanceBar-v1":
            # first grasp at the bar's middle: lifting it shows (by how it hangs) roughly where its weight is
            q = [("pick", "bar"), ("put_random", "bar")] if self.mistake else []
            self.queue = deque(q + [("pick", "bar"), ("balance", "bar")])
        else:
            raise NotImplementedError(self.task)

    @classmethod
    def takeover(cls, env, task, i, rng, snap, rest_z):
        """An oracle taking over env i mid-episode (DAgger-style correction): no mistakes, and it skips the pick
        when the policy already holds the object. rest_z: the object's resting height (from the episode start)."""
        o = cls.__new__(cls)
        o.u, o.task, o.i, o.rng = env, task, i, rng
        o.scale, o.mistake, o.retries, o.noise = rng.uniform(*SEG_DT), False, 0, 1.0
        o.segments, o.plan, o.hold, o._kind, o._t = [], None, None, None, 0
        o._grasp_x, o.regrasps = 0.0, 0
        o._stroke, o.v_override = None, None
        o.place_drop = 0.0
        name, final = {"PickCube-v1": ("cube", "carry_to_goal"), "StackCube-v1": ("cubeA", "stack"),
                       "PullCubeTool-v1": ("l_shape_tool", "hook_pull"), "InsertKey-v1": ("key", "insert"),
                       "BalanceBar-v1": ("bar", "balance"), "WipeTable-v1": ("sponge", "wipe"),
                       "PlaceFragile-v1": ("glass", "place_gently"), "AssembleNut-v1": ("nut", "over_peg"),
                       "PushTee-v1": ("tee", "push")}[task]
        o._pick_z = rest_z
        held = bool(snap.grasped[name][i])
        if task == "PushTee-v1":
            o.queue = deque([("push", name)])
        elif task == "AssembleNut-v1":
            o.queue = deque(([] if held else [("pick", name)]) + [("over_peg", name), ("lower_nut", name)])
        elif task == "InsertKey-v1":  # a held key may still be flat: orient it (a no-op turn if it already hangs)
            o.queue = deque(([("orient", name)] if held else [("pick", name), ("orient", name)])
                            + [(final, name), ("turn", name)])
        else:
            o.queue = deque(([] if held else [("pick", name)]) + [(final, name)])
        return o

    # ---------------------------------------------------------------- planning
    def _obj(self, s, name):
        p, q = s.pose[name][0][self.i], s.pose[name][1][self.i]
        return p, q, quat2mat(q)

    def _closing(self, s, name):
        """Gripper closing direction: the object's thinnest roughly-horizontal axis, sign nearest the current wrist."""
        p, q, R = self._obj(s, name)
        if name == "key":  # always TCP y = +key y: the insertion pose of the other sign is out of the Panda's reach
            return R[:, 1]
        if name in ("l_shape_tool", "bar", "sponge", "nut"):
            c = R[:, 1]
        elif name == "glass":  # round: any horizontal closing axis, keep the wrist's
            c = quat2mat(s.tcp_q[self.i])[:, 1].copy()
            c[2] = 0
            c /= np.linalg.norm(c) + 1e-9
        else:
            h = self.u._daily_half[name]
            k = min((k for k in range(3) if abs(R[2, k]) < 0.7), key=lambda k: h[k])
            c = R[:, k]
        y = quat2mat(s.tcp_q[self.i])[:, 1]
        return c if c @ y >= 0 else -c

    def _plan_pick(self, s, name):
        rng, ns = self.rng, self.noise
        p, q, R = self._obj(s, name)
        if name == "l_shape_tool":
            center = p + R @ np.array([0.04 + rng.uniform(-0.015, 0.015) * ns, HAMMER_HANDLE_Y, 0])
        elif name == "key":  # on the head, near the center of mass (a grasp far from it lets the key swing)
            gx = min(self.u.KEY_COM_X, self.u.HEAD_HALF[0] - 0.008)
            center = p + R @ np.array([gx + rng.uniform(-0.004, 0.002) * ns, 0, 0])
        elif name == "nut":  # on the handle, just outside the ring
            center = p + R @ np.array([self.u.HANDLE_X + 0.005 + rng.uniform(-0.006, 0.006) * ns, 0, 0])
        elif name == "glass":  # around its upper part: the palm would press a 9 cm glass down at mid-height
            center = p + np.array([0, 0, self.u.GLASS_HALF_H - 0.025])
        elif name == "bar":  # along the bar at the chosen point (its middle, or where the weight was estimated)
            center = p + R @ np.array([self._grasp_x + rng.uniform(-0.006, 0.006) * ns, 0, 0])
        else:
            center = p.copy()
        ang = rng.uniform(-np.pi, np.pi)
        r_xy = 0.004 if name in ("key", "glass") else 0.01  # the key head is 26 mm wide; finger clearance round the glass
        center[:2] += rng.uniform(0, r_xy) * ns * np.array([np.cos(ang), np.sin(ang)])
        z_min = 0.008 if name == "key" else 0.012
        center[2] = max(center[2] + rng.uniform(-0.002, 0.004) * ns, z_min)
        tilt = rng.uniform(0, np.radians(4 if name == "key" else 3 if name == "glass" else 8)) * ns
        tilt = (tilt * np.cos(ang), tilt * np.sin(ang))
        qg = _yaw_rot(_top_down(self._closing(s, name), tilt), rng.uniform(-0.06, 0.06) * ns)
        above = center + [0, 0, rng.uniform(0.06, 0.2)]
        start = center + [0, 0, rng.uniform(0.0, 0.012) * ns]
        if name == "glass":  # fragile: come all the way down first, close only once stopped (closing while still
            start = center.copy()  # moving down drags the glass onto the table, closing early lands on its rim)
        # a bar hanging 20 deg in the grasp reaches ~8 cm below it
        lift = center + [0, 0, {"bar": rng.uniform(0.11, 0.2), "nut": rng.uniform(0.12, 0.2)}.get(
            name, rng.uniform(0.08, 0.2))]
        hold = rng.uniform() < 0.4 * ns
        close_at = rng.choice(["pick_end", "pick_hold"] if hold else ["pick_start", "pick_end"],
                              p=[0.65, 0.35] if hold else [0.1, 0.9])
        if name == "glass":
            close_at = "pick_hold" if hold else "pick_end"
        tcp = (s.tcp_p[self.i], s.tcp_q[self.i])
        keys = [("initial", tcp[0], tcp[1], OPEN, 0, True),
                ("pick", above, qg, OPEN, 1.0, False),
                ("pick_start", start, qg, OPEN, 1.8, True),
                ("pick_end", center, qg, OPEN, rng.uniform(0.75, 1.25), True)]
        if hold:
            keys.append(("pick_hold", center, qg, OPEN, rng.uniform(0.1, 0.22), True))
        g = OPEN
        for j, k in enumerate(keys):
            g = CLOSED if k[0] == close_at else g
            keys[j] = (*k[:3], g, *k[4:])
        keys[-1] = (*keys[-1][:3], CLOSED, *keys[-1][4:])  # closed by the last grasp keyframe at the latest
        keys.append(("postpick", lift, _yaw_rot(qg, rng.uniform(-0.1, 0.1) * ns), CLOSED,
                     rng.uniform(0.75, 1.05), True))
        self._pick_z = p[2]
        self._grasp_z = center[2]  # TCP height of the grasp: with the object on the table, the contact height
        return Plan(keys, rng, self.scale, gates=[("pick", 0.04)])

    def _plan_move(self, s, name, obj_target, release, final_hold=False, lower=True):
        """Carry the grasped object so its center reaches obj_target (keeping the current grasp offset)."""
        rng, ns = self.rng, self.noise
        p, _, _ = self._obj(s, name)
        tcp_p, tcp_q = s.tcp_p[self.i], s.tcp_q[self.i]
        goal = obj_target + (tcp_p - p)
        q_goal = _yaw_rot(tcp_q, rng.uniform(-0.15, 0.15) * ns)
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True)]
        above = goal + [0, 0, rng.uniform(0.06, 0.16) if lower else 0.0]
        # one carry midpoint, pushed sideways, sometimes overshooting the drop point before coming back
        d = above - tcp_p
        alpha = rng.uniform(1.15, 1.35) if rng.uniform() < 0.35 else rng.uniform(0.3, 0.7)
        side = np.array([-d[1], d[0], 0]) / (np.linalg.norm(d[:2]) + 1e-6)
        mid = tcp_p + alpha * d + rng.choice([-1, 1]) * side * rng.uniform(0.02, 0.08) * ns
        mid[2] = max(tcp_p[2], above[2]) + rng.uniform(0.02, 0.08)
        keys.append(("carry", mid, _slerp(tcp_q, q_goal, min(alpha, 1.0)), CLOSED, 1.0, False))
        keys.append(("place", above, q_goal, CLOSED, 1.0, not lower))
        if lower:
            ang = rng.uniform(-np.pi, np.pi)
            side_in = goal + np.r_[rng.uniform(0.0, 0.02) * ns * np.array([np.cos(ang), np.sin(ang)]), 0.01]
            keys.append(("place_start", side_in, q_goal, CLOSED, 1.5, True))
            keys.append(("place_end", goal, q_goal, OPEN if release else CLOSED, rng.uniform(0.75, 1.1), True))
        if final_hold:
            keys.append(("final", keys[-1][1], q_goal, CLOSED, rng.uniform(0.5, 1.0), True))
        if release:
            keys.append(("postplace", goal + [0, 0, rng.uniform(0.06, 0.15)], q_goal, OPEN,
                         rng.uniform(0.8, 1.15), True))
        return Plan(keys, rng, self.scale, gates=[("place", 0.04)])

    def _random_spot(self, s, name):
        rng = self.rng
        p, _, _ = self._obj(s, name)
        others = [s.pose[n][0][self.i][:2] for n in s.pose if n != name]
        lo, hi = {"l_shape_tool": ((-0.3, -0.25), (-0.1, -0.05)), "key": ((-0.25, 0.1), (-0.1, 0.28)),
                  "bar": ((-0.2, 0.06), (-0.05, 0.22)), "sponge": ((-0.22, 0.1), (-0.08, 0.24)),
                  "glass": ((-0.18, 0.06), (-0.04, 0.22)),
                  "nut": ((-0.2, 0.08), (-0.12, 0.24))}.get(
            name, ((-0.12, -0.12), (0.12, 0.12)))
        for _ in range(50):
            xy = rng.uniform(lo, hi)
            if np.linalg.norm(xy - p[:2]) > 0.06 and all(np.linalg.norm(xy - o) > 0.1 for o in others):
                break
        return np.array([*xy, self._pick_z])

    def _plan_hook_pull(self, s):
        """Put the hammer head just behind the box, pull it towards the robot base."""
        rng, ns, u, i = self.rng, self.noise, self.u, self.i
        tp, tq, _ = self._obj(s, "l_shape_tool")
        cube = s.pose["cube"][0][i]
        tcp_p, tcp_q = s.tcp_p[i], s.tcp_q[i]
        rel_p = quat2mat(qinverse(tq)) @ (tcp_p - tp)  # TCP in the tool frame
        rel_q = qmult(qinverse(tq), tcp_q)
        tool_goal = cube + u.hook_offset().cpu().numpy()
        tool_goal[2] = self._pick_z
        # hook_offset assumes the spawn orientation (handle along +x): turn the tool back to it, whatever yaw it
        # picked up in the hand
        goal_q = _yaw_rot(np.array([1.0, 0, 0, 0]), rng.uniform(-0.03, 0.03) * ns)
        hook = tool_goal + quat2mat(goal_q) @ rel_p
        hook_q = qmult(goal_q, rel_q)
        pull = max(float(cube[0] - u.agent.robot.pose.p[i, 0].item()) - 0.45, 0.2) + rng.uniform(0.0, 0.06)
        end = hook - [pull, rng.uniform(-0.02, 0.02) * ns, 0]
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True),
                ("above_hook", hook + [0, 0, rng.uniform(0.08, 0.14)], hook_q, CLOSED, 1.2, True),
                ("hook", hook, hook_q, CLOSED, 1.0, True)]
        if rng.uniform() < 0.4 * ns:
            keys.append(("hook_hold", hook, hook_q, CLOSED, rng.uniform(0.1, 0.3), True))
        keys.append(("pull", end, hook_q, CLOSED, 2.0, True))
        keys.append(("final", end, hook_q, CLOSED, 0.5, True))
        return Plan(keys, rng, self.scale, gates=[("above_hook", 0.04)], curve=False)

    # ---------------------------------------------------------------- InsertKey
    def _key_goal(self, depth):
        """TCP-independent key pose (p, q) with the blade on the keyway axis, tip `depth` below the mouth
        (precision_expert.key_goal)."""
        hp = self.u.keyhole_pose.p[self.i].cpu().numpy()
        Rh = quat2mat(self.u.keyhole_pose.q[self.i].cpu().numpy())
        L = self.u.HEAD_HALF[0] + self.u.BLADE_LEN
        R = np.stack([-Rh[:, 0], -Rh[:, 1], Rh[:, 2]], 1)
        return hp + Rh[:, 0] * (L - depth), mat2quat(R)

    def _tcp_for_key(self, s, key_p, key_q, d_pos=np.zeros(3), d_rot=np.zeros(3)):
        """TCP pose that puts the key at (key_p, key_q) with the current grasp, perturbed by d_pos (world) and a small
        rotation d_rot (axis-angle, world)."""
        p, q, R = self._obj(s, "key")
        rel_p = R.T @ (s.tcp_p[self.i] - p)
        rel_q = qmult(qinverse(q), s.tcp_q[self.i])
        ang = np.linalg.norm(d_rot)
        dq = np.r_[np.cos(ang / 2), np.sin(ang / 2) * d_rot / ang] if ang > 1e-9 else np.array([1.0, 0, 0, 0])
        kq = qmult(dq, key_q)
        return key_p + quat2mat(kq) @ rel_p + d_pos, qmult(kq, rel_q)

    def _plan_orient(self, s):
        """Carry the key over the lock and turn it blade-down: first turn the wrist (still pointing down), then tilt
        forward; a single combined rotation sends the arm's local IK into joint limits."""
        rng, ns = self.rng, self.noise
        tcp_p, tcp_q = s.tcp_p[self.i], s.tcp_q[self.i]
        kp, kq = self._key_goal(-rng.uniform(0.03, 0.07))
        hp, hq = self._tcp_for_key(s, kp, kq, d_pos=np.r_[rng.normal(0, 0.006 * ns, 2), rng.uniform(-0.005, 0.01)],
                                   d_rot=rng.normal(0, np.radians(3) * ns, 3))
        y_final = quat2mat(hq)[:, 1]
        turn_p = hp + np.array([-rng.uniform(0.0, 0.05), rng.uniform(-0.03, 0.03), rng.uniform(0.04, 0.09)])
        turn_q = _yaw_rot(_top_down(y_final, (rng.normal(0, np.radians(4) * ns), 0.0)), 0.0)
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True),
                ("turn", turn_p, turn_q, CLOSED, rng.uniform(1.2, 1.8), False),
                ("tilt", hp, hq, CLOSED, rng.uniform(1.0, 1.5), True)]
        if rng.uniform() < 0.4 * ns:
            keys.append(("tilt_hold", hp, hq, CLOSED, rng.uniform(0.1, 0.3), True))
        return Plan(keys, rng, self.scale, gates=[("tilt", 0.03)])

    def _plan_insert(self, s):
        """Re-aim the tip over the mouth from the key's current pose in the hand (looking at it), then push down."""
        rng, ns = self.rng, self.noise
        tcp_p, tcp_q = s.tcp_p[self.i], s.tcp_q[self.i]
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True)]
        depth_now = float(self.u._tip_in_keyhole()[0][self.i])
        if depth_now > -0.01:  # resting on the plug or partly in after a miss: back out first
            bp, bq = self._tcp_for_key(s, *self._key_goal(-0.025))
            keys.append(("back", bp, bq, CLOSED, 0.8, True))
        err = rng.normal(0, 0.0007 * ns, 2)  # residual human aiming error in the keyway plane
        Rh = quat2mat(self.u.keyhole_pose.q[self.i].cpu().numpy())
        d_lat = Rh[:, 1] * err[0] + Rh[:, 2] * err[1]
        ap, aq = self._tcp_for_key(s, *self._key_goal(-rng.uniform(0.006, 0.015)), d_pos=d_lat,
                                   d_rot=rng.normal(0, np.radians(0.6) * ns, 3))
        keys.append(("aim", ap, aq, CLOSED, rng.uniform(0.9, 1.4), True))
        if rng.uniform() < 0.5 * ns:
            keys.append(("aim_hold", ap, aq, CLOSED, rng.uniform(0.1, 0.3), True))
        # stop a few mm before the head meets the cap: pressing the head onto it makes the key slip in the fingers
        pp, pq = self._tcp_for_key(s, *self._key_goal(self.u.BLADE_LEN - rng.uniform(0.003, 0.007)),
                                   d_pos=d_lat * rng.uniform(0.0, 1.0))
        # push in two parts: enter 1 cm, then the rest; a human feels a blocked key and stops pushing, here the
        # entry keyframe is a gate (the plan clock waits while the TCP is held back) and _blocked ends the push
        ep, eq = self._tcp_for_key(s, *self._key_goal(0.01), d_pos=d_lat * 0.5)
        keys.append(("enter", ep, eq, CLOSED, rng.uniform(0.6, 0.9), True))
        keys.append(("push", pp, pq, CLOSED, rng.uniform(1.0, 1.6), True))
        keys.append(("final", pp, pq, CLOSED, 0.5, True))
        return Plan(keys, rng, self.scale, gates=[("aim", 0.004), ("enter", 0.004)], curve=False,
                    abort=("enter", int(rng.integers(5, 12))))

    def _plan_turn(self, s):
        """Turn the inserted key counterclockwise (seen from above) about the keyway axis until the lock's stop: the
        wrist turns past the plug's 90 deg, since the blade has some play in the keyway (the episode ends at the
        first success, i.e. once the plug passes SUCCESS_TURN)."""
        rng, ns = self.rng, self.noise
        tcp_p, tcp_q = s.tcp_p[self.i], s.tcp_q[self.i]
        axis = self.u.keyhole_pose.p[self.i].cpu().numpy()
        total = self.u.TURN_LIMIT + np.radians(rng.uniform(30, 45)) - float(self.u.turn_angle[self.i])
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True)]
        if rng.uniform() < 0.4 * ns:
            keys.append(("turn_hold", tcp_p, tcp_q, CLOSED, rng.uniform(0.1, 0.3), True))
        n = 4
        for k in range(1, n + 1):
            a = total * k / n
            dq = np.array([np.cos(a / 2), 0, 0, np.sin(a / 2)])
            p = axis + quat2mat(dq) @ (tcp_p - axis) + np.r_[rng.normal(0, 0.001 * ns, 2), 0]
            keys.append((f"turn_{k}", p, qmult(dq, tcp_q), CLOSED, rng.uniform(0.45, 0.7), k == n))
        keys.append(("final", keys[-1][1], keys[-1][2], CLOSED, 0.5, True))
        return Plan(keys, rng, self.scale, curve=False)

    # ---------------------------------------------------------------- SlidePuck
    def _plan_strike(self, s):
        """Line up behind the puck, then one stroke through it toward the target at the speed the demonstrator judges
        right for the distance, and stop."""
        rng, ns, u, i = self.rng, self.noise, self.u, self.i
        puck = s.pose["puck"][0][i]
        goal = u.goal_site.pose.p[i].cpu().numpy()
        d = goal[:2] - puck[:2]
        dist = float(np.linalg.norm(d))
        ang = np.arctan2(d[1], d[0]) + rng.normal(0, np.radians(1.0) * ns)  # aiming error
        dirn = np.array([np.cos(ang), np.sin(ang), 0.0])
        # speed for the distance (the demonstrator's practised feel) + a human speed error
        v = (dist + STRIKE_D0) / STRIKE_K * (1 + rng.normal(0, 0.04 * ns))
        v = float(np.clip(v, *STRIKE_SPEED))
        if self.v_override is not None:
            v = self.v_override
        self._strike_v = v
        R = u.PUCK_RADIUS + 0.012  # TCP to the leading finger's outer face
        z = puck[2] + rng.uniform(-0.002, 0.002)
        # fingers closing along the stroke: the leading finger's flat outer face hits the puck, so the impulse stays
        # along the stroke even when the contact is a few mm off the puck's center (a rounded edge would deflect it)
        closing = dirn.copy()
        y = quat2mat(s.tcp_q[i])[:, 1]
        qs = _top_down(closing if closing @ y >= 0 else -closing)
        windup = puck - dirn * (R + rng.uniform(0.004, 0.01))  # the finger face just behind the puck
        windup[2] = z
        tcp = (s.tcp_p[i], s.tcp_q[i])
        approach = Plan([("initial", tcp[0], tcp[1], CLOSED, 0, True),
                         ("above", windup - dirn * 0.03 + [0, 0, rng.uniform(0.05, 0.1)], qs, CLOSED, 1.2, True),
                         ("behind", windup - dirn * 0.03, qs, CLOSED, 0.9, True),
                         ("windup", windup, qs, CLOSED, 0.6, True),
                         ("aim_hold", windup, qs, CLOSED, rng.uniform(0.2, 0.5), True)],
                        rng, self.scale, gates=[("behind", 0.004), ("windup", 0.003)], curve=False)
        # shove: from touching the puck, accelerate it over `push` to v, then stop the hand short (the puck slides on at
        # the hand's speed): no impact, so the release speed is the hand's speed
        push, brk = rng.uniform(0.07, 0.10), 0.04
        segs, x, vel = [], 0.0, 0.0
        a_up = v ** 2 / (2 * push)
        while x < push:
            vel = min(v, vel + a_up * DT)
            x += vel * DT
            segs.append(x)
        a_dn = v ** 2 / (2 * brk)
        while vel > 0:
            vel = max(0.0, vel - a_dn * DT)
            x += vel * DT
            segs.append(x)
        segs += [x] * int(rng.integers(25, 40))  # stay down and watch the puck slide
        P = [windup + dirn * xx for xx in segs]
        self._stroke = (approach, Traj(P, [qs] * len(P), [CLOSED] * len(P)))
        return approach

    # ---------------------------------------------------------------- PushTee
    def _tee_candidates(self):
        """Push points on the T's outline (its frame): (point, inward normal), every ~1 cm, away from corners."""
        if getattr(self.u, "_tee_cands", None) is None:
            (bx, by), (bhx, bhy) = self.u.BAR
            (sx, sy), (shx, shy) = self.u.STEM
            edges = [  # (start, end, inward normal)
                ((bx - bhx, by - bhy), (bx + bhx, by - bhy), (0, 1)),  # bar bottom
                ((bx - bhx, by - bhy), (bx - bhx, by + bhy), (1, 0)),  # bar left end
                ((bx + bhx, by - bhy), (bx + bhx, by + bhy), (-1, 0)),  # bar right end
                ((bx - bhx, by + bhy), (sx - shx, by + bhy), (0, -1)),  # bar top, left of the stem
                ((sx + shx, by + bhy), (bx + bhx, by + bhy), (0, -1)),  # bar top, right of the stem
                ((sx - shx, sy - shy), (sx - shx, sy + shy), (1, 0)),  # stem left side
                ((sx + shx, sy - shy), (sx + shx, sy + shy), (-1, 0)),  # stem right side
                ((sx - shx, sy + shy), (sx + shx, sy + shy), (0, -1)),  # stem end
            ]
            pts = []
            for a, b, nrm in edges:
                a, b = np.array(a), np.array(b)
                L = np.linalg.norm(b - a)
                for t in np.arange(0.012, L - 0.011, 0.01):
                    pts.append((a + (b - a) * t / L, np.array(nrm, float)))
            self.u._tee_cands = pts
        return self.u._tee_cands

    def _plan_push(self, s):
        """One push: pick the outline point whose push best moves the T toward its target pose (quasi-static: a push
        along inward normal n at r translates along n and turns by (r x n) / c^2), go there from above, push a
        distance that scales with the remaining error, back off."""
        rng, ns, u, i = self.rng, self.noise, self.u, self.i
        tp, tq, R = self._obj(s, "tee")
        gp, gq = u.goal_tee.pose.p[i].cpu().numpy(), u.goal_tee.pose.q[i].cpu().numpy()
        yaw = np.arctan2(R[1, 0], R[0, 0])
        Rg = quat2mat(gq)
        e_th = (np.arctan2(Rg[1, 0], Rg[0, 0]) - yaw + np.pi) % (2 * np.pi) - np.pi
        e_p = gp[:2] - tp[:2]
        c = 0.07  # characteristic length of the T (radius of gyration)
        D = np.r_[e_p, c * e_th]
        dn = np.linalg.norm(D)
        R2 = R[:2, :2]
        scores = []
        for r, nrm in self._tee_candidates():
            rw, nw = R2 @ r, R2 @ nrm
            tw = np.r_[nw, (rw[0] * nw[1] - rw[1] * nw[0]) / c]
            scores.append(tw @ D / (np.linalg.norm(tw) * dn + 1e-9))
        order = np.argsort(scores)[::-1]
        k = order[min(int(rng.integers(0, 3)), len(order) - 1)] if ns > 0.5 else order[0]  # a human picks one of the best
        r, nrm = self._tee_candidates()[k]
        contact = tp[:2] + R2 @ r
        nw = R2 @ nrm
        nw = nw / np.linalg.norm(nw)
        push = float(np.clip(0.9 * dn * max(scores[k], 0.3), 0.008, 0.05)) * rng.uniform(0.8, 1.1)
        face = 0.012  # TCP to the leading finger's outer face
        z = rng.uniform(0.012, 0.02)
        y = quat2mat(s.tcp_q[i])[:, 1]
        cl = np.r_[nw, 0.0]
        q = _top_down(cl if cl @ y >= 0 else -cl)
        pre = np.r_[contact - nw * (face + rng.uniform(0.02, 0.03)), z]
        start = np.r_[contact - nw * (face + 0.003), z]
        end = np.r_[contact + nw * (push - face), z]
        tcp_p, tcp_q = s.tcp_p[i], s.tcp_q[i]
        safe = max(tcp_p[2], 0.07)
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True)]
        if tcp_p[2] < 0.06:  # back off and up first
            keys.append(("up", tcp_p + [0, 0, 0.07 - tcp_p[2]], tcp_q, CLOSED, 0.5, True))
        keys += [("above", np.r_[pre[:2], safe], q, CLOSED, 1.0, True),
                 ("pre", pre, q, CLOSED, 0.7, True),
                 ("start", start, q, CLOSED, 0.5, True),
                 ("push", end, q, CLOSED, rng.uniform(0.8, 1.2) * max(push / 0.03, 0.5), True),
                 ("back", end - np.r_[nw * 0.015, 0], q, CLOSED, 0.4, True)]
        return Plan(keys, rng, self.scale, gates=[("pre", 0.006)], curve=False)

    # ---------------------------------------------------------------- AssembleNut
    def _tcp_for_obj(self, s, name, obj_p, obj_q):
        """TCP pose that puts `name` at (obj_p, obj_q) with the current grasp."""
        p, q, R = self._obj(s, name)
        rel_p = R.T @ (s.tcp_p[self.i] - p)
        rel_q = qmult(qinverse(q), s.tcp_q[self.i])
        return obj_p + quat2mat(obj_q) @ rel_p, qmult(obj_q, rel_q)

    def _nut_goal_q(self, s):
        """Nut orientation to carry it in: flat, handle toward the robot (within +-60 deg of -x; with the handle
        pointing away the hand would sit beyond the Panda's reach), as close to its current yaw as allowed."""
        _, _, R = self._obj(s, "nut")
        yaw = np.arctan2(R[1, 0], R[0, 0])
        off = (yaw - np.pi + np.pi) % (2 * np.pi) - np.pi
        yaw_goal = np.pi + np.clip(off, -np.pi / 3, np.pi / 3) + self.rng.normal(0, 0.05 * self.noise)
        return np.array([np.cos(yaw_goal / 2), 0, 0, np.sin(yaw_goal / 2)])

    def _plan_over_peg(self, s):
        """Carry the nut high over the peg's top (clear of it), turned handle-toward-robot, and hover there."""
        rng, ns, u, i = self.rng, self.noise, self.u, self.i
        tcp_p, tcp_q = s.tcp_p[i], s.tcp_q[i]
        peg = u.peg.pose.p[i].cpu().numpy()
        gq = self._nut_goal_q(s)
        hover = peg + [0, 0, u.PEG_HEIGHT + rng.uniform(0.025, 0.045)]
        hover[:2] += rng.normal(0, 0.006 * ns, 2)
        hp, hq = self._tcp_for_obj(s, "nut", hover, gq)
        high = hp + [0, 0, rng.uniform(0.03, 0.06)]
        mid = 0.5 * (tcp_p + high)
        mid[2] = max(tcp_p[2], high[2]) + rng.uniform(0.0, 0.03)
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True),
                ("carry", mid, _slerp(tcp_q, hq, 0.5), CLOSED, 1.0, False),
                ("high", high, hq, CLOSED, 1.0, True),
                ("hover", hp, hq, CLOSED, 0.8, True)]
        if rng.uniform() < 0.4 * ns:
            keys.append(("hover_hold", hp, hq, CLOSED, rng.uniform(0.1, 0.3), True))
        return Plan(keys, rng, self.scale, gates=[("hover", 0.01)], curve=False)

    def _plan_lower_nut(self, s):
        """Re-aim the ring over the peg from the nut's actual pose in the hand, then slide it down and let go."""
        rng, ns, u, i = self.rng, self.noise, self.u, self.i
        tcp_p, tcp_q = s.tcp_p[i], s.tcp_q[i]
        peg = u.peg.pose.p[i].cpu().numpy()
        _, nq, _ = self._obj(s, "nut")
        # level the nut (keep its yaw)
        R = quat2mat(nq)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        lq = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        err = rng.normal(0, 0.003 * ns, 2)
        aim = peg + [err[0], err[1], u.PEG_HEIGHT + rng.uniform(0.01, 0.02)]
        ap, aq = self._tcp_for_obj(s, "nut", aim, lq)
        down = peg + [0, 0, u.NUT_HALF_THICK + rng.uniform(0.005, 0.015)]
        dp, dq = self._tcp_for_obj(s, "nut", down, lq)
        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True),
                ("aim", ap, aq, CLOSED, rng.uniform(0.8, 1.2), True),
                ("down", dp, dq, CLOSED, rng.uniform(2.0, 2.8), True),
                ("release", dp, dq, OPEN, rng.uniform(0.5, 0.8), True),
                ("retreat", dp + [0, 0, rng.uniform(0.06, 0.12)], dq, OPEN, 0.8, True)]
        return Plan(keys, rng, self.scale, gates=[("aim", 0.006)], curve=False)

    # ---------------------------------------------------------------- PlaceFragile
    def _plan_place_gently(self, s):
        """Carry the glass over the coaster, then come down in slowing stages (hover, just above, touching) and only
        then open the hand: a careful person's placement of something fragile."""
        rng, ns, i = self.rng, self.noise, self.i
        p, _, _ = self._obj(s, "glass")
        tcp_p, tcp_q = s.tcp_p[i], s.tcp_q[i]
        rest = self.u.coaster_top[i].cpu().numpy() + [0, 0, self.u.GLASS_HALF_H]
        rest[:2] += rng.normal(0, 0.004 * ns, 2)
        off = tcp_p - p
        q_goal = _yaw_rot(tcp_q, rng.uniform(-0.1, 0.1) * ns)

        def at(dz):
            return rest + [0, 0, dz] + off

        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True),
                ("carry", at(rng.uniform(0.08, 0.14)), q_goal, CLOSED, 1.6, True),
                ("hover", at(rng.uniform(0.02, 0.03)), q_goal, CLOSED, 0.9, True),
                ("near", at(rng.uniform(0.004, 0.008)), q_goal, CLOSED, rng.uniform(0.9, 1.3), True),
                ("touch", at(rng.uniform(-0.001, 0.0015) + self.place_drop), q_goal, CLOSED, rng.uniform(0.9, 1.3), True),
                ("release", at(rng.uniform(-0.001, 0.0015) + self.place_drop), q_goal, OPEN, rng.uniform(0.6, 0.9), True),
                ("retreat", at(rng.uniform(0.08, 0.14)), q_goal, OPEN, 1.0, True)]
        return Plan(keys, rng, self.scale, gates=[("hover", 0.01), ("near", 0.004)], curve=True)

    # ---------------------------------------------------------------- WipeTable
    def _plan_wipe(self, s, extra_press=0.0):
        """Turn the sponge's long side along x, press it down on the dirt and wipe along y over the patch in two
        lanes (there and back), then lift. The press comes from aiming the hand below the height at which it held
        the sponge on the table."""
        rng, ns, u, i = self.rng, self.noise, self.u, self.i
        p, q, R = self._obj(s, "sponge")
        tcp_p, tcp_q = s.tcp_p[i], s.tcp_q[i]
        phi = np.arctan2(R[1, 0], R[0, 0])
        phi = (phi + np.pi / 2) % np.pi - np.pi / 2  # long axis direction, either sign
        yaw = -phi + rng.normal(0, np.radians(3) * ns)
        qw = _yaw_rot(tcp_q, yaw)
        c, sn = np.cos(yaw), np.sin(yaw)
        off = p - tcp_p
        off = np.array([c * off[0] - sn * off[1], sn * off[0] + c * off[1], off[2]])  # sponge center from the TCP
        pc = u.patch_center[i].cpu().numpy()
        nx, ny = u.CELLS
        hx = (nx - 1) / 2 * u.CELL
        hy = (ny - 1) / 2 * u.CELL
        press = rng.uniform(0.006, 0.012) + extra_press
        z = self._grasp_z - press
        margin = u.SPONGE_HALF[1] + rng.uniform(0.01, 0.025)
        lanes = [pc[0] - hx / 2 + rng.normal(0, 0.004 * ns), pc[0] + hx / 2 + rng.normal(0, 0.004 * ns)]
        if rng.uniform() < 0.5:
            lanes = lanes[::-1]
        y0, y1 = pc[1] - hy - margin, pc[1] + hy + margin
        if rng.uniform() < 0.5:
            y0, y1 = y1, y0

        def tcp_at(x, y, zz):
            return np.array([x, y, zz]) - np.r_[off[:2], 0.0]

        keys = [("initial", tcp_p, tcp_q, CLOSED, 0, True),
                ("above", tcp_at(lanes[0], y0, z + press + rng.uniform(0.04, 0.08)), qw, CLOSED, 1.5, True),
                ("touch", tcp_at(lanes[0], y0, z + press + 0.01), qw, CLOSED, 0.8, True),
                ("press", tcp_at(lanes[0], y0, z), qw, CLOSED, 0.5, True),
                ("wipe_1", tcp_at(lanes[0], y1, z), qw, CLOSED, rng.uniform(1.6, 2.4), True),
                ("shift", tcp_at(lanes[1], y1, z), qw, CLOSED, rng.uniform(0.8, 1.2), True),
                ("wipe_2", tcp_at(lanes[1], y0, z), qw, CLOSED, rng.uniform(1.6, 2.4), True),
                ("lift", tcp_at(lanes[1], y0, z + press + rng.uniform(0.05, 0.1)), qw, CLOSED, 0.8, True)]
        return Plan(keys, rng, self.scale, gates=[("touch", 0.006)], curve=False)

    # ---------------------------------------------------------------- BalanceBar
    def _bar_axis(self, s):
        """Bar's long axis, horizontal and normalized."""
        _, _, R = self._obj(s, "bar")
        x = R[:, 0].copy()
        x[2] = 0
        return x / (np.linalg.norm(x) + 1e-9)

    def _estimate_com(self, s):
        """The demonstrator's guess of the center of mass along the bar (from how it hangs / feels when lifted): the
        true value plus a human error."""
        return float(self.u.com_x[self.i]) + self.rng.normal(0, 0.005 * self.noise)

    def _plan_balance(self, s):
        """Set the bar on the post with the (estimated) center of mass over it and let go."""
        p, _, R = self._obj(s, "bar")
        top = self.u.post_top[self.i].cpu().numpy()
        target = top + [0, 0, self.u.BAR_HALF[2] + 0.004]
        target[:2] -= self._bar_axis(s)[:2] * self._com_est
        return self._plan_move(s, "bar", target, release=True)

    def _next(self, s):
        """Finish the current subtask (grasp check / retry) and plan the next one."""
        if self._kind == "pick" and self.plan is not None:
            name = self._name
            p, _, R = self._obj(s, name)
            ok = bool(s.grasped[name][self.i]) and p[2] > self._pick_z + 0.02
            self.segments[-1]["success"] = bool(ok)
            if not ok and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                self.queue.appendleft(("pick", name))
            elif ok and name == "bar" and self.queue and self.queue[0][0] == "balance":
                # lifted: judge where the weight is; too far from the hand -> put the bar down, grasp it there
                self._com_est = self._estimate_com(s)
                held_x = float((R.T @ (s.tcp_p[self.i] - p))[0])
                if abs(self._com_est - held_x) > 0.012 and self.regrasps < 2:
                    self.regrasps += 1
                    self._grasp_x = self._com_est
                    self.queue.extendleft([("pick", "bar"), ("put_down", "bar")])
        if self._kind == "push" and self.plan is not None:
            ok = bool(self.u.evaluate()["success"][self.i])
            self.segments[-1]["success"] = ok
            if not ok:  # look again and push again (the episode's step limit ends it)
                self.noise = max(self.noise * 0.95, 0.3)
                self.queue.appendleft(("push", "tee"))
        if self._kind == "lower_nut" and self.plan is not None:
            ev = self.u.evaluate()
            ok = bool(ev["success"][self.i])
            self.segments[-1]["success"] = ok
            if not ok and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                held = bool(s.grasped["nut"][self.i])
                self.queue.extendleft([("lower_nut", "nut"), ("over_peg", "nut")] + ([] if held else [("pick", "nut")]))
        if self._kind == "place_gently" and self.plan is not None:
            ev = self.u.evaluate()
            ok = bool(ev["success"][self.i])
            self.segments[-1]["success"] = ok
            self.segments[-1]["impact"] = float(ev["impact_speed"][self.i])
            if not ok and not bool(ev["broken"][self.i]) and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                held = bool(s.grasped["glass"][self.i])
                self.queue.extendleft([("place_gently", "glass")] + ([] if held else [("pick", "glass")]))
        if self._kind == "wipe" and self.plan is not None:
            ok = bool(self.u.evaluate()["success"][self.i])
            self.segments[-1]["success"] = ok
            if not ok and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                held = bool(s.grasped["sponge"][self.i])
                self.queue.extendleft([("wipe_again", "sponge")] + ([] if held else [("pick", "sponge")]))
        if self._kind == "strike" and self.plan is not None:
            if self._stroke is not None:  # approach done: the stroke follows (no gate inside it: speed matters)
                self.plan, self._stroke = self._stroke[1], None
                return
            ev = self.u.evaluate()
            self.segments[-1]["success"] = bool(ev["success"][self.i])
            self.segments[-1]["speed"] = self._strike_v
        if self._kind == "balance" and self.plan is not None:
            ok = bool(self.u.evaluate()["success"][self.i]) or bool(self.u.evaluate()["balanced_now"][self.i])
            self.segments[-1]["success"] = ok
            if not ok and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                self._grasp_x = self._estimate_com(s)
                self.queue.extendleft([("balance", "bar"), ("pick", "bar")])  # extendleft reverses: pick first
        if self._kind == "hook_pull" and self.plan is not None:
            cube, base = s.pose["cube"][0][self.i], self.u.agent.robot.pose.p[self.i].cpu().numpy()
            ok = np.linalg.norm(cube[:2] - base[:2]) < 0.6  # the task's success radius
            self.segments[-1]["success"] = bool(ok)
            if not ok and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                tool_held = bool(s.grasped["l_shape_tool"][self.i])
                self.queue.extendleft([("hook_pull", "l_shape_tool")] + ([] if tool_held else [("pick", "l_shape_tool")]))
        if self._kind in ("insert", "turn") and self.plan is not None:
            ev = self.u.evaluate()
            inserted = bool(ev["is_inserted"][self.i])
            ok = bool(ev["success"][self.i]) if self._kind == "turn" else inserted
            self.segments[-1]["success"] = ok
            if not ok and self.retries < MAX_RETRIES:
                self.retries += 1
                self.noise *= 0.75
                held = bool(s.grasped["key"][self.i])
                if self._kind == "turn" and inserted:  # the key stayed in: turn again from here
                    self.queue.appendleft(("turn", "key"))
                else:  # re-insert (re-pick first if the key was dropped); the queued turn follows
                    if self._kind == "turn":
                        self.queue.appendleft(("turn", "key"))
                    self.queue.extendleft([("insert", "key")] + ([] if held else [("orient", "key"), ("pick", "key")]))
        if not self.queue:
            self.plan, self._kind = None, None
            return
        self._kind, self._name = self.queue.popleft()
        kind, name = self._kind, self._name
        if kind == "pick":
            self.plan = self._plan_pick(s, name)
        elif kind == "put_random":
            self.plan = self._plan_move(s, name, self._random_spot(s, name), release=True)
        elif kind == "carry_to_goal":
            self.plan = self._plan_move(s, name, self.u.goal_site.pose.p[self.i].cpu().numpy(), release=False,
                                        final_hold=True, lower=False)
        elif kind == "stack":
            dz = float(self.u._daily_half["cubeA"][2] + self.u._daily_half["cubeB"][2]) + 0.005
            self.plan = self._plan_move(s, name, s.pose["cubeB"][0][self.i] + [0, 0, dz], release=True)
        elif kind == "hook_pull":
            self.plan = self._plan_hook_pull(s)
        elif kind == "orient":
            self.plan = self._plan_orient(s)
        elif kind == "insert":
            self.plan = self._plan_insert(s)
        elif kind == "turn":
            self.plan = self._plan_turn(s)
        elif kind == "put_down":  # straight down where it is
            p, _, _ = self._obj(s, name)
            self.plan = self._plan_move(s, name, np.array([p[0], p[1], self._pick_z + 0.003]), release=True)
        elif kind == "balance":
            self.plan = self._plan_balance(s)
        elif kind == "wipe":
            self.plan = self._plan_wipe(s)
        elif kind == "push":
            self.plan = self._plan_push(s)
        elif kind == "over_peg":
            self.plan = self._plan_over_peg(s)
        elif kind == "lower_nut":
            self.plan = self._plan_lower_nut(s)
        elif kind == "place_gently":
            self.plan = self._plan_place_gently(s)
        elif kind == "wipe_again":  # press harder this time
            self._kind = "wipe"
            self.plan = self._plan_wipe(s, extra_press=0.004 * self.retries)
        elif kind == "strike":
            self.plan = self._plan_strike(s)
        self.segments.append(dict(kind=kind, object=name, start=int(self._t), success=None))

    def act(self, s, t):
        """Target TCP pose and gripper command for control step t."""
        self._t = t
        if self.plan is None or self.plan.done:
            if self.plan is not None:
                self.hold = (self.plan.p[-1], self.plan.q[-1], self.plan.g[-1])
            self._next(s)
        if self.plan is None:  # nothing left: hold the last target
            return self.hold
        return self.plan.step(s.tcp_p[self.i])

    def metadata(self):
        return dict(speed=float(1 / self.scale), mistake=self.mistake, retries=self.retries,
                    regrasps=self.regrasps, segments=self.segments)


def track(u, P, Q, G):
    """pd_ee_delta_pose action steering the TCP from its current pose to the target (batched torch)."""
    dev = u.device
    P, Q, G = (torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev) for x in (P, Q, G))
    pose = u.agent.tcp.pose
    dp = (P - pose.p) / POS_SCALE
    # the controller turns the TCP by the inverse of its XYZ-euler rotation action (measured on CPU and GPU PhysX),
    # so command the rotation taking the target to the current orientation
    R = rc.quaternion_to_matrix(pose.q) @ rc.quaternion_to_matrix(Q).transpose(1, 2)
    dr = rc.matrix_to_euler_angles(R, "XYZ") / ROT_SCALE
    dp = dp / dp.abs().amax(1, keepdim=True).clamp(min=1)
    dr = dr / dr.abs().amax(1, keepdim=True).clamp(min=1)
    return torch.cat([dp, dr, G[:, None]], 1)
