"""Registered everyday-object task variants: `<Task>Daily-v1`.

Each env is (RealismMixin, DailyMixin, task override, stock task). Overrides only replace the size constants that
the stock success checks / dense rewards hard-code for 4 cm cubes, using the swapped objects' true half extents.
Pass realism="A" (sim/train, default) or realism="G" (fake real/eval) to gym.make.
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import daily  # noqa: E402
from mani_skill.envs.tasks.tabletop.lift_peg_upright import LiftPegUprightEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.pick_cube import PickCubeEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.place_sphere import PlaceSphereEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.pull_cube import PullCubeEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.pull_cube_tool import PullCubeToolEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.push_cube import PushCubeEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.roll_ball import RollBallEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.stack_cube import StackCubeEnv  # noqa: E402
from mani_skill.utils.geometry import rotation_conversions  # noqa: E402
from mani_skill.utils.registration import REGISTERED_ENVS, register_env  # noqa: E402
from mani_skill.utils.structs.pose import Pose  # noqa: E402
from realism import RealismMixin  # noqa: E402

# Plum resting in the 0.6x bowl: bowl inner-bottom surface (-0.0142, ray cast on the collision mesh) + plum half height
PLUM_IN_BOWL_Z = -0.0142 + 0.0201
# Hammer (0.8x, handle end at origin) measured from its collision mesh
HAMMER_HEAD_INNER_X = 0.165 * 0.8 / 0.65
HAMMER_HANDLE_HALF_W = 0.0125 * 0.8 / 0.65
HAMMER_HANDLE_Y = -0.0035 * 0.8 / 0.65
HOOK_GAP = 0.02  # clearance between the box's far face (yaw-aware) and the hammer head


def _half(env, name):
    return torch.tensor(env._daily_half[name], device=env.device, dtype=torch.float32)


class PushCubeOverride(PushCubeEnv):
    def compute_dense_reward(self, obs, action, info):
        hx = _half(self, "cube")[0]
        tcp_push_pos = self.obj.pose.p.clone()
        tcp_push_pos[:, 0] -= hx + 0.005
        tcp_to_push_pose_dist = torch.linalg.norm(tcp_push_pos - self.agent.tcp.pose.p, axis=1)
        reward = 1 - torch.tanh(5 * tcp_to_push_pose_dist)
        reached = tcp_to_push_pose_dist < 0.01
        obj_to_goal_dist = torch.linalg.norm(self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1)
        place_reward = 1 - torch.tanh(5 * obj_to_goal_dist)
        reward += place_reward * reached
        z_reward = 1 - torch.tanh(5 * torch.abs(self.obj.pose.p[..., 2] - self.cube_half_size))
        reward += place_reward * z_reward * reached
        reward[info["success"]] = 4
        return reward


class PullCubeOverride(PullCubeEnv):
    def compute_dense_reward(self, obs, action, info):
        hx = _half(self, "cube")[0]
        tcp_pull_pos = self.obj.pose.p.clone()
        tcp_pull_pos[:, 0] += hx + 2 * 0.005
        tcp_to_pull_pose_dist = torch.linalg.norm(tcp_pull_pos - self.agent.tcp.pose.p, axis=1)
        reward = 1 - torch.tanh(5 * tcp_to_pull_pose_dist)
        reached = tcp_to_pull_pose_dist < 0.01
        obj_to_goal_dist = torch.linalg.norm(self.obj.pose.p[..., :2] - self.goal_region.pose.p[..., :2], axis=1)
        reward += (1 - torch.tanh(5 * obj_to_goal_dist)) * reached
        reward[info["success"]] = 3
        return reward


class StackCubeOverride(StackCubeEnv):
    """Box A on box B: A's center over B's top face, resting at B height + A height."""

    def _stack_offset_z(self):
        return _half(self, "cubeA")[2] + _half(self, "cubeB")[2]

    def evaluate(self):
        offset = self.cubeA.pose.p - self.cubeB.pose.p
        hb = _half(self, "cubeB")
        xy_flag = torch.linalg.norm(offset[..., :2], axis=1) <= torch.minimum(hb[0], hb[1])
        z_flag = torch.abs(offset[..., 2] - self._stack_offset_z()) <= 0.005
        is_cubeA_on_cubeB = xy_flag & z_flag
        is_cubeA_static = self.cubeA.is_static(lin_thresh=1e-2, ang_thresh=0.5)
        is_cubeA_grasped = self.agent.is_grasping(self.cubeA)
        return {
            "is_cubeA_grasped": is_cubeA_grasped,
            "is_cubeA_on_cubeB": is_cubeA_on_cubeB,
            "is_cubeA_static": is_cubeA_static,
            "success": is_cubeA_on_cubeB & is_cubeA_static & (~is_cubeA_grasped),
        }

    def compute_dense_reward(self, obs, action, info):
        tcp_pose = self.agent.tcp.pose.p
        cubeA_pos, cubeB_pos = self.cubeA.pose.p, self.cubeB.pose.p
        reward = 2 * (1 - torch.tanh(5 * torch.linalg.norm(tcp_pose - cubeA_pos, axis=1)))
        goal_xyz = torch.hstack([cubeB_pos[:, 0:2], (cubeB_pos[:, 2] + self._stack_offset_z())[:, None]])
        place_reward = 1 - torch.tanh(5.0 * torch.linalg.norm(goal_xyz - cubeA_pos, axis=1))
        reward[info["is_cubeA_grasped"]] = (4 + place_reward)[info["is_cubeA_grasped"]]
        gripper_width = (self.agent.robot.get_qlimits()[0, -1, 1] * 2).to(self.device)
        ungrasp_reward = torch.sum(self.agent.robot.get_qpos()[:, -2:], axis=1) / gripper_width
        ungrasp_reward[~info["is_cubeA_grasped"]] = 1.0
        v = torch.linalg.norm(self.cubeA.linear_velocity, axis=1)
        av = torch.linalg.norm(self.cubeA.angular_velocity, axis=1)
        static_reward = 1 - torch.tanh(v * 10 + av)
        reward[info["is_cubeA_on_cubeB"]] = (6 + (ungrasp_reward + static_reward) / 2.0)[info["is_cubeA_on_cubeB"]]
        reward[info["success"]] = 8
        return reward


class LiftPegUprightOverride(LiftPegUprightEnv):
    """Upright = some end's calibrated resting "up" vector within 0.08 rad of world z (TASKS[...]["rest_up"]).

    Scanned objects' end faces are not exactly perpendicular to their long axis (the marker rests ~2.2 deg off-axis,
    the sugar box 1.4 / 2.6 deg), and the stock |euler_XYZ[2]| test is gimbal-locked exactly at vertical, so we
    measure the calibrated rest-up vectors instead. Objects that can stand on either end list two vectors.
    """

    def _up_alignment(self):
        R = rotation_conversions.quaternion_to_matrix(self.peg.pose.q)
        ups = torch.tensor(self._daily["rest_up"], device=self.device, dtype=torch.float32)  # (k, 3)
        return (R @ ups.T)[:, 2, :].max(dim=-1).values

    def evaluate(self):
        is_peg_upright = self._up_alignment() > np.cos(0.08)
        close_to_table = torch.abs(self.peg.pose.p[:, 2] - self.peg_half_length) < 0.005
        return {"is_peg_upright": is_peg_upright, "close_to_table": close_to_table,
                "success": is_peg_upright & close_to_table}

    def compute_dense_reward(self, obs, action, info):
        reward = self._up_alignment().clamp(min=0)  # signed per end: an end that cannot stand earns nothing
        reward += 1 - torch.tanh(5 * torch.abs(self.peg.pose.p[:, 2] - self.peg_half_length))
        to_grip_dist = torch.linalg.norm(self.peg.pose.p - self.agent.tcp.pose.p, axis=1)
        reaching_rew = 1 - torch.tanh(5 * to_grip_dist)
        reaching_rew[self.agent.is_grasping(self.peg)] = 1
        reward += reaching_rew / 5
        reward[info["success"]] = 3
        return reward


class LiftUprightQuasiStaticOverride(LiftPegUprightOverride):
    """Stand the object up quasi-statically: same upright test, stricter success, staged dense reward.

    With the stock-style success (upright + near the table at any instant), PPO learned to flick one end of the
    lying can with a single finger so it bounces upright (peak 11-19 rad/s; the motion-planning demos peak at
    1.8 rad/s median, 5.2 max). That flip succeeds 98% under GPU PhysX but 3/6 under CPU PhysX, and the can is
    knocked over again by the end of the episode. So here:
      success = upright, on the table, static and released for HOLD_STEPS consecutive steps, in an episode where
                the can never spun faster than W_MAX (one violation makes the episode unsuccessful);
      reward  = reach 1 + grasp 1 + lift-while-grasped 1
                + [no violation] (upright 3 + set-down 2 once nearly upright + hold progress 1)
                - up to 2 for spinning faster than W_SOFT;  success 10 (everything else sums to <= 9).
    """

    HOLD_STEPS = 20  # 1 s at 20 Hz
    W_MAX = 6.0  # rad/s, above every motion-planning demo, far below the flick
    W_SOFT = 3.0
    LIFT_SCALE = 0.08  # lifting the can this far above its lying height saturates the lift term
    NEAR_UPRIGHT = np.cos(0.3)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        if not hasattr(self, "_hold"):
            self._hold = torch.zeros(self.num_envs, device=self.device, dtype=torch.int32)
            self._violated = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._hold[env_idx] = 0
        self._violated[env_idx] = False

    def _stable_upright(self):
        upright = self._up_alignment() > np.cos(0.08)
        on_table = torch.abs(self.peg.pose.p[:, 2] - self.peg_half_length) < 0.005
        static = self.peg.is_static(lin_thresh=1e-2, ang_thresh=0.5)
        released = ~self.agent.is_grasping(self.peg)
        return upright, on_table, static, released

    def _after_control_step(self):
        super()._after_control_step()
        self._violated |= self.peg.angular_velocity.norm(dim=1) > self.W_MAX
        upright, on_table, static, released = self._stable_upright()
        stable = upright & on_table & static & released & ~self._violated
        self._hold = torch.where(stable, self._hold + 1, torch.zeros_like(self._hold))

    def evaluate(self):
        upright, on_table, static, released = self._stable_upright()
        return {"is_peg_upright": upright, "close_to_table": on_table, "is_peg_static": static, "is_released": released,
                "spin_violated": self._violated.clone(), "hold_steps": self._hold.float(),
                "success": self._hold >= self.HOLD_STEPS}

    def compute_dense_reward(self, obs, action, info):
        p = self.peg.pose.p
        reach = 1 - torch.tanh(5 * torch.linalg.norm(p - self.agent.tcp.pose.p, axis=1))
        grasped = self.agent.is_grasping(self.peg)
        lift = torch.clamp((p[:, 2] - self.peg_half_width) / self.LIFT_SCALE, min=0, max=1)
        reward = reach + grasped.float() * (1 + lift)
        align = self._up_alignment().clamp(min=0)
        near_upright = (align > self.NEAR_UPRIGHT).float()
        on_table = 1 - torch.tanh(10 * torch.abs(p[:, 2] - self.peg_half_length))
        static = 1 - torch.tanh(self.peg.linear_velocity.norm(dim=1) * 10 + self.peg.angular_velocity.norm(dim=1))
        set_down = on_table + 0.5 * (~grasped).float() + 0.5 * static
        hold = torch.clamp(self._hold.float() / self.HOLD_STEPS, max=1)
        reward += (~self._violated).float() * (3 * align + near_upright * (set_down + hold))
        w = self.peg.angular_velocity.norm(dim=1)
        reward -= 2 * torch.tanh(torch.clamp(w - self.W_SOFT, min=0) / 2)
        reward[info["success"]] = 10
        return reward

    def compute_normalized_dense_reward(self, obs, action, info):
        return self.compute_dense_reward(obs=obs, action=action, info=info) / 10


class PlaceSphereOverride(PlaceSphereEnv):
    """Plum in bowl: plum resting on the bowl's inner bottom, near its center."""

    def evaluate(self):
        offset = self.obj.pose.p - self.bin.pose.p
        xy_flag = torch.linalg.norm(offset[..., :2], axis=1) <= 0.02
        z_flag = torch.abs(offset[..., 2] - PLUM_IN_BOWL_Z) <= 0.01
        is_obj_on_bin = xy_flag & z_flag
        is_obj_static = self.obj.is_static(lin_thresh=1e-2, ang_thresh=0.5)
        is_obj_grasped = self.agent.is_grasping(self.obj)
        return {
            "is_obj_grasped": is_obj_grasped,
            "is_obj_on_bin": is_obj_on_bin,
            "is_obj_static": is_obj_static,
            "success": is_obj_on_bin & is_obj_static & (~is_obj_grasped),
        }

    def compute_dense_reward(self, obs, action, info):
        obj_pos = self.obj.pose.p
        reward = 2 * (1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - obj_pos, axis=1)))
        bin_top_pos = self.bin.pose.p.clone()
        bin_top_pos[:, 2] += PLUM_IN_BOWL_Z
        place_reward = 1 - torch.tanh(5.0 * torch.linalg.norm(bin_top_pos - obj_pos, axis=1))
        reward[info["is_obj_grasped"]] = (4 + place_reward)[info["is_obj_grasped"]]
        gripper_width = (self.agent.robot.get_qlimits()[0, -1, 1] * 2).to(self.device)
        ungrasp_reward = torch.sum(self.agent.robot.get_qpos()[:, -2:], axis=1) / gripper_width
        ungrasp_reward[~info["is_obj_grasped"]] = 16.0
        v = torch.linalg.norm(self.obj.linear_velocity, axis=1)
        av = torch.linalg.norm(self.obj.angular_velocity, axis=1)
        static_reward = 1 - torch.tanh(v * 10 + av)
        robot_static_reward = self.agent.is_static(0.2)
        reward[info["is_obj_on_bin"]] = (
            6 + (ungrasp_reward + static_reward + robot_static_reward) / 3.0)[info["is_obj_on_bin"]]
        reward[info["success"]] = 13
        return reward


class PullCubeToolOverride(PullCubeToolEnv):
    """Hammer instead of the L tool: the head hooks the box, the handle runs alongside it."""

    def hook_offset(self):
        """Tool-origin position relative to the box center that puts the hammer head just behind the box."""
        h = _half(self, "cube")
        # the box spawns with up to +-30 deg yaw: use its footprint's axis-aligned half extents
        yaw = np.pi / 6
        ex = h[0] * np.cos(yaw) + h[1] * np.sin(yaw)
        ey = h[1] * np.cos(yaw) + h[0] * np.sin(yaw)
        return torch.stack([ex + HOOK_GAP - HAMMER_HEAD_INNER_X,
                            -(ey + HAMMER_HANDLE_HALF_W + 0.003) - HAMMER_HANDLE_Y,
                            torch.zeros((), device=self.device)])

    def compute_dense_reward(self, obs, action, info):
        tcp_pos, cube_pos, tool_pos = self.agent.tcp.pose.p, self.cube.pose.p, self.l_shape_tool.pose.p
        robot_base_pos = self.agent.robot.get_links()[0].pose.p
        tool_grasp_pos = tool_pos + torch.tensor([0.02, 0, 0], device=self.device)
        reaching_reward = 2.0 * (1 - torch.tanh(5.0 * torch.linalg.norm(tcp_pos - tool_grasp_pos, dim=1)))
        is_grasping = self.agent.is_grasping(self.l_shape_tool, max_angle=20)
        grasping_reward = 2.0 * is_grasping
        tool_positioning_dist = torch.linalg.norm(tool_pos - (cube_pos + self.hook_offset()), dim=1)
        positioning_reward = 1.5 * (1 - torch.tanh(3.0 * tool_positioning_dist))
        tool_positioned = tool_positioning_dist < 0.05
        workspace_target = robot_base_pos + torch.tensor([0.05, 0, 0], device=self.device)
        cube_to_workspace_dist = torch.linalg.norm(cube_pos - workspace_target, dim=1)
        initial_dist = torch.linalg.norm(
            torch.tensor([self.arm_reach + 0.1, 0, self.cube_size / 2], device=self.device) - workspace_target, dim=1)
        pulling_reward = 3.0 * (initial_dist - cube_to_workspace_dist) / initial_dist * tool_positioned
        reward = reaching_reward + grasping_reward + positioning_reward * is_grasping + pulling_reward * is_grasping
        reward[cube_pos[:, 0] > (self.arm_reach + 0.15)] -= 2.0
        if "success" in info:
            reward[info["success"]] += 5.0
        return reward


OVERRIDES = {
    "PickCube-v1": PickCubeEnv,  # goal-distance success; only cube_half_size (set by DailyMixin) matters
    "PushCube-v1": PushCubeOverride,
    "PullCube-v1": PullCubeOverride,
    "StackCube-v1": StackCubeOverride,
    "LiftPegUpright-v1": LiftUprightQuasiStaticOverride,  # sugar box
    "LiftPenUpright-v1": LiftPegUprightOverride,  # marker
    "LiftCanUpright-v1": LiftUprightQuasiStaticOverride,  # coke can
    "PlaceSphere-v1": PlaceSphereOverride,
    "RollBall-v1": RollBallEnv,  # uses ball_radius (set by DailyMixin)
    "PullCubeTool-v1": PullCubeToolOverride,
}


def daily_id(env_id):
    return env_id.replace("-v1", "Daily-v1")


for _task, _cls in OVERRIDES.items():
    _spec = REGISTERED_ENVS[daily.TASKS[_task].get("base", _task)]
    _env_cls = type(_task.replace("-v1", "") + "DailyEnv", (RealismMixin, daily.DailyMixin, _cls), {})
    register_env(daily_id(_task), max_episode_steps=daily.TASKS[_task].get("max_steps", _spec.max_episode_steps),
                 override=True,
                 asset_download_ids=_spec.asset_download_ids, daily=_task,
                 robot_uids="panda_wristcam")(_env_cls)


# precision tasks (procedural objects with their own A / G materials, realism.PRECISION_G): no object swap, only the
# appearance layer; registered under the same <Task>Daily-v1 ids so the demo / training pipeline treats them alike
from mani_skill.envs.tasks.tabletop.insert_key import InsertKeyEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.balance_bar import BalanceBarEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.slide_puck import SlidePuckEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.wipe_table import WipeTableEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.place_fragile import PlaceFragileEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.assemble_nut import AssembleNutEnv  # noqa: E402
from mani_skill.envs.tasks.tabletop.push_tee import PushTeeEnv  # noqa: E402
from realism import TASK_DISTRACTOR_SLOTS  # noqa: E402

PRECISION = {"InsertKey-v1": InsertKeyEnv, "BalanceBar-v1": BalanceBarEnv, "SlidePuck-v1": SlidePuckEnv, "WipeTable-v1": WipeTableEnv, "PlaceFragile-v1": PlaceFragileEnv,
              "AssembleNut-v1": AssembleNutEnv, "PushTee-v1": PushTeeEnv}
# visual-only swaps (collision / mass unchanged): in G / G+ the box sponge shows the scanned YCB sponge (A keeps the
# plain box: real_only); the dirt grid is one irregular stain in every variant (realism._stain_record)
PRECISION_OBJECTS = {"WipeTable-v1": {"sponge": ["sponge"], "real_only": True, "stain": True}}
for _task, _cls in PRECISION.items():
    register_env(daily_id(_task), max_episode_steps=REGISTERED_ENVS[_task].max_episode_steps, override=True,
                 robot_uids="panda_wristcam", distractor_slots=TASK_DISTRACTOR_SLOTS[_task],
                 obj_map=PRECISION_OBJECTS.get(_task))(
        type(_task.replace("-v1", "") + "DailyEnv", (RealismMixin, _cls), {}))
