from typing import Any, Union

import numpy as np
import sapien
import sapien.physx as physx
import torch

from mani_skill.agents.robots.panda import PandaWristCam
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.utils import randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.building import actors
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import SimConfig


@register_env("SlidePuck-v1", max_episode_steps=200)
class SlidePuckEnv(BaseEnv):
    """
    **Task Description:**
    Shuffleboard: strike a puck resting on a smooth board so that it slides and comes to rest inside a target circle
    beyond the arm's reach. One strike: once the puck has passed the reach limit it cannot be corrected, so the hit
    speed has to match the board's friction (a dynamic, friction-sensitive task).

    **Randomizations:**
    - Puck center xy in [-0.05, 0.02] x [-0.06, 0.06].
    - Target center xy in [0.28, 0.36] x [-0.10, 0.10] (beyond the reach limit at table height, x ~ 0.22).
    - `board_friction` scales the puck-board friction (default 1: sliding friction ~0.015 on GPU PhysX).

    **Success Conditions:**
    - The puck has stopped (speed < 1 cm/s) with its center inside the target circle (radius `GOAL_RADIUS`), flat
      on the board.
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    agent: Union[PandaWristCam]

    PUCK_RADIUS, PUCK_HALF_H = 0.03, 0.01  # 6 cm x 2 cm, 0.2 kg (dense plastic with a metal core)
    PUCK_MASS = 0.2
    BOARD_HALF = (0.40, 0.22, 0.004)  # 80 x 44 cm smooth board, 8 mm thick
    BOARD_CENTER = (0.08, 0.0)
    GOAL_RADIUS = 0.07
    PUCK_XY = ((-0.05, -0.06), (0.02, 0.06))
    GOAL_XY = ((0.28, -0.10), (0.36, 0.10))
    # PhysX averages the two materials' coefficients: puck 0.03 / board 0.06 -> 0.045 set. Measured sliding friction
    # (free slide from a set velocity): 0.0148 on GPU PhysX, 0.046 on CPU PhysX (GPU applies ~1/3 of the coefficient
    # here; below ~0.03 it is also speed-dependent). The pipeline runs on GPU: ~0.015, a waxed shuffleboard, where a
    # 0.3 m/s puck slides 0.31 m.
    PUCK_MU, BOARD_MU = 0.03, 0.06

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, board_friction=1.0,
                 **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.board_friction = board_friction
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig()

    @property
    def _default_sensor_configs(self):
        # from behind and above the robot's right shoulder, looking down the board
        pose = sapien_utils.look_at([-0.35, -0.45, 0.45], [0.15, 0.0, 0.0])
        return [CameraConfig("base_camera", pose, 128, 128, 1.1, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([-0.30, -0.70, 0.55], [0.15, 0.0, 0.0])
        return CameraConfig("render_camera", pose, 512, 512, 0.9, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        f = self.board_friction
        h = self.BOARD_HALF
        b = self.scene.create_actor_builder()
        b.add_box_collision(half_size=h, material=physx.PhysxMaterial(self.BOARD_MU * f, self.BOARD_MU * f, 0.0))
        b.add_box_visual(half_size=h, material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#D9C9A3"), roughness=0.15))
        b.initial_pose = sapien.Pose([*self.BOARD_CENTER, h[2]])
        self.board = b.build_kinematic("board")
        self.board_top = 2 * h[2]

        b = self.scene.create_actor_builder()
        rot = sapien.Pose(q=[np.sqrt(0.5), 0, -np.sqrt(0.5), 0])  # cylinder axis x -> z
        vol = np.pi * self.PUCK_RADIUS ** 2 * 2 * self.PUCK_HALF_H
        b.add_cylinder_collision(rot, self.PUCK_RADIUS, self.PUCK_HALF_H, density=self.PUCK_MASS / vol,
                                 material=physx.PhysxMaterial(self.PUCK_MU * f, self.PUCK_MU * f, 0.0))
        b.add_cylinder_visual(rot, self.PUCK_RADIUS, self.PUCK_HALF_H, material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#C0392B"), roughness=0.35))
        b.initial_pose = sapien.Pose([-0.1, 0, self.board_top + self.PUCK_HALF_H])
        self.puck = b.build("puck")

        self.goal_site = actors.build_red_white_target(self.scene, radius=self.GOAL_RADIUS, thickness=1e-3,
                                                       name="target_zone", add_collision=False, body_type="kinematic")  # painted on the board: visible (realism.py hides "goal_site")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            n = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))
            xyz = torch.zeros((n, 3))
            lo, hi = self.PUCK_XY
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            xyz[:, 2] = self.board_top + self.PUCK_HALF_H
            self.puck.set_pose(Pose.create_from_pq(xyz))
            self.puck.set_linear_velocity(torch.zeros((n, 3)))
            self.puck.set_angular_velocity(torch.zeros((n, 3)))
            g = torch.zeros((n, 3))
            lo, hi = self.GOAL_XY
            g[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            g[:, 2] = self.board_top + 1e-3
            # target disk faces +x by default: turn it to face up
            self.goal_site.set_pose(Pose.create_from_pq(g, torch.tensor([np.sqrt(0.5), 0, np.sqrt(0.5), 0]).expand(n, 4)))

    def evaluate(self):
        p = self.puck.pose.p
        d = torch.linalg.norm(p[:, :2] - self.goal_site.pose.p[:, :2], dim=1)
        speed = torch.linalg.norm(self.puck.linear_velocity, dim=1)
        flat = (p[:, 2] - self.board_top - self.PUCK_HALF_H).abs() < 0.005
        stopped = speed < 0.01
        return dict(success=(d < self.GOAL_RADIUS) & stopped & flat, dist_to_goal=d, puck_speed=speed,
                    stopped=stopped, flat=flat)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose, goal_pos=self.goal_site.pose.p)
        if self.obs_mode_struct.use_state:
            obs.update(puck_pose=self.puck.pose.raw_pose, puck_vel=self.puck.linear_velocity,
                       tcp_to_puck=self.puck.pose.p - self.agent.tcp.pose.p,
                       puck_to_goal=self.goal_site.pose.p - self.puck.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """reach 1 + puck-to-goal progress 5 + stopped near the goal 2; success 10."""
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - self.puck.pose.p, dim=1))
        d = info["dist_to_goal"]
        progress = 1 - torch.tanh(3 * d)
        reward = reach + 5 * progress + 2 * progress * info["stopped"].float()
        reward[info["success"]] = 10
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 10
