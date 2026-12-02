from typing import Any, Union

import numpy as np
import sapien
import torch

from mani_skill.agents.robots.panda import PandaWristCam
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.tasks.tabletop import precision_meshes as pm
from mani_skill.envs.tasks.tabletop.insert_key import X_SHIFT, _rotate
from mani_skill.envs.utils import randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import SimConfig


def annulus_segments(inner_r, outer_r, half_thick, n=16):
    """Box collision pieces approximating a flat annulus about local +z: (pose, half_size) per piece."""
    mid, half_rad = (inner_r + outer_r) / 2, (outer_r - inner_r) / 2
    half_t = outer_r * np.tan(np.pi / n)
    out = []
    for i in range(n):
        th = 2 * np.pi * i / n
        q = rotation_conversions.axis_angle_to_quaternion(torch.tensor([0.0, 0.0, th])).numpy()
        out.append((sapien.Pose([mid * np.cos(th), mid * np.sin(th), 0], q), [half_rad, half_t, half_thick]))
    return out


@register_env("AssembleNut-v1", max_episode_steps=300)
class AssembleNutEnv(BaseEnv):
    """
    **Task Description:**
    Pick up a round nut by its handle and slide it down over a round peg (MimicGen Square / robosuite RoundNut,
    with the round nut and round peg).

    **Randomizations:**
    - Nut xy in [-0.17, -0.165] x [0.11, 0.225] and yaw in [0, 2 pi) (MimicGen Square_D0 bounds).
    - Peg position fixed (Square_D0) unless `peg_xy_range` is given.
    - `peg_dynamic=True` makes the peg a free body standing on the table (mass `peg_mass`) that can be pushed over,
      instead of the fixed peg of the original task.

    **Success Conditions:**
    - The nut's center is within `SUCCESS_XY` of the peg axis and below `SUCCESS_Z` above the table, and the peg
      is upright (within 10 deg).
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    agent: Union[PandaWristCam]

    # robosuite RoundNut: 8 boxes at r = 0.04245 +- 0.01125, 2 cm thick; handle box centered at x = 0.06
    NUT_INNER = 0.0312
    NUT_OUTER = 0.0537
    NUT_HALF_THICK = 0.01
    HANDLE_X = 0.065
    HANDLE_HALF = (0.0225, 0.0159, 0.01)
    # robosuite round peg: r = 2 cm, 20 cm tall -> 11.2 mm radial clearance
    PEG_RADIUS = 0.02
    PEG_HEIGHT = 0.2
    SUCCESS_XY = 0.015
    SUCCESS_Z = 0.05
    NUT_XY = ((-0.115 + X_SHIFT, 0.11), (-0.11 + X_SHIFT, 0.225))
    PEG_XY = (0.23 + X_SHIFT, 0.1)

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, peg_dynamic=False,
                 peg_mass=0.1, peg_xy_range=0.0, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.peg_dynamic = peg_dynamic
        self.peg_mass = peg_mass
        self.peg_xy_range = peg_xy_range
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig()

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at([0.3, -0.25, 0.45], [0.0, 0.12, 0.06])
        return [CameraConfig("base_camera", pose, 128, 128, 1.0, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.45, -0.35, 0.55], [0.0, 0.12, 0.08])
        return CameraConfig("render_camera", pose, 512, 512, 0.9, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        m = pm.nut_meshes(self.NUT_INNER, self.NUT_OUTER, self.NUT_HALF_THICK, self.HANDLE_X, self.HANDLE_HALF)
        b = self.scene.create_actor_builder()
        for pose, half in annulus_segments(self.NUT_INNER, self.NUT_OUTER, self.NUT_HALF_THICK):
            b.add_box_collision(pose, half, density=1000)
        b.add_convex_collision_from_file(m["nut_handle"], density=1000)
        mat = sapien.render.RenderMaterial(base_color=[0.62, 0.63, 0.66, 1], roughness=0.45)
        b.add_visual_from_file(m["nut_ring"], material=mat)
        b.add_visual_from_file(m["nut_handle"], material=mat)
        b.initial_pose = sapien.Pose([-0.2, 0.15, self.NUT_HALF_THICK])
        self.nut = b.build("nut")

        b = self.scene.create_actor_builder()
        peg = pm.peg_mesh(self.PEG_RADIUS, self.PEG_HEIGHT)
        vol = np.pi * self.PEG_RADIUS ** 2 * self.PEG_HEIGHT
        b.add_convex_collision_from_file(peg, density=self.peg_mass / vol)
        b.add_visual_from_file(peg, material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#8A6A4B"), roughness=0.6))
        b.initial_pose = sapien.Pose([*self.PEG_XY, 0])
        self.peg = b.build("peg") if self.peg_dynamic else b.build_kinematic("peg")

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            n = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))

            lo, hi = self.NUT_XY
            xyz = torch.zeros((n, 3))
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            xyz[:, 2] = self.NUT_HALF_THICK
            q = randomization.random_quaternions(n, lock_x=True, lock_y=True, bounds=(0, 2 * np.pi))
            self.nut.set_pose(Pose.create_from_pq(xyz, q))

            xyz = torch.zeros((n, 3))
            xyz[:, :2] = torch.tensor(self.PEG_XY)
            if self.peg_xy_range:
                xyz[:, :2] += randomization.uniform(-self.peg_xy_range, self.peg_xy_range, size=(n, 2))
            self.peg.set_pose(Pose.create_from_pq(xyz, torch.tensor([1.0, 0, 0, 0]).expand(n, 4)))
            if self.peg_dynamic:
                self.peg.set_linear_velocity(torch.zeros((n, 3)))
                self.peg.set_angular_velocity(torch.zeros((n, 3)))

    @property
    def handle_pos(self):
        return (self.nut.pose * Pose.create_from_pq(p=torch.tensor([self.HANDLE_X, 0, 0], device=self.device))).p

    def _peg_upright(self):
        return _rotate(self.peg.pose.q, [0.0, 0, 1])[:, 2] > np.cos(np.deg2rad(10))

    def _nut_wrt_peg(self):
        d = self.nut.pose.p - self.peg.pose.p
        return torch.linalg.norm(d[:, :2], dim=1), self.nut.pose.p[:, 2]

    def evaluate(self):
        dxy, z = self._nut_wrt_peg()
        on_peg = (dxy < self.SUCCESS_XY) & (z < self.SUCCESS_Z)
        upright = self._peg_upright()
        return dict(success=on_peg & upright, is_on_peg=on_peg, peg_upright=upright,
                    is_grasped=self.agent.is_grasping(self.nut), nut_peg_xy=dxy)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(nut_pose=self.nut.pose.raw_pose, peg_pose=self.peg.pose.raw_pose,
                       tcp_to_handle=self.handle_pos - self.agent.tcp.pose.p,
                       nut_to_peg=self.peg.pose.p - self.nut.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """reach handle 1 + grasp 1 + [grasped] (hover over the peg 3 + lower onto it 3), success 10."""
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - self.handle_pos, dim=1))
        grasped = info["is_grasped"].float()
        dxy, z = self._nut_wrt_peg()
        hover_z = self.PEG_HEIGHT + 0.03
        hover = 1 - torch.tanh(5 * torch.sqrt(dxy ** 2 + (z - hover_z).clamp(max=0) ** 2))
        level = _rotate(self.nut.pose.q, [0.0, 0, 1])[:, 2].clamp(min=0) ** 4
        over = (dxy < 0.006).float()
        lower = (1 - torch.tanh(5 * (z - self.NUT_HALF_THICK).clamp(min=0))) * over
        reward = reach + grasped + grasped * (3 * hover * level + 3 * lower) + 3 * lower * (1 - grasped)
        reward = reward - 2 * (~self._peg_upright()).float()
        reward[info["success"]] = 10
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 10
