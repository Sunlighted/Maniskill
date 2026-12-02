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
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import SceneConfig, SimConfig


@register_env("BalanceBar-v1", max_episode_steps=700)
class BalanceBarEnv(BaseEnv):
    """
    **Task Description:**
    Pick up a wooden bar lying on the table and balance it on top of a narrow post: the bar has to rest there on its
    own, level, after the gripper lets go. The bar looks uniform but carries a hidden weight at a random position
    inside it, so its center of mass is unknown (a hidden physical property): it only shows when the bar is lifted
    (it tips toward the heavy end in the grasp unless held near its center of mass) or set on the post.

    **Randomizations:**
    - Bar center xy in [-0.15, -0.05] x [0.10, 0.20], long axis along x +- 30 deg, lying flat.
    - Hidden steel weight (`slug_mass`, default 1 kg; bar 0.11 kg) at `slug_range` (default +-0.10 m) along the bar from
      its center: center of mass up to 9 cm off center. `com_offset` fixes it instead (meters of slug offset).
      Held at its center, a bar whose center of mass is more than ~3 cm off slips in the fingers and hangs 14-21 deg
      toward the heavy end (within ~2 cm it stays within ~6 deg); placed by its center it balances only when the
      center of mass is within ~2 cm of it.
    - Post at (-0.055, -0.12), fixed.

    **Success Conditions:**
    - The bar has rested on the post for `HOLD_STEPS` consecutive control steps: within 8 deg of level, its bottom on
      the post top, nearly still, untouched by the fingers.
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    agent: Union[PandaWristCam]

    BAR_HALF = (0.15, 0.015, 0.01)  # 30 x 3 x 2 cm
    BAR_DENSITY = 600  # wood: 0.108 kg
    POST_RADIUS = 0.02  # the bar balances when its center of mass is over this 4 cm disk
    POST_HEIGHT = 0.10
    POST_XY = (-0.055, -0.12)
    BAR_XY = ((-0.15, 0.10), (-0.05, 0.20))
    LEVEL_TOL = np.deg2rad(8)
    HOLD_STEPS = 10  # 0.5 s
    SLUG_STIFFNESS, SLUG_DAMPING = 1e5, 1e3  # the weight's slide joint is held rigidly in place by its drive

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, slug_mass=1.0,
                 slug_range=0.10, com_offset=None, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.slug_mass = slug_mass
        self.slug_range = slug_range
        self.com_offset = com_offset
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig(scene_config=SceneConfig(contact_offset=0.004, solver_position_iterations=20))

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at([0.25, 0.30, 0.40], [-0.10, 0.0, 0.06])
        return [CameraConfig("base_camera", pose, 128, 128, 1.1, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.35, -0.40, 0.35], [-0.10, 0.0, 0.08])
        return CameraConfig("render_camera", pose, 512, 512, 0.9, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        # bar = articulation: the visible wooden bar (root) + a hidden weight on a prismatic joint along the bar,
        # placed per episode through the joint's drive target (mass properties cannot change after GPU init)
        h = self.BAR_HALF
        ab = self.scene.create_articulation_builder()
        bar = ab.create_link_builder()
        bar.set_name("bar")
        bar.add_box_collision(half_size=h, density=self.BAR_DENSITY, material=physx.PhysxMaterial(0.8, 0.6, 0.0))
        bar.add_box_visual(half_size=h, material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#B07A45"), roughness=0.7))
        slug = ab.create_link_builder(bar)
        slug.set_name("slug")
        r = 0.008  # a 1.6 cm steel cylinder inside the bar, no collision of its own
        I = self.slug_mass * r ** 2 / 2
        slug.set_mass_and_inertia(self.slug_mass, sapien.Pose(), [I, I, I])
        slug.set_joint_name("slug_joint")
        lim = h[0] - 0.02
        slug.set_joint_properties(type="prismatic", limits=[[-lim, lim]], pose_in_parent=sapien.Pose(),
                                  pose_in_child=sapien.Pose(), friction=0.0, damping=0.0)
        ab.initial_pose = sapien.Pose([-0.1, 0.15, h[2]])
        self.bar_art = ab.build("bar", fix_root_link=False)
        self.bar = self.bar_art.links_map["bar"]
        self.slug_joint = self.bar_art.joints_map["slug_joint"]
        self.slug_joint.set_drive_properties(self.SLUG_STIFFNESS, self.SLUG_DAMPING)
        self.bar_mass = self.BAR_DENSITY * 8 * float(np.prod(h))

        b = self.scene.create_actor_builder()
        rot = sapien.Pose(q=[np.sqrt(0.5), 0, -np.sqrt(0.5), 0])  # cylinder axis x -> z
        hl = self.POST_HEIGHT / 2
        b.add_cylinder_collision(sapien.Pose([0, 0, hl]) * rot, self.POST_RADIUS, hl,
                                 material=physx.PhysxMaterial(0.8, 0.6, 0.0))
        b.add_cylinder_visual(sapien.Pose([0, 0, hl]) * rot, self.POST_RADIUS, hl,
                              material=sapien.render.RenderMaterial(base_color=[0.35, 0.37, 0.40, 1], metallic=0.5,
                                                                    roughness=0.4))
        b.add_cylinder_collision(sapien.Pose([0, 0, 0.005]) * rot, 0.05, 0.005)
        b.add_cylinder_visual(sapien.Pose([0, 0, 0.005]) * rot, 0.05, 0.005,
                              material=sapien.render.RenderMaterial(base_color=[0.25, 0.26, 0.28, 1], roughness=0.5))
        b.initial_pose = sapien.Pose([*self.POST_XY, 0])
        self.post = b.build_kinematic("post")
        self._hold = torch.zeros(self.num_envs, dtype=torch.int32, device=self.device)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            n = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))

            lo, hi = self.BAR_XY
            xyz = torch.zeros((n, 3))
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            xyz[:, 2] = self.BAR_HALF[2]
            q = randomization.random_quaternions(n, lock_x=True, lock_y=True, bounds=(-np.pi / 6, np.pi / 6))
            self.bar_art.set_root_pose(Pose.create_from_pq(xyz, q))
            self.bar_art.set_root_linear_velocity(torch.zeros((n, 3)))
            self.bar_art.set_root_angular_velocity(torch.zeros((n, 3)))
            if self.com_offset is None:
                s = randomization.uniform(-self.slug_range, self.slug_range, size=(n, 1))
            else:
                s = torch.full((n, 1), float(self.com_offset))
            self.bar_art.set_qpos(s)
            self.bar_art.set_qvel(torch.zeros((n, 1)))
            self.bar_art.set_joint_drive_targets(s, joints=[self.slug_joint])

            self.post.set_pose(Pose.create_from_pq(torch.tensor([*self.POST_XY, 0]).expand(n, 3)))
            self._hold[env_idx] = 0

    def _after_control_step(self):
        super()._after_control_step()
        self._hold = torch.where(self._balanced_now(), self._hold + 1, torch.zeros_like(self._hold))

    # ------------------------------------------------------------------ task geometry
    @property
    def slug_offset(self):
        """Hidden weight's position along the bar (m from its center)."""
        return self.bar_art.get_qpos()[:, 0]

    @property
    def com_x(self):
        """Center of mass along the bar's x axis, from its geometric center (privileged)."""
        return self.slug_mass * self.slug_offset / (self.slug_mass + self.bar_mass)

    @property
    def com_pose(self):
        x = torch.zeros((self.num_envs, 3), device=self.device)
        x[:, 0] = self.com_x
        return self.bar.pose * Pose.create_from_pq(p=x)

    @property
    def post_top(self):
        p = self.post.pose.p.clone()
        p[:, 2] += self.POST_HEIGHT
        return p

    def _level(self):
        """cos of the bar's tilt from horizontal (its x axis) and of its roll (z axis vs world z)."""
        x = _rotate(self.bar.pose.q, [1.0, 0, 0])
        z = _rotate(self.bar.pose.q, [0, 0, 1.0])
        return x[:, 2].abs(), z[:, 2]

    def _touching(self):
        f1 = self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.bar)
        f2 = self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.bar)
        return (torch.linalg.norm(f1, dim=1) > 1e-3) | (torch.linalg.norm(f2, dim=1) > 1e-3)

    def _on_post(self):
        """Bar bottom on the post top, the post under the bar's footprint."""
        rel = (self.bar.pose.inv() * Pose.create_from_pq(p=self.post_top)).p  # post top in the bar frame
        h = self.BAR_HALF
        return ((rel[:, 2] + h[2]).abs() < 0.006) & (rel[:, 0].abs() < h[0]) & (rel[:, 1].abs() < h[1] + self.POST_RADIUS)

    def _balanced_now(self):
        sin_tilt, cos_roll = self._level()
        still = (torch.linalg.norm(self.bar.linear_velocity, dim=1) < 0.02) & (
            torch.linalg.norm(self.bar.angular_velocity, dim=1) < 0.3)
        return (self._on_post() & (sin_tilt < np.sin(self.LEVEL_TOL)) & (cos_roll > np.cos(self.LEVEL_TOL))
                & still & ~self._touching())

    def evaluate(self):
        com = self.com_pose.p
        com_err = torch.linalg.norm(com[:, :2] - self.post_top[:, :2], dim=1)
        return dict(success=self._hold >= self.HOLD_STEPS, balanced_now=self._balanced_now(),
                    on_post=self._on_post(), is_grasped=self.agent.is_grasping(self.bar), com_err=com_err,
                    hold_steps=self._hold)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(bar_pose=self.bar.pose.raw_pose, post_top=self.post_top, com_x=self.com_x[:, None],
                       tcp_to_bar=self.bar.pose.p - self.agent.tcp.pose.p,
                       com_to_post=self.post_top - self.com_pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """reach 1 + grasp 1 + [grasped] COM over the post 3 + [on post, released] level 3; success 10."""
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - self.bar.pose.p, dim=1))
        grasped = info["is_grasped"].float()
        d = torch.linalg.norm(self.com_pose.p - self.post_top - torch.tensor([0, 0, self.BAR_HALF[2]],
                                                                               device=self.device), dim=1)
        place = 1 - torch.tanh(10 * d)
        sin_tilt, _ = self._level()
        rest = (info["on_post"] & ~info["is_grasped"]).float() * (1 - sin_tilt / np.sin(np.pi / 4)).clamp(min=0)
        reward = reach + torch.maximum(grasped, info["on_post"].float()) + 3 * torch.maximum(place * grasped, rest) \
            + 3 * rest
        reward[info["success"]] = 10
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 10


def _rotate(q, v):
    v = torch.as_tensor(v, dtype=q.dtype, device=q.device).expand(len(q), 3)
    return rotation_conversions.quaternion_apply(q, v)
