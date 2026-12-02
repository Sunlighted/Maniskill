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
from mani_skill.utils.structs.types import SimConfig


@register_env("PlaceFragile-v1", max_episode_steps=300)
class PlaceFragileEnv(BaseEnv):
    """
    **Task Description:**
    Pick up a glass standing on the table and set it down upright on a coaster, gently. The glass breaks when it
    meets the table / coaster faster than `V_BREAK` (dropped from more than ~3 mm, or brought down hard), or is
    pressed onto them with more than `F_CRUSH`; after that the episode cannot succeed (constrained placement: an impact limit that a usual simulated success test does
    not contain).

    **Randomizations:**
    - Glass center xy in [-0.15, -0.05] x [0.08, 0.20], upright.
    - Coaster center xy in [-0.10, 0.00] x [-0.20, -0.08].

    **Success Conditions:**
    - Glass upright (within 10 deg) on the coaster, its center within `PLACE_TOL` of the coaster's, released and still;
      with `impact_limit=True` (default) also never broken. `impact_limit=False` is the usual simulated success
      (placement only): the reward / evaluation gap between sim and a real fragile object.
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    agent: Union[PandaWristCam]

    GLASS_RADIUS, GLASS_HALF_H = 0.025, 0.045  # 5 cm wide, 9 cm tall: 1.5 cm finger clearance per side when open
    GLASS_MASS = 0.2
    COASTER_RADIUS, COASTER_HALF_H = 0.045, 0.002
    PLACE_TOL = 0.02
    # breakage by impact speed, not by the simulated peak force: PhysX spreads an impact over one substep, so its
    # peak force is ~ m v / dt (a 1 cm drop peaks at only 11 N) and would depend on the time step
    V_BREAK = 0.25  # m/s at first contact: a free fall from 3.2 mm
    F_CRUSH = 50.0  # N, sustained press (resting weight 2 N)
    GLASS_XY = ((-0.15, 0.08), (-0.05, 0.20))
    COASTER_XY = ((-0.10, -0.20), (0.00, -0.08))

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, impact_limit=True,
                 v_break=None, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.impact_limit = impact_limit
        if v_break is not None:
            self.V_BREAK = v_break
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig()

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at([0.25, 0.30, 0.40], [-0.10, -0.02, 0.05])
        return [CameraConfig("base_camera", pose, 128, 128, 1.1, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.15, -0.55, 0.35], [-0.07, -0.04, 0.05])
        return CameraConfig("render_camera", pose, 512, 512, 0.9, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        rot = sapien.Pose(q=[np.sqrt(0.5), 0, -np.sqrt(0.5), 0])  # cylinder axis x -> z
        b = self.scene.create_actor_builder()
        vol = np.pi * self.GLASS_RADIUS ** 2 * 2 * self.GLASS_HALF_H
        b.add_cylinder_collision(rot, self.GLASS_RADIUS, self.GLASS_HALF_H, density=self.GLASS_MASS / vol,
                                 material=physx.PhysxMaterial(0.6, 0.5, 0.0))
        b.add_cylinder_visual(rot, self.GLASS_RADIUS, self.GLASS_HALF_H, material=sapien.render.RenderMaterial(
            base_color=[0.70, 0.85, 0.92, 1], roughness=0.05, metallic=0.0))
        b.initial_pose = sapien.Pose([-0.1, 0.14, self.GLASS_HALF_H])
        self.glass = b.build("glass")

        b = self.scene.create_actor_builder()
        b.add_cylinder_collision(sapien.Pose([0, 0, self.COASTER_HALF_H]) * rot, self.COASTER_RADIUS,
                                 self.COASTER_HALF_H)
        b.add_cylinder_visual(sapien.Pose([0, 0, self.COASTER_HALF_H]) * rot, self.COASTER_RADIUS,
                              self.COASTER_HALF_H, material=sapien.render.RenderMaterial(
                                  base_color=sapien_utils.hex2rgba("#2E6B4F"), roughness=0.8))
        b.initial_pose = sapien.Pose([-0.05, -0.14, 0])
        self.coaster = b.build_kinematic("coaster")
        self.peak_force = torch.zeros(self.num_envs, device=self.device)
        self.broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.impact_speed = torch.zeros(self.num_envs, device=self.device)  # largest speed at a first contact
        self._in_contact = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._prev_vel = torch.zeros((self.num_envs, 3), device=self.device)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            n = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))
            xyz = torch.zeros((n, 3))
            lo, hi = self.GLASS_XY
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            xyz[:, 2] = self.GLASS_HALF_H
            self.glass.set_pose(Pose.create_from_pq(xyz))
            self.glass.set_linear_velocity(torch.zeros((n, 3)))
            self.glass.set_angular_velocity(torch.zeros((n, 3)))
            xyz = torch.zeros((n, 3))
            lo, hi = self.COASTER_XY
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            self.coaster.set_pose(Pose.create_from_pq(xyz))
            self.peak_force[env_idx] = 0
            self.broken[env_idx] = False
            self.impact_speed[env_idx] = 0
            self._in_contact[env_idx] = True  # standing on the table
            self._prev_vel[env_idx] = 0

    # ------------------------------------------------------------------ impacts
    def contact_force(self):
        """Contact force (N) between the glass and the table / coaster in the last simulation substep."""
        f = self.scene.get_pairwise_contact_forces(self.glass, self.table_scene.table)
        g = self.scene.get_pairwise_contact_forces(self.glass, self.coaster)
        return torch.linalg.norm(f, dim=1) + torch.linalg.norm(g, dim=1)

    def _after_simulation_step(self):
        # every physics substep: an impact lasts only a few milliseconds
        super()._after_simulation_step()
        f = self.contact_force()
        contact = f > 1e-3
        if self.gpu_sim_enabled:  # body data on GPU is otherwise refreshed once per control step, not per substep
            self.scene.px.gpu_fetch_rigid_dynamic_data()
        vel = self.glass.linear_velocity
        # impact speed: the downward velocity the glass loses within one substep while touching the table / coaster
        # (a fall stopped by the surface). Vertical only: fingers closing on the glass jolt it sideways, which a real
        # glass survives. (The first-contact speed is unreliable on GPU PhysX, which reports small speculative
        # contact impulses before the surfaces meet.)
        stopped = (vel[:, 2] - self._prev_vel[:, 2]).clamp(min=0) * (self._prev_vel[:, 2] < 0)
        v = torch.where(contact, stopped, torch.zeros_like(f))
        self.impact_speed = torch.maximum(self.impact_speed, v)
        self.peak_force = torch.maximum(self.peak_force, f)
        self.broken |= (v > self.V_BREAK) | (f > self.F_CRUSH)
        self._in_contact = contact
        self._prev_vel = vel.clone()

    # ------------------------------------------------------------------ evaluation
    @property
    def coaster_top(self):
        p = self.coaster.pose.p.clone()
        p[:, 2] += 2 * self.COASTER_HALF_H
        return p

    def _touching(self):
        f1 = self.scene.get_pairwise_contact_forces(self.agent.finger1_link, self.glass)
        f2 = self.scene.get_pairwise_contact_forces(self.agent.finger2_link, self.glass)
        return (torch.linalg.norm(f1, dim=1) > 1e-3) | (torch.linalg.norm(f2, dim=1) > 1e-3)

    def evaluate(self):
        p = self.glass.pose.p
        top = self.coaster_top
        xy_err = torch.linalg.norm(p[:, :2] - top[:, :2], dim=1)
        upright = _rotate(self.glass.pose.q, [0, 0, 1.0])[:, 2] > np.cos(np.deg2rad(10))
        on = (p[:, 2] - top[:, 2] - self.GLASS_HALF_H).abs() < 0.005
        still = (torch.linalg.norm(self.glass.linear_velocity, dim=1) < 0.01) & (
            torch.linalg.norm(self.glass.angular_velocity, dim=1) < 0.2)
        placed = (xy_err < self.PLACE_TOL) & upright & on & still & ~self._touching()
        success = placed & ~self.broken if self.impact_limit else placed
        return dict(success=success, placed=placed, broken=self.broken, peak_force=self.peak_force,
                    impact_speed=self.impact_speed,
                    xy_err=xy_err, is_grasped=self.agent.is_grasping(self.glass))

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(glass_pose=self.glass.pose.raw_pose, glass_vel=self.glass.linear_velocity,
                       coaster_top=self.coaster_top, broken=self.broken.float()[:, None],
                       tcp_to_glass=self.glass.pose.p - self.agent.tcp.pose.p,
                       glass_to_target=self.coaster_top + torch.tensor([0, 0, self.GLASS_HALF_H],
                                                                       device=self.device) - self.glass.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """reach 1 + grasp 1 + [grasped] over the coaster 3 + placed and released 3; success 10; broken -> 0 (only with
        impact_limit: the default sim reward ignores impacts, like the sim success)."""
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - self.glass.pose.p, dim=1))
        grasped = info["is_grasped"].float()
        tgt = self.coaster_top + torch.tensor([0, 0, self.GLASS_HALF_H], device=self.device)
        place = 1 - torch.tanh(5 * torch.linalg.norm(self.glass.pose.p - tgt, dim=1))
        reward = reach + torch.maximum(grasped, info["placed"].float()) + 3 * torch.maximum(
            place * grasped, info["placed"].float()) + 3 * info["placed"].float()
        reward[info["success"]] = 10
        if self.impact_limit:
            reward[info["broken"]] = 0
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 10


def _rotate(q, v):
    v = torch.as_tensor(v, dtype=q.dtype, device=q.device).expand(len(q), 3)
    return rotation_conversions.quaternion_apply(q, v)
