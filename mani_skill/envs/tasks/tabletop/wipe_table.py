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


@register_env("WipeTable-v1", max_episode_steps=600)
class WipeTableEnv(BaseEnv):
    """
    **Task Description:**
    Pick up a sponge and wipe a dirty patch off the table. The patch is a grid of cells; a cell comes clean only
    while the sponge covers it *and presses on the table with at least `F_MIN`* (a light touch does not clean), so
    the arm has to keep a contact force while it moves (force regulation through a position-controlled arm: the
    force comes from commanding the hand below the surface it touches).

    **Randomizations:**
    - Sponge center xy in [-0.20, -0.10] x [0.12, 0.22], long axis along x +- 30 deg.
    - Patch center xy in [-0.08, 0.02] x [-0.18, -0.06].

    **Success Conditions:**
    - Every cell of the patch has been cleaned.
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    agent: Union[PandaWristCam]

    SPONGE_HALF = (0.045, 0.03, 0.015)  # 9 x 6 x 3 cm
    SPONGE_MASS = 0.05
    CELLS = (4, 3)  # along x, y
    CELL = 0.03  # 3 cm cells: a 12 x 9 cm patch
    F_MIN = 5.0  # N of sponge-table normal force to clean (the sponge alone weighs 0.5 N)
    SPONGE_XY = ((-0.20, 0.12), (-0.10, 0.22))
    PATCH_XY = ((-0.08, -0.18), (0.02, -0.06))

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, f_min=None, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        if f_min is not None:
            self.F_MIN = f_min
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        return SimConfig()

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at([0.25, 0.30, 0.40], [-0.10, -0.02, 0.0])
        return [CameraConfig("base_camera", pose, 128, 128, 1.1, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.05, -0.60, 0.35], [-0.05, -0.08, 0.0])  # from the side: the arm hides less
        return CameraConfig("render_camera", pose, 512, 512, 0.9, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        h = self.SPONGE_HALF
        b = self.scene.create_actor_builder()
        b.add_box_collision(half_size=h, density=self.SPONGE_MASS / (8 * np.prod(h)),
                            material=physx.PhysxMaterial(0.6, 0.5, 0.0))
        b.add_box_visual(half_size=h, material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#E8C547"), roughness=0.9))
        b.initial_pose = sapien.Pose([-0.15, 0.17, h[2]])
        self.sponge = b.build("sponge")
        # dirt cells: thin visual-only squares on the table, moved under it once cleaned
        self.cells = []
        nx, ny = self.CELLS
        for k in range(nx * ny):
            b = self.scene.create_actor_builder()
            b.add_box_visual(half_size=[self.CELL / 2 - 0.001, self.CELL / 2 - 0.001, 0.0005],
                             material=sapien.render.RenderMaterial(base_color=[0.33, 0.24, 0.16, 1], roughness=0.8))
            b.initial_pose = sapien.Pose([0, 0, -1 - 0.01 * k])
            self.cells.append(b.build_kinematic(f"dirt_{k}"))
        ix, iy = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        self.cell_offsets = torch.tensor(np.stack([(ix.ravel() - (nx - 1) / 2) * self.CELL,
                                                   (iy.ravel() - (ny - 1) / 2) * self.CELL], 1),
                                         dtype=torch.float32, device=self.device)  # (K, 2)
        self.clean = torch.zeros((self.num_envs, nx * ny), dtype=torch.bool, device=self.device)
        self.patch_center = torch.zeros((self.num_envs, 2), device=self.device)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            n = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))
            xyz = torch.zeros((n, 3))
            lo, hi = self.SPONGE_XY
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            xyz[:, 2] = self.SPONGE_HALF[2]
            q = randomization.random_quaternions(n, lock_x=True, lock_y=True, bounds=(-np.pi / 6, np.pi / 6))
            self.sponge.set_pose(Pose.create_from_pq(xyz, q))
            self.sponge.set_linear_velocity(torch.zeros((n, 3)))
            self.sponge.set_angular_velocity(torch.zeros((n, 3)))
            lo, hi = self.PATCH_XY
            self.patch_center[env_idx] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            self.clean[env_idx] = False
            self._place_cells(env_idx)

    def _place_cells(self, env_idx):
        for k, c in enumerate(self.cells):
            p = torch.zeros((len(env_idx), 3), device=self.device)
            p[:, :2] = self.patch_center[env_idx] + self.cell_offsets[k]
            p[:, 2] = torch.where(self.clean[env_idx, k], torch.full_like(p[:, 2], -1.0), torch.full_like(p[:, 2], 5e-4))
            c.set_pose(Pose.create_from_pq(p))  # GPU: applied with the other root poses at the next step

    # ------------------------------------------------------------------ cleaning
    def press_force(self):
        """Normal force of the sponge on the table (N)."""
        return self.scene.get_pairwise_contact_forces(self.sponge, self.table_scene.table)[:, 2].abs()

    def _covered(self):
        """(N, K): cell centers under the sponge's bottom face (sponge roughly flat)."""
        p = self.sponge.pose.p[:, None, :2]
        x = _rotate(self.sponge.pose.q, [1.0, 0, 0])[:, None, :2]
        x = x / torch.linalg.norm(x, dim=-1, keepdim=True)
        y = torch.stack([-x[..., 1], x[..., 0]], -1)
        c = self.patch_center[:, None] + self.cell_offsets[None] - p
        h = self.SPONGE_HALF
        return ((c * x).sum(-1).abs() < h[0]) & ((c * y).sum(-1).abs() < h[1])

    def _after_control_step(self):
        super()._after_control_step()
        low = (self.sponge.pose.p[:, 2] < self.SPONGE_HALF[2] + 0.005)  # lying on the table, not tipped on an edge
        newly = self._covered() & (low & (self.press_force() >= self.F_MIN))[:, None] & ~self.clean
        if newly.any():
            self.clean |= newly
            self._place_cells(torch.arange(self.num_envs, device=self.device))
            if self.gpu_sim_enabled:
                self.scene._gpu_apply_all()

    def evaluate(self):
        frac = self.clean.float().mean(1)
        return dict(success=self.clean.all(1), clean_frac=frac, press_force=self.press_force(),
                    is_grasped=self.agent.is_grasping(self.sponge))

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(sponge_pose=self.sponge.pose.raw_pose, patch_center=self.patch_center,
                       clean=self.clean.float(), press_force=self.press_force()[:, None],
                       tcp_to_sponge=self.sponge.pose.p - self.agent.tcp.pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """reach 1 + grasp 1 + [grasped] near the dirt 1 + pressing 1 + cleaned fraction 5; success 10."""
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - self.sponge.pose.p, dim=1))
        grasped = info["is_grasped"].float()
        dirty = (~self.clean).float()
        cpos = self.patch_center[:, None] + self.cell_offsets[None]
        d = (torch.linalg.norm(cpos - self.sponge.pose.p[:, None, :2], dim=-1) * dirty).sum(1) / dirty.sum(1).clamp(min=1)
        near = 1 - torch.tanh(5 * d)
        press = (info["press_force"] / self.F_MIN).clamp(max=1)
        reward = reach + grasped + grasped * (near + press) + 5 * info["clean_frac"]
        reward[info["success"]] = 10
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 10


def _rotate(q, v):
    v = torch.as_tensor(v, dtype=q.dtype, device=q.device).expand(len(q), 3)
    return rotation_conversions.quaternion_apply(q, v)
