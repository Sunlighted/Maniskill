from typing import Any, Union

import numpy as np
import sapien
import sapien.physx as physx
import torch

from mani_skill.agents.robots.panda import PandaWristCam
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.envs.tasks.tabletop import precision_meshes as pm
from mani_skill.envs.utils import randomization
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.geometry import rotation_conversions
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs import Pose
from mani_skill.utils.structs.types import SceneConfig, SimConfig

# MimicGen D0 placements, re-expressed for ManiSkill's table frame: robosuite puts the Panda base 0.56 m behind the
# table center, ManiSkill 0.615 m, so robot-relative positions are kept by shifting x by -0.055.
X_SHIFT = -0.055


@register_env("InsertKey-v1", max_episode_steps=300)
class InsertKeyEnv(BaseEnv):
    """
    **Task Description:**
    Pick up a key lying flat on the table by its head, turn it blade-down in the air, and push it down into the
    keyway on top of a lock standing on the table (the precision-insertion role of MimicGen Threading: pick a long
    thin part, reorient it by 90 deg, insert it into a small opening). The keyway's long axis runs along world y, so
    the natural insertion grasp points the gripper forward (+x) with the fingers closing along y.

    **Randomizations:**
    - Key xy in [-0.255, -0.105] x [0.15, 0.25] (MimicGen Threading_D0 needle bounds), yaw with the blade pointing
      toward the robot (-x) +-30 deg (as the Threading_D0 needle).
    - Lock at (-0.055, -0.15), fixed (kinematic), unless `lock_xy_range` / `lock_yaw_range` are given;
      `lock_dynamic=True` makes it a free body of mass `lock_mass` that can be pushed or tipped.

    **Success Conditions:**
    - The key is in the keyway (blade tip at least `SUCCESS_DEPTH` inside, within its cross-section, key axis within
      15 deg of the keyway axis) and has turned the lock's plug counterclockwise (seen from above) by `SUCCESS_TURN`; the
      plug is a revolute link of the lock limited to [0, `TURN_LIMIT`]. `require_turn=False` drops the turn.
    """

    SUPPORTED_ROBOTS = ["panda_wristcam"]
    agent: Union[PandaWristCam]

    # key: 32 x 26 x 20 mm plastic head (a car-key fob; lying flat, the fingertips reach only ~6 mm below its top, so a
    # thinner head is pinched by its top edge and pops out when the blade meets the keyway), 45 x 10 x 3 mm steel blade
    HEAD_HALF = (0.016, 0.013, 0.010)
    BLADE_LEN = 0.045
    BLADE_WIDTH = 0.010
    BLADE_HALF_T = 0.0015
    HEAD_DENSITY = 1500  # plastic fob with a metal insert and battery: 25 g
    BLADE_DENSITY = 7800  # steel: 10 g
    # lock: 5 x 6 x 7 cm housing with a square bore holding the turning plug (a 24.5 mm radius cap on the top face over
    # a 16.5 mm radius cylinder); keyway through the plug, 6 (x) x 15 (y) mm (1.5 / 2.5 mm clearance per side), 5 cm deep
    LOCK_DEPTH, LOCK_WIDTH, LOCK_HEIGHT = 0.05, 0.06, 0.07  # x depth kept at 5 cm: the hand passes over the -x edge
    SLOT_HALF = (0.003, 0.0075)
    SLOT_DEPTH = 0.05
    BORE_HALF = 0.017
    CAP_RADIUS, CAP_PROUD = 0.0245, 0.002  # >= sqrt(2) BORE_HALF: covers the bore corners
    BODY_RADIUS = 0.0165
    TURN_LIMIT = np.pi / 2
    SUCCESS_TURN = np.deg2rad(75)
    PLUG_FRICTION, PLUG_DAMPING = 0.01, 0.02  # N m, N m s / rad
    # pin tumblers: a drive (stiffness PIN_STIFFNESS) holds the plug at 0 until the blade is PIN_DEPTH deep in the
    # keyway; then its target follows the plug, leaving a few hundredths of a N m of resistance while the key turns it
    # (a finger grasp on the 14 mm thick key head slips above ~0.1 N m)
    PIN_DEPTH = 0.028
    PIN_STIFFNESS = 0.5
    SUCCESS_DEPTH = 0.03  # two thirds of the blade
    KEY_XY = ((-0.2 + X_SHIFT, 0.15), (-0.05 + X_SHIFT, 0.25))
    LOCK_XY = (0.0 + X_SHIFT, -0.15)

    def __init__(self, *args, robot_uids="panda_wristcam", robot_init_qpos_noise=0.02, lock_dynamic=False,
                 lock_mass=0.5, lock_xy_range=0.0, lock_yaw_range=0.0, require_turn=True, **kwargs):
        self.robot_init_qpos_noise = robot_init_qpos_noise
        self.require_turn = require_turn
        self.lock_dynamic = lock_dynamic
        self.lock_mass = lock_mass
        self.lock_xy_range = lock_xy_range
        self.lock_yaw_range = lock_yaw_range
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self):
        # small contact offset: with the default 2 cm the key generates idle contacts with every lock piece around the
        # keyway, and under GPU PhysX the finger-key contacts then soften (the fingers sink ~8 mm into the head and the
        # key pops out).
        # 50 position iterations: with the blade held on both sides of the keyway (cap + plug body) the GPU solver
        # at 20 lets the key twist out of the fingers instead of turning the plug (GPU oracle 30% -> 90%)
        return SimConfig(scene_config=SceneConfig(contact_offset=0.004, solver_position_iterations=50))

    @property
    def _default_sensor_configs(self):
        # in front of the robot, looking back and down: the key region (right) and the lock (left) at similar
        # distances; the hand comes from the far side, so the hanging key stays in view while it is inserted
        pose = sapien_utils.look_at([0.20, 0.30, 0.40], [-0.12, -0.02, 0.05])
        return [CameraConfig("base_camera", pose, 128, 128, 1.1, 0.01, 100)]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at([0.28, -0.36, 0.30], [-0.10, -0.02, 0.05])
        return CameraConfig("render_camera", pose, 512, 512, 0.9, 0.01, 100)

    def _load_agent(self, options: dict):
        super()._load_agent(options, sapien.Pose(p=[-0.615, 0, 0]))

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()

        m = pm.key_meshes(self.HEAD_HALF, self.BLADE_LEN, self.BLADE_WIDTH, self.BLADE_HALF_T)
        b = self.scene.create_actor_builder()
        # rubberized fob (static / dynamic friction 1.0 / 0.8): with the default 0.3 the GPU solver's softer finger
        # contacts let the key pop out of the pinch when its head touches the lock
        b.add_convex_collision_from_file(m["key_head"], density=self.HEAD_DENSITY,
                                         material=physx.PhysxMaterial(1.0, 0.8, 0.0))
        b.add_convex_collision_from_file(m["key_blade"], density=self.BLADE_DENSITY)
        b.add_visual_from_file(m["key_head"], material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#B5473A"), roughness=0.6))
        b.add_visual_from_file(m["key_blade"], material=sapien.render.RenderMaterial(
            base_color=[0.7, 0.7, 0.72, 1], roughness=0.4))
        b.initial_pose = sapien.Pose([0, 0.2, self.HEAD_HALF[2]])
        self.key = b.build("key")

        lk = pm.lock_meshes(self.LOCK_DEPTH, self.LOCK_WIDTH, self.LOCK_HEIGHT, self.BORE_HALF, self.SLOT_DEPTH + 0.004,
                            self.CAP_RADIUS, self.CAP_PROUD, self.BODY_RADIUS, self.SLOT_HALF, self.SLOT_DEPTH)
        boxes = pm.lock_body_boxes(self.LOCK_DEPTH, self.LOCK_WIDTH, self.LOCK_HEIGHT, self.BORE_HALF,
                                   self.SLOT_DEPTH + 0.004)
        vol = sum(8 * np.prod(h) for _, h in boxes)
        ab = self.scene.create_articulation_builder()
        housing = ab.create_link_builder()
        housing.set_name("housing")
        for c, h in boxes:
            housing.add_box_collision(sapien.Pose(c), h, density=self.lock_mass / vol)
        housing.add_visual_from_file(lk["lock_body"], material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#5A5F66"), metallic=0.3, roughness=0.5))
        plug = ab.create_link_builder(housing)
        plug.set_name("plug")
        for i in range(sum(k.startswith("lock_plug_") for k in lk)):
            plug.add_convex_collision_from_file(lk[f"lock_plug_{i}"], density=8500)
        plug.add_visual_from_file(lk["lock_plug"], material=sapien.render.RenderMaterial(
            base_color=sapien_utils.hex2rgba("#C9A24A"), metallic=0.6, roughness=0.4))
        # joint x axis = +z of the lock (q rotates x onto +z): positive angle = counterclockwise seen from above (the
        # Panda's insertion pose has joints 5 / 7 near their limits in the clockwise direction); the plug frame
        # coincides with the lock frame at angle 0
        jq = [np.sqrt(0.5), 0, -np.sqrt(0.5), 0]
        plug.set_joint_name("plug_joint")
        plug.set_joint_properties(type="revolute", limits=[[0.0, self.TURN_LIMIT]],
                                  pose_in_parent=sapien.Pose([0, 0, self.LOCK_HEIGHT], jq),
                                  pose_in_child=sapien.Pose([0, 0, self.LOCK_HEIGHT], jq),
                                  friction=self.PLUG_FRICTION, damping=self.PLUG_DAMPING)
        ab.initial_pose = sapien.Pose([*self.LOCK_XY, 0])
        self.lock = ab.build("lock", fix_root_link=not self.lock_dynamic)
        self.plug = self.lock.links_map["plug"]
        self.plug_joint = self.lock.joints_map["plug_joint"]
        self.plug_joint.set_drive_properties(self.PIN_STIFFNESS, self.PLUG_DAMPING)

        # keyway mouth on the plug's top surface, +x of this frame pointing up (out of the keyway)
        # key center of mass along its x axis (from the collision hulls): grasping there keeps gravity from swinging
        # the key about the finger axis
        import trimesh
        mh = trimesh.load(m["key_head"], force="mesh").convex_hull.volume * self.HEAD_DENSITY
        hb = trimesh.load(m["key_blade"], force="mesh").convex_hull
        mb = hb.volume * self.BLADE_DENSITY
        self.KEY_COM_X = float(mb * hb.center_mass[0] / (mh + mb))
        self.keyhole_offset = Pose.create_from_pq(p=torch.tensor([0, 0, self.LOCK_HEIGHT + self.CAP_PROUD], device=self.device),
                                                  q=torch.tensor([np.sqrt(0.5), 0, -np.sqrt(0.5), 0], device=self.device))
        self.tip_offset = Pose.create_from_pq(p=torch.tensor(
            [self.HEAD_HALF[0] + self.BLADE_LEN, 0, 0], device=self.device))

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict):
        with torch.device(self.device):
            n = len(env_idx)
            self.table_scene.initialize(env_idx)
            self.agent.robot.set_pose(sapien.Pose([-0.615, 0, 0]))

            lo, hi = self.KEY_XY
            xyz = torch.zeros((n, 3))
            xyz[:, :2] = randomization.uniform(torch.tensor(lo), torch.tensor(hi), size=(n, 2))
            xyz[:, 2] = self.HEAD_HALF[2]
            q = randomization.random_quaternions(n, lock_x=True, lock_y=True,
                                                 bounds=(np.pi - np.pi / 6, np.pi + np.pi / 6))
            self.key.set_pose(Pose.create_from_pq(xyz, q))

            xyz = torch.zeros((n, 3))
            xyz[:, :2] = torch.tensor(self.LOCK_XY)
            if self.lock_xy_range:
                xyz[:, :2] += randomization.uniform(-self.lock_xy_range, self.lock_xy_range, size=(n, 2))
            yaw = 0.0  # keyway long axis along world y
            q = randomization.random_quaternions(n, lock_x=True, lock_y=True,
                                                 bounds=(yaw - self.lock_yaw_range, yaw + self.lock_yaw_range))
            self.lock.set_root_pose(Pose.create_from_pq(xyz, q))
            self.lock.set_qpos(torch.zeros((n, 1)))
            self.lock.set_qvel(torch.zeros((n, 1)))
            self.lock.set_joint_drive_targets(torch.zeros((n, 1)), joints=[self.plug_joint])
            if self.lock_dynamic:
                self.lock.set_root_linear_velocity(torch.zeros((n, 3)))
                self.lock.set_root_angular_velocity(torch.zeros((n, 3)))

    def _before_control_step(self):
        super()._before_control_step()
        # the pins hold the plug only at its home angle: once the key is deep enough and the plug has turned, the pins
        # are sheared and do not re-engage until the plug is back home (a blade wobbling in its play never re-locks)
        q = self.turn_angle
        unlocked = (self._tip_in_keyhole()[0] > self.PIN_DEPTH) | (q > np.deg2rad(3))
        self.lock.set_joint_drive_targets(torch.where(unlocked, q, torch.zeros_like(q))[:, None],
                                          joints=[self.plug_joint])
        if self.gpu_sim_enabled:
            self.scene.px.gpu_apply_articulation_target_position()

    # ------------------------------------------------------------------ task geometry
    @property
    def keyhole_pose(self):
        """Keyway mouth on top of the plug (turns with it); +x points up out of the keyway, y along its long axis."""
        return self.plug.pose * self.keyhole_offset

    @property
    def turn_angle(self):
        """Plug angle, counterclockwise seen from above (0 = key insertion position)."""
        return self.lock.get_qpos()[:, 0]

    @property
    def tip_pose(self):
        return self.key.pose * self.tip_offset

    def _tip_in_keyhole(self):
        """Blade tip in the keyhole frame: (depth inside the keyway, |offset along the long axis|, |along the short|)."""
        p = (self.keyhole_pose.inv() * self.tip_pose).p
        return -p[:, 0], p[:, 1].abs(), p[:, 2].abs()

    def _axis_alignment(self):
        """cos of the angle between the key's blade direction and the keyway's inward axis."""
        return -(_rotate(self.key.pose.q, [1.0, 0, 0]) * _rotate(self.keyhole_pose.q, [1.0, 0, 0])).sum(1)

    def _lock_upright(self):
        return _rotate(self.lock.root.pose.q, [0.0, 0, 1])[:, 2] > np.cos(np.deg2rad(20))

    def evaluate(self):
        # a tip this deep below the mouth and inside the plug's radius can only be in the keyway; the slot
        # cross-section itself is too strict a test once the blade wobbles in its play while turning
        depth, lon, short = self._tip_in_keyhole()
        inserted = ((depth > self.SUCCESS_DEPTH) & (torch.sqrt(lon ** 2 + short ** 2) < self.BODY_RADIUS)
                    & (self._axis_alignment() > np.cos(np.deg2rad(15))))
        upright = self._lock_upright()
        turn = self.turn_angle
        turned = turn >= self.SUCCESS_TURN
        success = inserted & upright & (turned if self.require_turn else True)
        return dict(success=success, is_inserted=inserted, is_turned=turned, lock_upright=upright,
                    is_grasped=self.agent.is_grasping(self.key), insert_depth=depth, turn_angle=turn)

    def _get_obs_extra(self, info: dict):
        obs = dict(tcp_pose=self.agent.tcp.pose.raw_pose)
        if self.obs_mode_struct.use_state:
            obs.update(key_pose=self.key.pose.raw_pose, keyhole_pose=self.keyhole_pose.raw_pose,
                       turn_angle=self.turn_angle[:, None],
                       tcp_to_key=self.key.pose.p - self.agent.tcp.pose.p,
                       tip_to_keyhole=self.keyhole_pose.p - self.tip_pose.p)
        return obs

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        """reach head 1 + grasp 1 + [grasped] (pre-insert alignment 2 + insertion 2) + [inserted] turn 3, success 10."""
        reach = 1 - torch.tanh(5 * torch.linalg.norm(self.agent.tcp.pose.p - self.key.pose.p, dim=1))
        grasped = info["is_grasped"].float()
        hole = self.keyhole_pose
        pre = hole.p + _rotate(hole.q, [1.0, 0, 0]) * 0.03
        d_pre = torch.linalg.norm(self.tip_pose.p - pre, dim=1)
        align = self._axis_alignment().clamp(min=0)
        depth, lon, short = self._tip_in_keyhole()
        aligned = (lon < self.SLOT_HALF[1]) & (short < self.SLOT_HALF[0]) & (align > np.cos(np.deg2rad(10)))
        prealign = 0.5 * (1 - torch.tanh(10 * d_pre)) + 0.5 * align ** 4
        insert = (1 - torch.tanh(10 * (self.BLADE_LEN - depth).clamp(min=0))) * (aligned & (depth > -0.005)).float()
        reward = reach + grasped + grasped * (2 * prealign + 2 * insert)
        if self.require_turn:
            reward = reward + 3 * (self.turn_angle / self.SUCCESS_TURN).clamp(0, 1) * info["is_inserted"].float()
        else:
            reward = reward + 3 * insert
        reward = reward - 2 * (~self._lock_upright()).float()
        reward[info["success"]] = 10
        return reward

    def compute_normalized_dense_reward(self, obs: Any, action: torch.Tensor, info: dict):
        return self.compute_dense_reward(obs, action, info) / 10


def _rotate(q, v):
    """Rotate the fixed vector v by each quaternion (wxyz) in the batch q."""
    v = torch.as_tensor(v, dtype=q.dtype, device=q.device).expand(len(q), 3)
    return rotation_conversions.quaternion_apply(q, v)
