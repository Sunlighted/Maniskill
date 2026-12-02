"""Render the VISER PickCube task with visual-realism factors stacked one by one.

Physics/geometry are identical across all configs; only appearance changes.

Usage: render_realism.py <shader> <out.npz> [--hdr] [--texture] [--cables] [--real-table] [--seed N]
"""
import sys
import types

VISER_ROOT = "/home/Chenyang/VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation"
sys.path.insert(0, VISER_ROOT)
import gymnasium as gym
import numpy as np
import sapien
import mani_skill.envs  # noqa: F401
from mani_skill import ASSET_DIR
from mani_skill.utils.registration import register_env
from mani_skill.utils.scene_builder.table import TableSceneBuilder
from mani_skill.utils.structs.pose import Pose

# Bypass VISER_env/__init__.py (its Bridge envs need a forked ManiSkill); load only Franka submodules.
_pkg = types.ModuleType("VISER_env")
_pkg.__path__ = [VISER_ROOT + "/VISER_env"]
sys.modules["VISER_env"] = _pkg
from VISER_env.franka_openpi_pick_env import PickCubeFrankaOpenPIEnv  # noqa: E402

YCB_ID = "010_potted_meat_can"
HDR_PATH = "/home/Chenyang/ManiSkill/viser_compare/assets_hdr/industrial_workshop_foundry.hdr"
# Table surface cut from the real Bridge photo bridge_real_eval_1.png (perspective-rectified, mirror-tiled).
TABLE_TEX = "/home/Chenyang/ManiSkill/viser_compare/assets_tex/bridge_table_diff.png"
REST_QPOS = np.array([0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, -np.pi / 4, 0.04, 0.04])
# Cable route from the wrist camera down the arm to the base.
CABLE_CHAIN = ["camera_link", "panda_hand", "panda_link7", "panda_link6", "panda_link5",
               "panda_link4", "panda_link3", "panda_link2", "panda_link1", "panda_link0"]


def _seg_pose(a: np.ndarray, b: np.ndarray) -> sapien.Pose:
    """Pose of a SAPIEN cylinder (axis = local x) spanning world points a -> b."""
    d = b - a
    x = d / np.linalg.norm(d)
    axis = np.cross([1.0, 0, 0], x)
    s, c = np.linalg.norm(axis), float(np.dot([1.0, 0, 0], x))
    if s < 1e-8:
        q = [1, 0, 0, 0] if c > 0 else [0, 0, 0, 1]
    else:
        ang = np.arctan2(s, c)
        axis = axis / s
        q = [np.cos(ang / 2), *(np.sin(ang / 2) * axis)]
    return sapien.Pose((a + b) / 2, q)


def _mean_albedo(model_dir) -> list:
    """Mean color of the scanned texture, in linear space (base_color is linear, the PNG is sRGB)."""
    from PIL import Image

    t = np.asarray(Image.open(model_dir / "texture_map.png").convert("RGB")).astype(np.float64) / 255
    srgb = t[t.sum(-1) > 0.03].mean(0)  # skip empty atlas regions
    return list(np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4))


@register_env("PickCubeRealism-v1", max_episode_steps=240)
class PickCubeRealismEnv(PickCubeFrankaOpenPIEnv):
    """VISER PickCube with a YCB object and optional realism factors (appearance only)."""

    instruction = "pick up the can and place it on the target"

    def __init__(self, *args, use_hdr=False, use_texture=False, use_cables=False, use_real_table=False, **kwargs):
        self.use_hdr, self.use_texture, self.use_cables = use_hdr, use_texture, use_cables
        self.use_real_table = use_real_table
        info = __import__("json").load(open(ASSET_DIR / "assets/mani_skill2_ycb/info_pick_v0.json"))[YCB_ID]
        # Parent's _initialize_episode places the object at z = cube_half_size.
        self.cube_half_size = -info["bbox"]["min"][2] * info["scales"][0]
        self._ycb_scale = info["scales"][0]
        super().__init__(*args, **kwargs)

    def _load_lighting(self, options: dict):
        super()._load_lighting(options)
        if self.use_hdr:
            for sub in self.scene.sub_scenes:
                sub.set_environment_map(HDR_PATH)

    def _load_scene(self, options: dict):
        self.table_scene = TableSceneBuilder(self, robot_init_qpos_noise=self.robot_init_qpos_noise)
        self.table_scene.build()
        if self.use_real_table:
            self._retexture_table()

        # Same collision + visual mesh on both sides; only the material differs.
        model_dir = ASSET_DIR / "assets/mani_skill2_ycb/models" / YCB_ID
        builder = self.scene.create_actor_builder()
        s = [self._ycb_scale] * 3
        builder.add_multiple_convex_collisions_from_file(str(model_dir / "collision.ply"), scale=s, density=1000)
        flat = None if self.use_texture else sapien.render.RenderMaterial(base_color=[*_mean_albedo(model_dir), 1])
        builder.add_visual_from_file(str(model_dir / "textured.obj"), scale=s, material=flat)
        builder.initial_pose = sapien.Pose(p=[0, 0, self.cube_half_size])
        self.cube = builder.build(name="ycb_object")

        # Goal marker has no render body at all: under RT a hidden visual still casts a shadow.
        gb = self.scene.create_actor_builder()
        gb.initial_pose = sapien.Pose()
        self.goal_site = gb.build_kinematic(name="goal_site")

        self._cables = []
        if self.use_cables:
            self._build_cables()

    def _retexture_table(self):
        """Swap the table's albedo for the real Bridge tabletop photo; UVs and geometry are untouched."""
        tex = sapien.render.RenderTexture2D(TABLE_TEX)
        for obj in self.table_scene.table._objs:
            rb = obj.find_component_by_type(sapien.render.RenderBodyComponent)
            for shape in rb.render_shapes:
                for part in shape.parts:
                    m = part.material
                    m.base_color = [1, 1, 1, 1]
                    m.base_color_texture = tex
                    m.roughness = 0.45  # glossy laminate, as in the photo
                    m.metallic = 0.0

    def _build_cables(self):
        """Visual-only cable segments rigidly attached to each link (computed at the rest pose)."""
        robot = self.agent.robot
        robot.set_qpos(REST_QPOS)
        links = [robot.links_map[n] for n in CABLE_CHAIN if n in robot.links_map]
        P = [l.pose.sp.p for l in links]
        # Offset the cable to the side of the arm so it is not hidden inside the link meshes.
        Q = []
        for i, p in enumerate(P):
            d = P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]
            lat = np.cross(d, [0, 0, 1.0])
            lat = lat / (np.linalg.norm(lat) + 1e-8)
            lat = lat if lat[1] >= 0 else -lat  # route on the +y side (facing the cameras)
            Q.append(p + 0.065 * lat + np.array([0, 0, 0.015]))
        cable_mat = sapien.render.RenderMaterial(base_color=[0.03, 0.03, 0.03, 1], roughness=0.6)
        for i in range(len(Q) - 1):
            a, b = Q[i], Q[i + 1]
            L = float(np.linalg.norm(b - a))
            if L < 1e-3:
                continue
            bld = self.scene.create_actor_builder()
            bld.add_cylinder_visual(radius=0.006, half_length=L / 2 + 0.006, material=cable_mat)
            bld.initial_pose = _seg_pose(a, b)
            act = bld.build_kinematic(name=f"cable_{i}")
            self._cables.append((act, links[i], links[i].pose.sp.inv() * _seg_pose(a, b)))
        # Wrist camera bracket (dark aluminium plate) behind the RealSense.
        cam = robot.links_map["camera_link"]
        bld = self.scene.create_actor_builder()
        bld.add_box_visual(half_size=[0.012, 0.045, 0.02],
                           material=sapien.render.RenderMaterial(base_color=[0.12, 0.12, 0.13, 1], metallic=0.8, roughness=0.35))
        local = sapien.Pose([-0.018, 0, 0])
        bld.initial_pose = cam.pose.sp * local
        self._cables.append((bld.build_kinematic(name="cam_bracket"), cam, local))

    def _update_cables(self):
        for act, link, local in self._cables:
            act.set_pose(Pose.create(link.pose.sp * local))

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self._update_cables()

    def _after_control_step(self):
        super()._after_control_step()
        self._update_cables()


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("shader")
    ap.add_argument("out")
    for f in ("hdr", "texture", "cables", "real-table"):
        ap.add_argument(f"--{f}", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    shader, out, seed = a.shader, a.out, a.seed
    if shader == "rt_soft_ao":
        from VISER_env.rt_shader_pack import RT_SOFT_AO_SHADER_CONFIG, apply_rt_soft_ao_runtime

        apply_rt_soft_ao_runtime()
        cfg = dict(shader_config=RT_SOFT_AO_SHADER_CONFIG)
    else:
        cfg = dict(shader_pack=shader)
    env = gym.make("PickCubeRealism-v1", obs_mode="rgb+segmentation", render_mode="rgb_array", num_envs=1,
                   sim_backend="cpu", control_mode="pd_ee_target_delta_pose", sensor_configs=cfg,
                   human_render_camera_configs=cfg, use_hdr=a.hdr, use_texture=a.texture, use_cables=a.cables,
                   use_real_table=a.real_table)
    obs, _ = env.reset(seed=seed)
    u = env.unwrapped
    data = {}
    for k, v in obs["sensor_data"].items():
        data[k] = v["rgb"][0].cpu().numpy()
        data[k + "__seg"] = v["segmentation"][0, ..., 0].cpu().numpy()
    data["render_camera"] = env.render()[0].cpu().numpy()
    # segmentation ids -> names, for greenscreen compositing
    names = {int(i): o.name for i, o in u.segmentation_id_map.items()}
    data["seg_names"] = np.array([f"{i}:{n}" for i, n in names.items()])
    np.savez(out, **data)
    print(out, {k: v.shape for k, v in data.items() if "seg" not in k})
    env.close()
