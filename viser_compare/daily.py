"""Swap task primitives for everyday objects (collision + visual), identical in sim (A) and fake-real (G).

Collision: ManiSkill's convex-decomposed YCB / Bridge collision meshes.
Visual: YCB google_16k (4K texture) registered onto the collision frame by ICP; flat mean albedo in A.
Object frame: bounding-box center at the origin, chosen axis up, so tasks keep using "z = half height" spawns.
"""
from pathlib import Path

import numpy as np
import sapien
import torch
import trimesh
from transforms3d.euler import euler2mat
from transforms3d.quaternions import mat2quat

from mani_skill.utils.building.actor_builder import ActorBuilder
from mani_skill.utils.structs.pose import Pose

ROOT = Path(__file__).parent
YCB = Path.home() / ".maniskill/data/assets/mani_skill2_ycb/models"
YCB16K = ROOT / "assets_ycb16k"
BRIDGE = Path.home() / ".maniskill/data/tasks/bridge_v2_real2sim_dataset/custom/models"
CACHE = ROOT / "assets_canon"

# key -> (visual file, collision file, reference mesh in collision frame or None if same frame, rotation to apply
#         [, anchor: "center" (bbox center at origin, default) or "min_x" (bbox min x at origin, like the L tool's handle end)])
OBJECTS = {
    "meat_can": (YCB16K / "010_potted_meat_can/google_16k/textured.obj", YCB / "010_potted_meat_can/collision.ply",
                 YCB / "010_potted_meat_can/textured.obj", (0, 0, 0)),
    "pudding_box": (YCB16K / "008_pudding_box/google_16k/textured.obj", YCB / "008_pudding_box/collision.ply",
                    YCB / "008_pudding_box/textured.obj", (0, 0, 0)),
    "gelatin_box": (YCB16K / "009_gelatin_box/google_16k/textured.obj", YCB / "009_gelatin_box/collision.ply",
                    YCB / "009_gelatin_box/textured.obj", (0, 0, 0)),
    "marker": (YCB16K / "040_large_marker/google_16k/textured.obj", YCB / "040_large_marker/collision.ply",
               YCB / "040_large_marker/textured.obj", (0, 0, -np.pi / 2)),  # long axis y -> x
    "hammer": (YCB16K / "048_hammer/google_16k/textured.obj", YCB / "048_hammer/collision.ply",
               YCB / "048_hammer/textured.obj", (0, 0, -np.pi / 2), "min_x"),  # handle -> head along +x
    "tennis_ball": (YCB16K / "056_tennis_ball/google_16k/textured.obj", YCB / "056_tennis_ball/collision.ply",
                    YCB / "056_tennis_ball/textured.obj", (0, 0, 0)),
    # LiftPegUpright variants: long axis -> x
    "sugar_box": (YCB16K / "004_sugar_box/google_16k/textured.obj", YCB / "004_sugar_box/collision.ply",
                  YCB / "004_sugar_box/textured.obj", (0, np.pi / 2, 0)),
    "coke_can_x": (BRIDGE / "coke_can/textured.dae", BRIDGE / "coke_can/collision.obj", None, (0, 0, -np.pi / 2)),
    "plum": (YCB16K / "018_plum/google_16k/textured.obj", YCB / "018_plum/collision.ply",
             YCB / "018_plum/textured.obj", (0, 0, 0)),
    "bowl": (YCB16K / "024_bowl/google_16k/textured.obj", YCB / "024_bowl/collision.ply",
             YCB / "024_bowl/textured.obj", (0, 0, 0)),
}

SPHERE_COLLISION = {"tennis_ball"}


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _load(path):
    m = trimesh.load(path, force="mesh")
    if isinstance(getattr(m.visual, "material", None), trimesh.visual.material.PBRMaterial):
        m.visual.material = m.visual.material.to_simple()
    return m


def prepare(key):
    """Returns dict(vis=4x4, col=4x4, extents, albedo) mapping each file into the canonical object frame."""
    CACHE.mkdir(exist_ok=True)
    f = CACHE / f"daily_{key}.npz"
    if not f.exists():
        vis_path, col_path, ref_path, rot, *anchor = OBJECTS[key]
        vis = _load(vis_path)
        reg = np.eye(4)
        if ref_path is not None:
            ref = trimesh.load(ref_path, force="mesh")
            reg, cost = trimesh.registration.mesh_other(vis, ref, samples=3000, scale=False,
                                                        icp_first=20, icp_final=100, reflection=False)
            print(f"[daily] {key}: ICP cost {cost:.2e}")
        col = trimesh.load(col_path, force="mesh")
        R = np.eye(4)
        R[:3, :3] = euler2mat(*rot)
        col.apply_transform(R)
        if anchor == ["min_x"]:
            # tools: align the in-plane principal axis with x, wide end (head) towards +x
            xy = col.vertices[:, :2] - col.vertices[:, :2].mean(0)
            ax = np.linalg.eigh(xy.T @ xy)[1][:, -1]
            Y = np.eye(4)
            Y[:3, :3] = euler2mat(0, 0, -np.arctan2(ax[1], ax[0]))
            v = col.vertices @ Y[:3, :3].T
            x0, x1 = v[:, 0].min(), v[:, 0].max()
            tip, base = v[v[:, 0] > x1 - 0.2 * (x1 - x0)], v[v[:, 0] < x0 + 0.2 * (x1 - x0)]
            if np.ptp(tip[:, 1]) < np.ptp(base[:, 1]):
                Y[:3, :3] = euler2mat(0, 0, np.pi) @ Y[:3, :3]
            col.apply_transform(Y)
            R = Y @ R
        C = np.eye(4)
        C[:3, 3] = -col.bounds.mean(0)
        if anchor == ["min_x"]:
            C[0, 3] = -col.bounds[0, 0]
        col_T = C @ R
        _, _, colors = trimesh.sample.sample_surface(vis, 20000, sample_color=True)
        albedo = _srgb_to_linear(colors[:, :3].astype(np.float64).mean(0) / 255)
        np.savez(f, vis=col_T @ reg, col=col_T, extents=col.extents, albedo=albedo)
    return dict(np.load(f))


def _pose(T, s):
    return sapien.Pose(p=s * T[:3, 3], q=mat2quat(T[:3, :3]))


def half_extents(key, scale=1.0):
    return prepare(key)["extents"] * scale / 2


def rebuild(builder: ActorBuilder, key, scale, textured):
    """Replace all collision/visual records of `builder` by the everyday object."""
    vis_path, col_path = OBJECTS[key][:2]
    meta = prepare(key)
    old = builder.collision_records[0] if builder.collision_records else None
    builder.collision_records, builder.visual_records = [], []
    kw = {} if old is None else dict(material=old.material, density=old.density)
    if key in SPHERE_COLLISION:
        # convex hulls of scanned balls are polyhedra that topple onto a facet instead of rolling
        builder.add_sphere_collision(radius=float(meta["extents"].mean() * scale / 2), **kw)
    else:
        builder.add_multiple_convex_collisions_from_file(str(col_path), scale=[scale] * 3,
                                                         pose=_pose(meta["col"], scale), **kw)
    mat = None if textured else sapien.render.RenderMaterial(base_color=[*meta["albedo"], 1], roughness=0.5)
    builder.add_visual_from_file(str(vis_path), scale=[scale] * 3, pose=_pose(meta["vis"], scale), material=mat)


def _stack_init(env, env_idx):
    """Spread the two boxes apart: StackCube's sampler assumes 4 cm cubes. Partial resets: only env_idx is touched."""
    b = len(env_idx)
    pa, pb = env.cubeA.pose.p[env_idx], env.cubeB.pose.p[env_idx]
    qa, qb = env.cubeA.pose.q[env_idx], env.cubeB.pose.q[env_idx]
    ang = torch.rand(b, device=env.device) * 2 * np.pi
    d = 0.13
    p = pb.clone()
    p[:, 0] = pa[:, 0] + d * torch.cos(ang)
    p[:, 1] = pa[:, 1] + d * torch.sin(ang)
    p[:, 2] = env._daily_half["cubeB"][2]
    env.cubeB.set_pose(Pose.create_from_pq(p=p, q=qb))
    q = pa.clone()
    q[:, 2] = env._daily_half["cubeA"][2]
    env.cubeA.set_pose(Pose.create_from_pq(p=q, q=qa))


def _place_init(env, env_idx):
    """Shift the bowl away from the plum's spawn zone and rest it on the table. Partial resets: only env_idx."""
    p = env.bin.pose.p[env_idx].clone()
    p[:, 0] += 0.05
    p[:, 2] = env._daily_half["bin"][2]
    env.bin.set_pose(Pose.create_from_pq(p=p, q=env.bin.pose.q[env_idx]))


def _lift_attrs(h):
    # the stock spawn rolls the peg 90 deg about its long axis, so it lies at height h[1]
    return dict(peg_half_length=float(h["peg"][0]), peg_half_width=float(h["peg"][1]))


# task name -> objects {actor name: (key, scale)}, size attributes derived from the objects, extra init;
# "base" is the stock env a variant builds on (defaults to the task name itself); max_steps ~= 1.5x the median
# length of the converted pd_ee_delta_pose motion-planning demos, rounded to 50 (stock limit if absent)
TASKS = {
    # the 12 cm coke can reaches the wrist camera at the rest pose, so use the 8 cm meat can
    "PickCube-v1": dict(max_steps=150, objects={"cube": ("meat_can", 1.0)},
                        attrs=lambda h: dict(cube_half_size=float(h["cube"][2]))),
    "PushCube-v1": dict(max_steps=150, objects={"cube": ("pudding_box", 1.0)},
                        attrs=lambda h: dict(cube_half_size=float(h["cube"][2]))),
    "PullCube-v1": dict(max_steps=150, objects={"cube": ("gelatin_box", 1.0)},
                        attrs=lambda h: dict(cube_half_size=float(h["cube"][2]))),
    "RollBall-v1": dict(objects={"ball": ("tennis_ball", 1.0)},
                        attrs=lambda h: dict(ball_radius=float(h["ball"].mean()))),
    # hammer as the L tool: the head is the hook; the handle end sits at the tool origin as before
    # G+ clutter on the +y side only: the hammer spawns in [-0.3, -0.1]^2 and the can at y in [-0.25, 0.05]
    "PullCubeTool-v1": dict(max_steps=400, objects={"l_shape_tool": ("hammer", 0.8), "cube": ("meat_can", 0.6)},
                            distractor_slots=[(-0.25, 0.28), (-0.1, 0.28), (0.05, 0.28), (0.2, 0.3)],
                            attrs=lambda h: dict(height=float(2 * h["l_shape_tool"][2]),
                                                 handle_length=float(2 * h["l_shape_tool"][0]),
                                                 cube_half_size=float(h["cube"][2]),
                                                 cube_size=float(2 * h["cube"][2]))),
    "StackCube-v1": dict(max_steps=250, objects={"cubeA": ("gelatin_box", 0.8), "cubeB": ("pudding_box", 1.0)},
                         attrs=lambda h: {}, init=_stack_init),
    # stand a lying object upright; rest_up = object-frame "up" of each end it can stand on (calibrate_upright.py)
    "LiftPegUpright-v1": dict(max_steps=600, objects={"peg": ("sugar_box", 1.0)}, attrs=_lift_attrs,
                              rest_up=[(0.9997, -0.0104, -0.0227), (-0.999, 0.0183, 0.0414)]),
    "LiftPenUpright-v1": dict(max_steps=600, base="LiftPegUpright-v1", objects={"peg": ("marker", 1.0)}, attrs=_lift_attrs,
                              rest_up=[(0.9992, 0.0351, -0.0166)]),  # only the cap end can stand
    "LiftCanUpright-v1": dict(max_steps=600, base="LiftPegUpright-v1", objects={"peg": ("coke_can_x", 1.0)}, attrs=_lift_attrs,
                              rest_up=[(1.0, 0.0, 0.0), (-1.0, 0.0, -0.0001)]),
    # its camera sits low at x = 0.3, so keep G+ clutter away from the lens
    "PlaceSphere-v1": dict(max_steps=300, objects={"sphere": ("plum", 0.75), "bin": ("bowl", 0.6)},
                           distractor_slots=[(-0.25, 0.28), (-0.1, 0.28), (-0.25, -0.28), (-0.1, -0.28)],
                           attrs=lambda h: dict(radius=float(h["sphere"][2])), init=_place_init),
}


class DailyMixin:
    """Put after RealismMixin (uses self._realistic). Pass daily=<stock env id> or a TASKS entry."""

    def __init__(self, *args, daily=None, **kwargs):
        self._daily = TASKS[daily] if isinstance(daily, str) else daily
        self._daily_half = {n: half_extents(k, s) for n, (k, s) in self._daily["objects"].items()}
        super().__init__(*args, **kwargs)

    def _load_scene(self, options):
        for k, v in self._daily["attrs"](self._daily_half).items():
            setattr(self, k, v)
        orig, objects, textured = ActorBuilder.build, self._daily["objects"], self._realistic

        def build(builder, name):
            if name in objects:
                rebuild(builder, *objects[name], textured)
            return orig(builder, name)

        ActorBuilder.build = build
        try:
            super()._load_scene(options)
        finally:
            ActorBuilder.build = orig

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        if "init" in self._daily:
            self._daily["init"](self, env_idx)
