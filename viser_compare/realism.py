"""Appearance-only realism layer for stock ManiSkill tasks.

Variant "A" (sim/train): primitive visuals replaced by the fitted scanned mesh with a flat mean-albedo material.
Variant "G" (fake-real/eval): same fitted mesh with its scanned texture, HDR light, real Bridge tabletop, cables.
Variant "G+" (more realistic eval): G plus a 4K lab HDR seen past the table (checkered floor hidden), visual-only clutter on the table, satin Franka paint, and
cameras rendered at GPLUS_SUPERSAMPLE x the policy resolution then box-filtered down (pair with shader_config("G+")).
Graded Z (rasterized like A, each level adds one part of G): "Z1" scanned object textures, "Z2" + real tabletop
(and G primitive materials), "Z3" + HDR environment light and arm cables; "G" = Z3 ray traced.
Collision shapes are never touched; only visual records are rewritten at actor build time.
"""
import contextlib
import copy
import functools
import sys
import types
from pathlib import Path

import numpy as np
import sapien
import torch
import trimesh
from transforms3d.quaternions import mat2quat

from mani_skill import format_path
from mani_skill.sensors.camera import parse_sensor_configs, update_sensor_configs_from_dict
from mani_skill.utils.building.actor_builder import ActorBuilder
from mani_skill.utils.structs.pose import Pose

ROOT = Path(__file__).parent
YCB16K = ROOT / "assets_ycb16k"
BRIDGE = Path.home() / ".maniskill/data/tasks/bridge_v2_real2sim_dataset/custom/models"
CANON = ROOT / "assets_canon"
HDR_PATH = str(ROOT / "assets_hdr/industrial_workshop_foundry.hdr")
TABLE_TEX = str(ROOT / "assets_tex/bridge_table_diff.png")
VISER_ROOT = Path.home() / "VISER-A-visually-realistic-benchmark-for-evaluating-robot-manipulation-in-simulation"

# G+ settings
HDR_PLUS = str(ROOT / "assets_hdr/university_workshop_4k.hdr")  # Poly Haven, CC0
GPLUS_SUPERSAMPLE = 4  # render at 4x the policy resolution per side, box-filter down (like a real sensor + resize)
GPLUS_SPP = 8  # ray-tracing samples per rendered pixel (G: 32); x16 supersampling -> 128 per output pixel
# visual-only clutter: YCB objects used by none of the Daily tasks; N_SHOWN of them per episode, each in its own slot
DISTRACTORS = ["006_mustard_bottle", "013_apple", "025_mug", "055_baseball", "077_rubiks_cube", "026_sponge"]
N_SHOWN = 3
# table-top (x, y) slots beside the workspace (task objects and goals stay within |y| <= 0.2), +-2 cm jitter;
# a Daily task may override them with "distractor_slots" (at least N_SHOWN)
DISTRACTOR_SLOTS = [(x, y) for x in (-0.25, -0.1, 0.05) for y in (0.28, -0.28)]
# the precision tasks spread wider (key up to y = 0.3, nut handle up to y = 0.31): slots outside their workspaces
TASK_DISTRACTOR_SLOTS = {
    "InsertKey-v1": [(-0.3, -0.33), (-0.15, -0.34), (0.05, -0.34), (0.2, -0.25), (0.2, 0.3)],
    "AssembleNut-v1": [(-0.3, -0.2), (-0.1, -0.25), (0.1, -0.25), (-0.35, 0.38), (0.35, 0.3)],
    "SlidePuck-v1": [(-0.3, -0.33), (-0.15, -0.34), (-0.3, 0.33), (-0.15, 0.34), (0.38, 0.34)],  # all on the table (edge x = 0.48),
    "WipeTable-v1": [(-0.3, -0.3), (0.12, -0.3), (0.15, 0.05), (0.15, 0.3), (-0.3, 0.33)],
    "PlaceFragile-v1": [(-0.3, -0.3), (0.12, -0.3), (0.15, 0.05), (0.15, 0.3), (-0.3, 0.33)],
    "PushTee-v1": [(0.15, -0.3), (0.15, 0.3), (-0.3, 0.35), (0.2, 0.0), (-0.05, 0.35)],
    "BalanceBar-v1": [(-0.3, -0.3), (-0.12, -0.32), (0.08, -0.3), (0.2, 0.0), (0.2, 0.32)],
}

ASSETS = {
    "foam_brick": YCB16K / "061_foam_brick/google_16k/textured.obj",
    "sponge": YCB16K / "026_sponge/google_16k/textured.obj",
    "rubiks_cube": YCB16K / "077_rubiks_cube/google_16k/textured.obj",
    "wood_block": YCB16K / "036_wood_block/google_16k/textured.obj",
    "orange": BRIDGE / "orange/textured.dae",
}

# actor name (or prefix ending in "_") -> asset per visual record, cycled; None keeps the primitive
TASK_OBJECTS = {
    "PickCube-v1": {"cube": ["foam_brick"]},
    "PushCube-v1": {"cube": ["foam_brick"]},
    "PullCube-v1": {"cube": ["foam_brick"]},
    "StackCube-v1": {"cubeA": ["foam_brick"], "cubeB": ["sponge"]},
    "StackPyramid-v1": {"cubeA": ["foam_brick"], "cubeB": ["sponge"], "cubeC": ["rubiks_cube"]},
    "PullCubeTool-v1": {"l_shape_tool": ["wood_block"], "cube": ["foam_brick"]},
    "LiftPegUpright-v1": {"peg": ["foam_brick", "wood_block"]},
    "PegInsertionSide-v1": {"peg_": ["foam_brick", "wood_block"], "box_with_hole_": ["wood_block"]},
    "PlugCharger-v1": {"charger": [None, None, "foam_brick"], "receptacle": ["wood_block"]},
    "PlaceSphere-v1": {"sphere": ["orange"], "bin": ["wood_block"]},
    "RollBall-v1": {"ball": ["orange"]},
}
GOAL_NAMES = ("goal_site",)

# InsertKey-v1 / AssembleNut-v1 build their visuals from procedural meshes with UVs (precision_meshes.py). In A they
# carry the task's flat material; in G (fake real) the same mesh gets a textured PBR material of the same hue.
# Keyed by mesh-file name prefix: (texture file in assets_tex or None, base color, metallic, roughness).
TEX = ROOT / "assets_tex"
PRECISION_G = {
    "key_blade": ("steel-brushed.png", [1, 1, 1, 1], 1.0, 0.22),
    "key_head": (None, [0.62, 0.16, 0.12, 1], 0.0, 0.32),  # glossy red plastic, same hue as A
    "lock_body": ("steel-scratched.png", [0.42, 0.44, 0.47, 1], 0.8, 0.45),  # dark painted / worn steel
    "lock_plug": (None, [0.80, 0.63, 0.34, 1], 1.0, 0.32),  # polished brass, same hue as A
    "nut_ring": ("steel-scratched.png", [1, 1, 1, 1], 1.0, 0.35),
    "nut_handle": ("steel-scratched.png", [1, 1, 1, 1], 1.0, 0.35),
    "peg_": ("dark-wood.png", [1, 1, 1, 1], 0.0, 0.55),
}


# the newer tasks (BalanceBar, SlidePuck, WipeTable, PlaceFragile) build box / cylinder primitives: in G their render
# shapes get a PBR material by actor / link name (same hue as A): (texture or None, base color, metallic, roughness,
# transmission)
PRIMITIVE_G = {
    "bar": ("light-wood.png", [0.92, 0.72, 0.52, 1], 0.0, 0.55, 0.0),
    "post": ("steel-brushed.png", [0.62, 0.64, 0.68, 1], 0.9, 0.3, 0.0),
    "board": ("light-wood.png", [1.0, 0.97, 0.9, 1], 0.0, 0.25, 0.0),
    "puck": (None, [0.72, 0.16, 0.13, 1], 0.0, 0.22, 0.0),
    "glass": (None, [0.92, 0.97, 1.0, 1], 0.0, 0.03, 0.92),
    "coaster": (None, [0.18, 0.42, 0.31, 1], 0.0, 0.9, 0.0),
}


@functools.lru_cache(maxsize=None)
def _texture(name):
    return sapien.render.RenderTexture2D(str(TEX / name))


def _precision_material(rec):
    """G material for a procedural-mesh visual record, or None if the record is not one."""
    if rec.type != "file":
        return None
    fname = Path(rec.filename).name
    for prefix, (tex, color, metallic, rough) in PRECISION_G.items():
        if fname.startswith(prefix):
            m = sapien.render.RenderMaterial(base_color=color, metallic=metallic, roughness=rough)
            if tex:
                m.base_color_texture = _texture(tex)
            return m
    return None

REST_QPOS = np.array([0.0, np.pi / 8, 0, -np.pi * 5 / 8, 0, np.pi * 3 / 4, -np.pi / 4, 0.04, 0.04])
CABLE_CHAIN = ["camera_link", "panda_hand", "panda_link7", "panda_link6", "panda_link5",
               "panda_link4", "panda_link3", "panda_link2", "panda_link1", "panda_link0"]


# appearance parts of each variant; "rt": ray-traced cameras (G / G+ only)
LEVELS = {"A": set(), "Z1": {"obj"}, "Z2": {"obj", "table"}, "Z3": {"obj", "table", "light"},
          "G": {"obj", "table", "light", "rt"}, "G+": {"obj", "table", "light", "rt"}}


def shader_config(variant):
    """sensor_configs entries for a variant (rasterized variants: ManiSkill default shader). Sets SAPIEN's global
    ray-tracing options, so call it before building the env, and use one ray-traced variant per process."""
    if "rt" not in LEVELS[variant]:
        return {}
    if "VISER_env" not in sys.modules:  # VISER_env has no __init__.py
        pkg = types.ModuleType("VISER_env")
        pkg.__path__ = [str(VISER_ROOT / "VISER_env")]
        sys.modules["VISER_env"] = pkg
    from VISER_env.rt_shader_pack import apply_rt_soft_ao_runtime, build_rt_soft_ao_shader_config

    cfg = build_rt_soft_ao_shader_config(ray_tracing_samples_per_pixel=GPLUS_SPP if variant == "G+" else 32)
    apply_rt_soft_ao_runtime(cfg)
    return dict(shader_config=cfg)


def _srgb_to_linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def canonical_asset(key: str):
    """Scanned mesh re-posed to its oriented bounding box (centered, axes sorted by extent).

    Returns (glb path, full extents ascending, mean linear albedo).
    """
    CANON.mkdir(exist_ok=True)
    out = CANON / f"{key}.glb"
    meta = CANON / f"{key}.npz"
    if not meta.exists():
        m = trimesh.load(ASSETS[key], force="mesh")
        T = np.linalg.inv(m.bounding_box_oriented.primitive.transform)
        m.apply_transform(T)
        order = np.argsort(m.extents)
        P = np.eye(4)
        P[:3, :3] = np.eye(3)[order]
        if np.linalg.det(P[:3, :3]) < 0:
            P[0, :3] *= -1
        m.apply_transform(P)
        m.export(out)
        s = m.copy()
        if isinstance(s.visual.material, trimesh.visual.material.PBRMaterial):
            s.visual.material = s.visual.material.to_simple()
        _, _, colors = trimesh.sample.sample_surface(s, 20000, sample_color=True)
        albedo = _srgb_to_linear(colors[:, :3].astype(np.float64).mean(0) / 255)
        np.savez(meta, extents=m.extents, albedo=albedo)
    d = np.load(meta)
    return str(out), d["extents"], d["albedo"]


def _fit_record(rec, key, textured):
    """Replace a primitive box/sphere visual by the canonical mesh stretched to exactly fill it."""
    if rec.type == "box":
        half = np.asarray(rec.scale, dtype=np.float64)
    elif rec.type == "sphere":
        half = np.full(3, rec.radius)
    else:
        return rec
    if key is None:
        return rec  # explicitly kept primitive (e.g. metal charger pins)
    path, ext, albedo = canonical_asset(key)
    order = np.argsort(half)  # mesh axis k (k-th smallest) -> target axis order[k]
    R = np.zeros((3, 3))
    R[order, np.arange(3)] = 1
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    scale = 2 * half[order] / ext
    mat = None if textured else sapien.render.RenderMaterial(base_color=[*albedo, 1], roughness=0.5)
    return type(rec)(type="file", filename=path, scale=tuple(scale), material=mat,
                     pose=rec.pose * sapien.Pose(q=mat2quat(R)), name=rec.name)


# WipeTable-v1 dirt: one irregular stain over the whole 4 x 3 patch instead of 12 flat squares. Each cell (still its own
# actor, removed once wiped) becomes a gapless quad showing its part of the stain; outside the stain the texture is
# not stained. A: the stain shape in one flat colour; G / G+: coffee-brown with darker rim and grain.
STAIN_CELLS, STAIN_CELL = (4, 3), 0.03  # = WipeTableEnv.CELLS, CELL
STAIN_PX = 64  # texture pixels per cell (0.47 mm)


@functools.lru_cache(maxsize=None)
def _stain_field():
    """(mask, rgb) over the whole patch: image x = world x (cell ix), image row = world y (cell iy)."""
    nx, ny = STAIN_CELLS
    W, H = nx * STAIN_PX, ny * STAIN_PX
    rng = np.random.default_rng(3)
    ky, kx = np.meshgrid(np.fft.fftfreq(H), np.fft.fftfreq(W), indexing="ij")

    def smooth(sigma):
        g = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((H, W))) *
                                 np.exp(-(kx ** 2 + ky ** 2) * (2 * np.pi * sigma) ** 2 / 2)))
        return (g - g.mean()) / g.std()

    yy, xx = np.mgrid[:H, :W]
    r = np.sqrt(((xx + 0.5) / W - 0.5) ** 2 / 0.27 + ((yy + 0.5) / H - 0.5) ** 2 / 0.25)  # ~ ellipse filling the patch
    field = 1.15 - r + 0.22 * smooth(STAIN_PX / 4.5) + 0.08 * smooth(STAIN_PX / 13)
    mask = field > 0.25  # irregular blot
    rim = np.exp(-((field - 0.27) / 0.05) ** 2)  # coffee ring: pigment collects at the drying edge
    shade = 0.62 + 0.10 * smooth(STAIN_PX / 20) + 0.08 * smooth(STAIN_PX / 6) - 0.32 * rim
    rgb = np.clip(np.array([0.40, 0.26, 0.15])[None, None] * shade[..., None], 0, 1)
    return mask, rgb


@functools.lru_cache(maxsize=None)
def _stain_texture(textured):
    _, rgb = _stain_field()
    if not textured:
        rgb = np.broadcast_to(np.array([0.33, 0.24, 0.16]), rgb.shape)
    CANON.mkdir(exist_ok=True)
    out = CANON / f"stain_{'g' if textured else 'a'}.png"
    from PIL import Image
    Image.fromarray((rgb * 255).round().astype(np.uint8)).save(out)
    return str(out)


@functools.lru_cache(maxsize=None)
def _stain_quad(k):
    """Cell k's part of the stain as a flat mesh (z up, centred on the cell): one quad per stained texture pixel, so
    the outline is irregular in every renderer (the ray tracer ignores texture alpha); UVs index the stain texture."""
    nx, ny = STAIN_CELLS
    ix, iy = divmod(k, ny)  # WipeTableEnv: meshgrid(..., indexing="ij").ravel()
    n, h = STAIN_PX, STAIN_CELL / 2
    mask = _stain_field()[0][iy * n:(iy + 1) * n, ix * n:(ix + 1) * n]
    lines = []
    for j in range(n + 1):  # vertex (i, j): x along i, y along j
        for i in range(n + 1):
            lines.append(f"v {-h + 2 * h * i / n:.6f} {-h + 2 * h * j / n:.6f} 0\n")
    for j in range(n + 1):
        for i in range(n + 1):
            lines.append(f"vt {(ix + i / n) / nx:.6f} {1 - (iy + j / n) / ny:.6f}\n")  # OBJ v is bottom-up
    lines.append("vn 0 0 1\n")
    vid = lambda i, j: j * (n + 1) + i + 1
    for j, i in zip(*np.nonzero(mask)):
        a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
        lines.append(f"f {a}/{a}/1 {b}/{b}/1 {c}/{c}/1\nf {a}/{a}/1 {c}/{c}/1 {d}/{d}/1\n")
    out = CANON / f"stain_cell_{k}.obj"
    out.write_text("".join(lines))
    return str(out)


def _stain_record(rec, k, textured):
    mat = sapien.render.RenderMaterial(base_color=[1, 1, 1, 1], roughness=0.35 if textured else 0.8)
    mat.base_color_texture = sapien.render.RenderTexture2D(_stain_texture(textured))
    return type(rec)(type="file", filename=_stain_quad(k), scale=(1, 1, 1), material=mat,
                     pose=rec.pose * sapien.Pose([0, 0, 0.0004]), name=rec.name)


def _match(name, obj_map):
    for k, v in obj_map.items():
        if name == k or (k.endswith("_") and name.startswith(k)):
            return v
    return None


@contextlib.contextmanager
def swap_visuals(obj_map, textured):
    orig = ActorBuilder.build

    def build(self, name):
        keys = _match(name, obj_map)
        if name in GOAL_NAMES:
            # hidden goal markers still cast ray-traced shadows; shrink them to nothing
            for r in self.visual_records:
                r.radius, r.scale = 1e-5, (1e-5,) * 3
        elif keys and (textured or not obj_map.get("real_only")):  # real_only: A keeps the task's primitive
            self.visual_records = [_fit_record(r, keys[i % len(keys)], textured)
                                   for i, r in enumerate(self.visual_records)]
        elif obj_map.get("stain") and name.startswith("dirt_"):
            self.visual_records = [_stain_record(r, int(name.split("_")[1]), textured) for r in self.visual_records]
        elif textured:
            for r in self.visual_records:
                m = _precision_material(r)
                if m is not None:
                    r.material = m
        return orig(self, name)

    ActorBuilder.build = build
    try:
        yield
    finally:
        ActorBuilder.build = orig


def _seg_pose(a, b):
    """Pose of a SAPIEN cylinder (axis = local x) spanning world points a -> b."""
    x = (b - a) / np.linalg.norm(b - a)
    axis = np.cross([1.0, 0, 0], x)
    s, c = np.linalg.norm(axis), float(x[0])
    if s < 1e-8:
        q = [1, 0, 0, 0] if c > 0 else [0, 0, 0, 1]
    else:
        ang = np.arctan2(s, c)
        q = [np.cos(ang / 2), *(np.sin(ang / 2) * axis / s)]
    return sapien.Pose((a + b) / 2, q)


@functools.lru_cache(maxsize=None)
def _cable_layout(urdf_path, link_names):
    """Cable segments as (link name, pose in that link's frame, half length), laid out at REST_QPOS.

    Forward kinematics runs on a throwaway CPU SAPIEN scene, so this also works when the env itself uses GPU PhysX
    (where qpos cannot be set while the scene is still being built).
    """
    scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem()])
    loader = scene.create_urdf_loader()
    loader.fix_root_link = True
    art = loader.load(str(format_path(str(urdf_path))))
    art.set_qpos(REST_QPOS[: art.dof])
    poses = {l.name: l.entity_pose for l in art.links}
    chain = [n for n in CABLE_CHAIN if n in link_names and n in poses]
    P = [poses[n].p for n in chain]
    Q = []
    for i, p in enumerate(P):
        lat = np.cross(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)], [0, 0, 1.0])
        lat = lat / (np.linalg.norm(lat) + 1e-8)
        lat = lat if lat[1] >= 0 else -lat
        Q.append(p + 0.065 * lat + np.array([0, 0, 0.015]))
    out = []
    for i in range(len(Q) - 1):
        L = float(np.linalg.norm(Q[i + 1] - Q[i]))
        if L >= 1e-3:
            out.append((chain[i], poses[chain[i]].inv() * _seg_pose(Q[i], Q[i + 1]), L / 2 + 0.006))
    return tuple(out)


@functools.lru_cache(maxsize=None)
def _mesh_offset(path):
    """Shift that puts a scanned mesh's bbox bottom-center at its origin, so it rests on the table at z = 0."""
    lo, hi = trimesh.load(path, force="mesh").bounds
    return -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])


def _srgb_to_linear_t(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb_t(x):
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x.clamp(min=0) ** (1 / 2.4) - 0.055)


def _downsample(x, k, rgb):
    """(N, H, W, C) camera texture -> (N, H/k, W/k, C): rgb box-filtered in linear light, other textures subsampled."""
    if not rgb:
        return x[:, k // 2::k, k // 2::k]
    f = _srgb_to_linear_t(x.float() / 255).permute(0, 3, 1, 2)
    f = _linear_to_srgb_t(torch.nn.functional.avg_pool2d(f, k)).permute(0, 2, 3, 1)
    return (f * 255).round().clamp(0, 255).to(x.dtype)


class RealismMixin:
    """Mix in front of a ManiSkill task class; `realism` is "A" (sim), "G" (fake real), "G+" (more realistic) or a
    graded level "Z1" / "Z2" / "Z3" between A and G (LEVELS)."""

    def __init__(self, *args, realism="A", obj_map=None, distractor_slots=None, **kwargs):
        assert realism in LEVELS, realism
        self._parts = LEVELS[realism]
        self._realistic = "obj" in self._parts  # scanned object textures
        self._plus = realism == "G+"
        self._obj_map = obj_map or {}
        self._cables = []
        self._distractors = []
        self._distractor_slots = distractor_slots
        super().__init__(*args, **kwargs)

    def _load_lighting(self, options):
        super()._load_lighting(options)
        if "light" in self._parts:
            for sub in self.scene.sub_scenes:
                sub.set_environment_map(HDR_PLUS if self._plus else HDR_PATH)

    def _load_scene(self, options):
        with swap_visuals(self._obj_map, self._realistic):
            super()._load_scene(options)
        self._cables = []
        if "table" in self._parts:
            self._retexture_table()
            self._restyle_primitives()
        if "light" in self._parts and "camera_link" in self.agent.robot.links_map:
            self._build_cables()
        self._distractors = []
        if self._plus:
            self._hide_floor()
            self._repaint_robot()
            self._build_distractors()

    def _restyle_primitives(self):
        """G materials for named primitive actors / links (PRIMITIVE_G)."""
        objs = list(self.scene.actors.values()) + [l for a in self.scene.articulations.values() for l in a.links]
        for o in objs:
            spec = PRIMITIVE_G.get(o.name.split("/")[-1])
            if spec is None:
                continue
            tex, color, metallic, rough, trans = spec
            for obj in o._objs:
                ent = obj if hasattr(obj, "find_component_by_type") else obj.entity  # links hold physx components
                rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
                if rb is None:
                    continue
                for shape in rb.render_shapes:
                    for m in [p.material for p in getattr(shape, "parts", [])] or [shape.material]:
                        m.base_color, m.metallic, m.roughness = color, metallic, rough
                        if tex:
                            m.base_color_texture = _texture(tex)
                        if trans:
                            m.transmission, m.ior, m.transmission_roughness = trans, 1.5, 0.02

    def _retexture_table(self):
        """Real Bridge tabletop photo as the table albedo; UVs and geometry are untouched."""
        tex = sapien.render.RenderTexture2D(TABLE_TEX)
        table = getattr(self, "table_scene", None) or self.scene_builder
        for obj in table.table._objs:
            for shape in obj.find_component_by_type(sapien.render.RenderBodyComponent).render_shapes:
                for part in shape.parts:
                    m = part.material
                    m.base_color, m.base_color_texture = [1, 1, 1, 1], tex
                    m.roughness, m.metallic = 0.45, 0.0

    def _build_cables(self):
        """Visual-only cable from the wrist camera down the arm, rigidly attached per link (batched over envs)."""
        robot = self.agent.robot
        mat = sapien.render.RenderMaterial(base_color=[0.03, 0.03, 0.03, 1], roughness=0.6)
        for name, local, half_len in _cable_layout(self.agent.urdf_path, tuple(robot.links_map)):
            b = self.scene.create_actor_builder()
            b.add_cylinder_visual(radius=0.006, half_length=half_len, material=mat)
            b.initial_pose = sapien.Pose()  # placed by _update_cables
            self._cables.append((b.build_kinematic(name=f"cable_{len(self._cables)}"), robot.links_map[name], local))
        b = self.scene.create_actor_builder()
        b.add_box_visual(half_size=[0.012, 0.045, 0.02], material=sapien.render.RenderMaterial(
            base_color=[0.12, 0.12, 0.13, 1], metallic=0.8, roughness=0.35))
        b.initial_pose = sapien.Pose()
        self._cables.append((b.build_kinematic(name="cam_bracket"), robot.links_map["camera_link"],
                             sapien.Pose([-0.018, 0, 0])))

    def _hide_floor(self):
        """Checkered floor visual off (its collision plane stays), so the lab HDR is what lies past the table."""
        table = getattr(self, "table_scene", None) or self.scene_builder
        for obj in table.ground._objs:
            for c in obj.components:
                if isinstance(c, sapien.render.RenderBodyComponent):
                    c.visibility = 0

    def _repaint_robot(self):
        """The URDF's near-mirror white (roughness 0.1) and black (0.05) -> satin off-white paint and matte black."""
        for link in self.agent.robot.links:
            for obj in link._objs:
                body = obj.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                for shape in body.render_shapes if body else []:
                    for part in shape.parts:
                        m = part.material
                        if min(m.base_color[:3]) > 0.8:
                            m.base_color, m.roughness = [0.83, 0.83, 0.81, 1], 0.4
                        elif max(m.base_color[:3]) < 0.1:
                            m.roughness = 0.55

    def _build_distractors(self):
        for d in DISTRACTORS:
            path = str(YCB16K / d / "google_16k/textured.obj")
            b = self.scene.create_actor_builder()
            b.add_visual_from_file(path, pose=sapien.Pose(_mesh_offset(path)))
            b.initial_pose = sapien.Pose([0, 0, -10])  # placed by _place_distractors
            self._distractors.append(b.build_kinematic(name=f"distractor_{d}"))

    def _place_distractors(self, env_idx):
        """Random N_SHOWN distractors per env in distinct slots, random yaw; the rest parked under the floor.
        Runs after the task's own init, so the task's seeded initial state is the same as in A and G."""
        b, n = len(env_idx), len(self._distractors)
        slots = torch.tensor(self._distractor_slots or getattr(self, "_daily", {}).get("distractor_slots",
                                                                                         DISTRACTOR_SLOTS))
        slot = torch.rand(b, len(slots)).argsort(1)[:, :N_SHOWN]  # the shown distractors' slots
        rank = torch.rand(b, n).argsort(1).argsort(1)  # distractor i is shown iff rank < N_SHOWN
        for i, act in enumerate(self._distractors):
            shown = rank[:, i] < N_SHOWN
            p = torch.zeros(b, 3)
            p[:, :2] = slots[slot.gather(1, rank[:, i:i + 1].clamp(max=N_SHOWN - 1))[:, 0]]
            p[:, :2] += (torch.rand(b, 2) * 2 - 1) * 0.02
            p[:, 2] = torch.where(shown, 0.0, -10.0)
            yaw = torch.rand(b) * 2 * np.pi
            q = torch.stack([torch.cos(yaw / 2), torch.zeros(b), torch.zeros(b), torch.sin(yaw / 2)], 1)
            act.set_pose(Pose.create_from_pq(p=p.to(self.device), q=q.to(self.device)))

    def _setup_sensors(self, options):
        if self._plus:
            # sensors render at GPLUS_SUPERSAMPLE x the configured size; _get_obs_sensor_data filters back down
            if not hasattr(self, "_user_sensor_configs"):
                self._user_sensor_configs = self._custom_sensor_configs or {}
            user = self._user_sensor_configs
            cfgs = parse_sensor_configs(self._default_sensor_configs)
            cfgs.update(parse_sensor_configs(self.agent._sensor_configs))
            update_sensor_configs_from_dict(cfgs, copy.deepcopy(user))
            custom = copy.deepcopy(user)
            for name, c in cfgs.items():
                custom[name] = {**custom.get(name, {}), "width": c.width * GPLUS_SUPERSAMPLE,
                                "height": c.height * GPLUS_SUPERSAMPLE}
            self._custom_sensor_configs = custom
        super()._setup_sensors(options)

    def _get_obs_sensor_data(self, *args, **kwargs):
        obs = super()._get_obs_sensor_data(*args, **kwargs)
        if self._plus:
            for d in obs.values():
                for k, v in d.items():
                    d[k] = _downsample(v, GPLUS_SUPERSAMPLE, k == "rgb")
        return obs

    def get_sensor_params(self):
        params = super().get_sensor_params()
        if self._plus:
            k = GPLUS_SUPERSAMPLE
            for p in params.values():
                if "intrinsic_cv" in p:
                    K = p["intrinsic_cv"].clone()  # pixel centers: c' = (c + 0.5) / k - 0.5
                    K[..., :2, :2] /= k
                    K[..., :2, 2] = (K[..., :2, 2] + 0.5) / k - 0.5
                    p["intrinsic_cv"] = K
        return params

    def _update_cables(self):
        for act, link, local in self._cables:
            act.set_pose(link.pose * local)

    def get_obs(self, *args, **kwargs):
        # under GPU PhysX the links only get their post-reset poses after _initialize_episode, so refresh here too
        self._update_cables()
        return super().get_obs(*args, **kwargs)

    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        self._update_cables()
        if self._distractors:
            self._place_distractors(env_idx)

    def _after_control_step(self):
        super()._after_control_step()
        self._update_cables()


def make_env(env_id, realism, daily=False, **kwargs):
    """daily=True builds the registered everyday-object env (daily_envs.py, <Task>Daily-v1; env_id may be a variant
    name such as LiftPenUpright-v1) instead of re-skinning the stock task's primitives."""
    from mani_skill.utils.registration import REGISTERED_ENVS

    if daily:
        import daily_envs

        spec = REGISTERED_ENVS[daily_envs.daily_id(env_id)]
        return spec.cls(realism=realism, **{**spec.default_kwargs, **kwargs})
    spec = REGISTERED_ENVS[env_id]
    kwargs = {**spec.default_kwargs, **kwargs}
    env_cls = type(spec.cls.__name__ + "Realism", (RealismMixin, spec.cls), {})
    return env_cls(realism=realism, obj_map=TASK_OBJECTS.get(env_id, {}),
                   distractor_slots=TASK_DISTRACTOR_SLOTS.get(env_id), **kwargs)
