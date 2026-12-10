"""Per-env domain randomization of the Daily tasks: the training simulators of our method (calibrated p(xi)) and of
the DR baselines (broad prior). Same parameterization as the gap axes of gaps.py, so p(xi) is directly comparable to
the "real" settings.

xi (nominal value):
  build time, fixed per env until the env is reconfigured (T_p):
    friction     (1)  task objects' static / dynamic friction scale
    mass         (1)  task objects' density (mass) scale
    restitution  (0)  task objects' restitution
    finger       (1)  gripper finger friction scale
  per episode, resampled at every reset:
    delay        (0)  control steps an action reaches the controller late (T_c)
    gain         (1)  arm delta-pose command scale (T_c)
    rho          (1)  task objects' xy spawn offsets from their nominal mean scaled (rho_0)
    tol          (1)  success criterion tightened by tol, gaps.py tol:k (R)
Visual DR (coverage of Z; uses none of the Z1-Z3 / G assets: no scanned texture of a task object, no Bridge tabletop,
no G / G+ HDR): per env random object / table / floor materials from a texture bank (other YCB objects' textures,
generic wood / metal textures, procedural patterns), ambient + directional lights, optional environment map from the
two HDRs unused by the eval variants, optional arm cables of random thickness / colour. Physics, collision shapes and
cameras are never changed by visual DR.

Parametric visual DR (the baselines that estimate Z like a physics parameter, baselines/): when the spec has any
VIS_PARAMS key (and visual=True), the visual draws of each env are given by these values instead of random ones:
    vis_ambient (ambient light), vis_light (intensity of the nominal scene's two directional lights), vis_warm
    (colour tint, -1 cold .. 1 warm), vis_table / vis_obj / vis_floor (texture bank index, -1 = the nominal A look),
    vis_envmap (0 none, 1 / 2 one of DR_HDRS), vis_cable (arm cable radius, 0 = none); the nominal values
    (VIS_NOMINAL) render exactly like variant A

Usage: env = make_dr_env(task, num_envs, spec, seed, visual=True); the env applies rho / tol itself; delay / gain
are applied by env.unwrapped.dr_control (fp.rollout.Rollout calls it); env.unwrapped.dr_values() gives the current
per-env xi. spec: {name: Dist | float}; names left out stay nominal.
"""
import copy
import functools
from pathlib import Path

import numpy as np
import sapien
import torch
from sapien import physx

from human_oracle import OBJECTS
from mani_skill.utils.building.actor_builder import ActorBuilder
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose

ROOT = Path(__file__).parent
DR_ASSETS = ROOT / "assets_dr"  # generated texture bank (gitignored, rebuilt on demand)

NOMINAL = dict(friction=1.0, mass=1.0, restitution=0.0, finger=1.0, delay=0, gain=1.0, rho=1.0, tol=1.0)
BUILD_PARAMS = ("friction", "mass", "restitution", "finger")
EPISODE_PARAMS = ("delay", "gain", "rho", "tol")
DEFAULT_FRICTION = 0.3  # ManiSkill default material (static = dynamic), restitution 0


class Dist:
    """1-D distribution on a grid of support points with probabilities. Continuous parameters sample a point and
    jitter it uniformly within its grid cell (in log space for log grids); integer ones return the point."""

    def __init__(self, points, probs=None, log=False, integer=False):
        self.points = np.asarray(points, dtype=np.float64)
        p = np.ones(len(self.points)) if probs is None else np.asarray(probs, dtype=np.float64)
        self.probs = p / p.sum()
        self.log, self.integer = log, integer

    def sample(self, n, rng):
        i = rng.choice(len(self.points), size=n, p=self.probs)
        if self.integer or len(self.points) == 1:
            return self.points[i]
        x = np.log(self.points) if self.log else self.points
        edges = np.r_[x[0], (x[1:] + x[:-1]) / 2, x[-1]]
        v = rng.uniform(edges[i], edges[i + 1])
        return np.exp(v) if self.log else v

    def mean(self):
        return float((self.points * self.probs).sum())

    def quantile(self, q):
        c = np.cumsum(self.probs)
        return float(self.points[min(np.searchsorted(c, q), len(c) - 1)])

    def to_dict(self):
        return dict(points=self.points.tolist(), probs=self.probs.tolist(), log=self.log, integer=self.integer)

    @classmethod
    def from_dict(cls, d):
        return cls(d["points"], d["probs"], d["log"], d["integer"])


# broad prior (the DR baselines' training distribution and our calibration's prior): covers every gap setting
PRIOR = dict(
    friction=Dist(np.geomspace(0.15, 2.0, 23), log=True),
    mass=Dist(np.geomspace(0.5, 8.0, 21), log=True),
    restitution=Dist(np.linspace(0.0, 0.5, 11)),
    finger=Dist(np.geomspace(0.5, 2.0, 11), log=True),
    delay=Dist(np.arange(0, 6), integer=True),
    gain=Dist(np.geomspace(0.5, 2.0, 21), log=True),
    rho=Dist(np.linspace(0.7, 2.5, 19)),
    tol=Dist(np.linspace(1.0, 3.0, 21)),  # only tightening: a looser real criterion does not hurt a k = 1 policy
)


VIS_PARAMS = ("vis_ambient", "vis_light", "vis_warm", "vis_table", "vis_obj", "vis_floor", "vis_envmap", "vis_cable")
VIS_NOMINAL = dict(vis_ambient=0.3, vis_light=1.0, vis_warm=0.0, vis_table=-1, vis_obj=-1, vis_floor=-1, vis_envmap=0,
                   vis_cable=0.0)
VIS_INTEGER = ("vis_table", "vis_obj", "vis_floor", "vis_envmap")


def vis_prior():
    """Broad prior over the parametric visual space (indices over the texture bank, built on first use)."""
    nb = len(texture_bank())
    return dict(vis_ambient=Dist(np.linspace(0.1, 0.6, 11)), vis_light=Dist(np.linspace(0.4, 2.0, 17)),
                vis_warm=Dist(np.linspace(-1, 1, 11)), vis_table=Dist(np.arange(-1, nb), integer=True),
                vis_obj=Dist(np.arange(-1, nb), integer=True), vis_floor=Dist(np.arange(-1, nb), integer=True),
                vis_envmap=Dist(np.arange(0, 3), integer=True), vis_cable=Dist(np.linspace(0.0, 0.012, 7)))


def spec_to_dict(spec):
    return {k: (v.to_dict() if isinstance(v, Dist) else float(v)) for k, v in spec.items()}


def spec_from_dict(d):
    return {k: (Dist.from_dict(v) if isinstance(v, dict) else v) for k, v in d.items()}


def _draw(spec, name, n, rng, idx=None):
    """n values of xi[name]: sampled from a Dist, a constant, or (explicit per-env values) an array over all envs,
    of which env indices idx are taken."""
    v = spec.get(name, NOMINAL[name] if name in NOMINAL else VIS_NOMINAL[name])
    if isinstance(v, Dist):
        out = v.sample(n, rng)
    elif np.ndim(v):
        v = np.asarray(v, dtype=np.float64)
        out = v if idx is None else v[idx]
    else:
        out = np.full(n, float(v))
    return np.rint(out).astype(int) if name == "delay" or name in VIS_INTEGER else out


# ----------------------------------------------------------------------------------------------------------------------
# texture bank
EXCLUDED_YCB = {"010_potted_meat_can", "009_gelatin_box", "008_pudding_box", "048_hammer"}  # Z1 / G textures
GENERIC_TEX = ["light-wood.png", "dark-wood.png", "steel-brushed.png", "steel-scratched.png", "brass-ambra.png"]
DR_HDRS = ["brown_photostudio_02.hdr", "vintage_measuring_lab_4k.hdr"]  # not used by Z3 / G / G+


def _procedural(k, rng, size=256):
    yy, xx = np.mgrid[:size, :size] / size
    c1, c2 = rng.uniform(0, 1, 3), rng.uniform(0, 1, 3)
    kind = k % 5
    if kind == 0:  # smooth noise
        f = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal((size, size))) *
                                 np.exp(-(np.fft.fftfreq(size)[:, None] ** 2 + np.fft.fftfreq(size)[None] ** 2)
                                        * (2 * np.pi * rng.uniform(4, 20)) ** 2 / 2)))
        t = (f - f.min()) / (np.ptp(f) + 1e-9)
    elif kind == 1:  # stripes
        ang, freq = rng.uniform(0, np.pi), rng.uniform(4, 30)
        t = 0.5 + 0.5 * np.sin(2 * np.pi * freq * (np.cos(ang) * xx + np.sin(ang) * yy))
    elif kind == 2:  # checker
        n = rng.integers(2, 16)
        t = ((np.floor(xx * n) + np.floor(yy * n)) % 2).astype(float)
    elif kind == 3:  # gradient + grain
        t = np.clip(xx * rng.uniform(-1, 1) + yy * rng.uniform(-1, 1) + 0.5 + 0.1 * rng.standard_normal(xx.shape), 0, 1)
    else:  # blobs
        t = np.zeros_like(xx)
        for _ in range(rng.integers(5, 30)):
            cx, cy, r = rng.uniform(0, 1), rng.uniform(0, 1), rng.uniform(0.02, 0.15)
            t = np.maximum(t, ((xx - cx) ** 2 + (yy - cy) ** 2 < r ** 2).astype(float))
    img = c1[None, None] * (1 - t[..., None]) + c2[None, None] * t[..., None]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


@functools.lru_cache(maxsize=None)
def texture_bank():
    """Paths of the bank's images (512 px YCB / generic textures, 256 px procedural), created once."""
    from PIL import Image

    DR_ASSETS.mkdir(exist_ok=True)
    paths = []
    for d in sorted((ROOT / "assets_ycb16k").iterdir()):
        src = d / "google_16k" / "texture_map.png"
        if d.name in EXCLUDED_YCB or not src.exists():
            continue
        out = DR_ASSETS / f"ycb_{d.name}.png"
        if not out.exists():
            Image.open(src).convert("RGB").resize((512, 512), Image.BILINEAR).save(out)
        paths.append(out)
    for name in GENERIC_TEX:
        out = DR_ASSETS / f"tex_{name}"
        if not out.exists():
            Image.open(ROOT / "assets_tex" / name).convert("RGB").resize((512, 512), Image.BILINEAR).save(out)
        paths.append(out)
    rng = np.random.default_rng(12345)
    for k in range(30):
        out = DR_ASSETS / f"proc_{k:02d}.png"
        img = _procedural(k, rng)  # always drawn, so the sequence does not depend on which files exist
        if not out.exists():
            Image.fromarray(img).save(out)
        paths.append(out)
    return tuple(str(p) for p in paths)


@functools.lru_cache(maxsize=None)
def _tex(path):
    return sapien.render.RenderTexture2D(path)


def bank_material(idx):
    """The texture bank's material idx (white base colour, mid roughness), for the parametric visual DR."""
    m = sapien.render.RenderMaterial(roughness=0.5, metallic=0.0)
    m.base_color = [1, 1, 1, 1]
    m.base_color_texture = _tex(texture_bank()[int(idx)])
    return m


def random_material(rng, p_tex=0.6):
    """Random PBR material: a bank texture with a light tint (p_tex) or a plain colour."""
    m = sapien.render.RenderMaterial(roughness=float(rng.uniform(0.15, 0.95)),
                                     metallic=float(rng.choice([0.0, 0.0, 0.0, 0.3, 0.8])))
    if rng.uniform() < p_tex:
        bank = texture_bank()
        m.base_color = [*rng.uniform(0.6, 1.0, 3), 1]
        m.base_color_texture = _tex(bank[rng.integers(len(bank))])
    else:
        m.base_color = [*rng.uniform(0.02, 1.0, 3), 1]
    return m


# ----------------------------------------------------------------------------------------------------------------------
def set_materials(actor, friction=1.0, restitution=None):
    """Scale the friction (and set the restitution) of every collision shape of a built actor.

    Must be done on the built shapes: on the GPU backend, a new PhysxMaterial given to the builder's collision records
    is reported by the shape but not used by the solver (an object behaves as frictionless against the table whatever
    the value; measured with a slide test), while set_physical_material on the built shape (before the GPU
    initialization) behaves like the CPU backend."""
    for o in actor._objs:
        for c in o.components:
            if isinstance(c, physx.PhysxRigidBaseComponent):
                for s in c.get_collision_shapes():
                    m = s.get_physical_material()
                    s.set_physical_material(physx.PhysxMaterial(
                        m.static_friction * friction, m.dynamic_friction * friction,
                        m.restitution if restitution is None else restitution))


class DRControl:
    """Rollout step hook: per-env action delay (steps) and arm gain, resampled at every reset (gaps.py semantics: an
    action arrives `delay` steps late; until the first one arrives the arm holds and the current gripper command is
    kept)."""

    def __init__(self, u):
        self.u = u

    def reset(self, env, seeds):
        self.delay = torch.as_tensor(self.u._dr_ep["delay"], device=self.u.device).long()
        self.gain = torch.as_tensor(self.u._dr_ep["gain"], device=self.u.device).float()
        self.buf = []

    def __call__(self, t, a):
        self.buf.append(a.clone())
        D = int(self.delay.max()) if len(self.delay) else 0
        self.buf = self.buf[-(D + 1):]
        out = a.clone()
        if D:
            hist = torch.stack(self.buf[::-1])  # (k, N, 7): hist[j] = action from j steps ago
            j = self.delay.clamp(max=len(hist) - 1)
            arrived = self.delay < len(hist)
            out = hist[j, torch.arange(len(a), device=a.device)]
            out[~arrived, :-1] = 0
            out[~arrived, -1] = a[~arrived, -1]
        out[:, :-1] = (out[:, :-1] * self.gain[:, None]).clamp(-1, 1)
        return out, torch.zeros(len(a), dtype=torch.bool)


class DRMixin:
    """Put in front of a Daily env class (make_dr_env does). dr: spec {name: Dist | float}; dr_visual: visual DR."""

    def __init__(self, *args, dr=None, dr_seed=0, dr_visual=False, **kwargs):
        self._dr_spec, self._dr_visual = dict(dr or {}), dr_visual
        self._dr_rng = np.random.default_rng([dr_seed, 17])
        self._dr_build, self._dr_ep, self._rho_means, self._dr_vis = {}, {}, None, None
        super().__init__(*args, **kwargs)
        self.dr_control = DRControl(self)

    # ---- build time ---------------------------------------------------------------------------------------------
    def _load_scene(self, options):
        n, rng, names = self.num_envs, self._dr_rng, set(OBJECTS[self._dr_task()])
        self._dr_build = {k: _draw(self._dr_spec, k, n, rng) for k in BUILD_PARAMS}
        self._dr_vis = ({k: _draw(self._dr_spec, k, n, rng) for k in VIS_PARAMS} if self._dr_visual and
                        any(k in self._dr_spec for k in VIS_PARAMS) else None)  # parametric visual DR
        phys = any(not np.allclose(self._dr_build[k], NOMINAL[k]) for k in ("friction", "mass", "restitution"))
        orig, merged = ActorBuilder.build, []

        def build(builder, name):
            obj, table = name in names, name == "table-workspace" and self._dr_visual
            if not (obj and (phys or self._dr_visual)) and not table or builder.scene_idxs is not None:
                return orig(builder, name)
            cols, viss, parts = builder.collision_records, builder.visual_records, []
            for i in range(n):
                if obj:
                    builder.collision_records = []
                    for r in cols:  # materials are set on the built shapes (set_materials), only the density here
                        r = copy.copy(r)
                        r.density = r.density * float(self._dr_build["mass"][i])
                        builder.collision_records.append(r)
                pv = None if self._dr_vis is None else int(self._dr_vis["vis_obj" if obj else "vis_table"][i])
                if self._dr_visual and (pv >= 0 if pv is not None else rng.uniform() < (0.8 if obj else 0.75)):
                    mat = random_material(rng) if pv is None else bank_material(pv)  # else: nominal (A) look
                    builder.visual_records = [copy.copy(r) for r in viss]
                    for r in builder.visual_records:
                        r.material = mat
                else:
                    builder.visual_records = viss
                builder.set_scene_idxs([i])
                parts.append(orig(builder, f"{name}-dr{i}"))
                if obj:
                    set_materials(parts[-1], float(self._dr_build["friction"][i]),
                                  float(self._dr_build["restitution"][i]))
            builder.collision_records, builder.visual_records, builder.scene_idxs = cols, viss, None
            for p in parts:
                self.scene.remove_from_state_dict_registry(p)
                p.initial_pose = Pose.create(p.initial_pose.raw_pose.to(self.device))  # merge stacks them
            act = Actor.merge(parts, name=name)
            self.scene.add_to_state_dict_registry(act)
            merged.append(act)
            return act

        ActorBuilder.build = build
        try:
            super()._load_scene(options)
        finally:
            ActorBuilder.build = orig
        self._dr_fingers()
        if self._dr_visual:
            self._dr_floor()
            self._dr_cables()

    def _dr_task(self):
        return type(self)._dr_task_id

    def _dr_fingers(self):
        f = self._dr_build["finger"]
        if np.allclose(f, 1.0):
            return
        for lname in ("panda_leftfinger", "panda_rightfinger"):
            for i, link in enumerate(self.agent.robot.links_map[lname]._objs):
                for s in link.collision_shapes:
                    m = s.physical_material
                    s.set_physical_material(physx.PhysxMaterial(m.static_friction * f[i], m.dynamic_friction * f[i],
                                                                m.restitution))

    def _dr_floor(self):
        """Per-env floor: the ground keeps its collision plane, its visual is replaced by a random textured plane
        (parametric visual DR: vis_floor < 0 keeps the nominal ground visual in that env)."""
        table = getattr(self, "table_scene", None) or self.scene_builder
        z = float(table.ground.pose.p[0, 2])
        keep = (np.asarray(self._dr_vis["vis_floor"]) < 0 if self._dr_vis is not None
                else np.zeros(self.num_envs, bool))
        objs = table.ground._objs
        for i, obj in enumerate(objs):  # one entity per sub-scene
            for c in obj.components:
                if isinstance(c, sapien.render.RenderBodyComponent):
                    c.visibility = 1 if (len(objs) == self.num_envs and keep[i]) else 0
        rng, parts = self._dr_rng, []
        for i in range(self.num_envs):
            if keep[i] and len(objs) == self.num_envs:
                continue
            b = self.scene.create_actor_builder()
            mat = random_material(rng, p_tex=0.8) if self._dr_vis is None else bank_material(max(self._dr_vis["vis_floor"][i], 0))
            b.add_plane_repeated_visual(half_size=[20, 20], mat=mat,
                                        texture_repeat=[float(rng.uniform(4, 40)) if self._dr_vis is None else 10.0] * 2)
            b.initial_pose = sapien.Pose([0, 0, z + 1e-3])
            b.set_scene_idxs([i])
            parts.append(b.build_kinematic(name=f"dr_floor-{i}"))
            self.scene.remove_from_state_dict_registry(parts[-1])  # visual only: not part of the sim state

    def _dr_cables(self):
        """Arm cables (as Z3 / G have) of random thickness / colour, absent (zero radius) in a third of the envs."""
        import realism

        robot = self.agent.robot
        if "camera_link" not in robot.links_map:
            return
        rng = self._dr_rng
        radius = np.where(rng.uniform(size=self.num_envs) < 1 / 3, 1e-5, rng.uniform(0.003, 0.012, self.num_envs))
        color = rng.uniform(0.0, 0.6, (self.num_envs, 3)) * rng.uniform(0.2, 1.0, (self.num_envs, 1))
        if self._dr_vis is not None:
            radius = np.maximum(np.asarray(self._dr_vis["vis_cable"], dtype=float), 1e-5)
            color = np.full((self.num_envs, 3), 0.15)
        for k, (name, local, half_len) in enumerate(realism._cable_layout(self.agent.urdf_path,
                                                                          tuple(robot.links_map))):
            parts = []
            for i in range(self.num_envs):
                b = self.scene.create_actor_builder()
                b.add_cylinder_visual(radius=float(radius[i]), half_length=half_len,
                                      material=sapien.render.RenderMaterial(base_color=[*color[i], 1],
                                                                            roughness=0.6))
                b.initial_pose = sapien.Pose()
                b.set_scene_idxs([i])
                parts.append(b.build_kinematic(name=f"dr_cable_{k}-{i}"))
                self.scene.remove_from_state_dict_registry(parts[-1])
            self._cables.append((Actor.merge(parts, name=f"dr_cable_{k}"), robot.links_map[name], local))

    def _load_lighting(self, options):
        if not self._dr_visual:
            return super()._load_lighting(options)
        rng = self._dr_rng
        if self._dr_vis is not None:
            v = self._dr_vis
            for i, sub in enumerate(self.scene.sub_scenes):  # the nominal scene's lights (sapien_env), rescaled
                w = float(v["vis_warm"][i])
                tint = np.array([1 + 0.15 * w, 1.0, 1 - 0.15 * w])
                sub.ambient_light = list(float(v["vis_ambient"][i]) * tint)
                c = list(float(v["vis_light"][i]) * tint)
                sub.add_directional_light([1, 1, -1], c, shadow=self.enable_shadow, shadow_scale=5,
                                          shadow_map_size=2048)
                sub.add_directional_light([0, 0, -1], c)
                if int(v["vis_envmap"][i]) > 0:
                    sub.set_environment_map(dr_hdrs()[int(v["vis_envmap"][i]) - 1])
            return
        for sub in self.scene.sub_scenes:
            sub.ambient_light = list(rng.uniform(0.1, 0.6) * rng.uniform(0.7, 1.0, 3))
            for _ in range(rng.integers(1, 4)):
                el, az = rng.uniform(np.pi / 6, np.pi / 2), rng.uniform(0, 2 * np.pi)
                d = [np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), -np.sin(el)]
                sub.add_directional_light(d, list(rng.uniform(0.4, 2.0) * rng.uniform(0.7, 1.0, 3)), shadow=False)
            if rng.uniform() < 0.4:
                sub.set_environment_map(dr_hdrs()[rng.integers(len(DR_HDRS))])

    # ---- per episode ----------------------------------------------------------------------------------------------
    def _initialize_episode(self, env_idx, options):
        super()._initialize_episode(env_idx, options)
        idx = env_idx.cpu().numpy()
        for k in EPISODE_PARAMS:
            cur = self._dr_ep.get(k)
            if cur is None or len(cur) != self.num_envs:
                cur = np.full(self.num_envs, NOMINAL[k], dtype=int if k == "delay" else float)
            cur[idx] = _draw(self._dr_spec, k, len(idx), self._dr_rng, idx)
            self._dr_ep[k] = cur
        if self._rho_means is not None and not np.allclose(self._dr_ep["rho"][idx], 1.0):
            s = torch.as_tensor(self._dr_ep["rho"][idx], device=self.device, dtype=torch.float32)[:, None]
            for n, c in zip(OBJECTS[self._dr_task()], self._rho_means):
                a = getattr(self, n)
                p, q = a.pose.p[env_idx].clone(), a.pose.q[env_idx].clone()
                p[:, :2] = c + s * (p[:, :2] - c)
                a.set_pose(Pose.create_from_pq(p, q))
        init = (options or {}).get("dr_init")
        if init is not None:  # replay: start from a given (perceived) initial state
            self._set_init(env_idx, init)

    def _set_init(self, env_idx, init):
        """init: qpos (N, 9), objects {name: (N, 7) pose}, optional goal (N, 3); rows for all envs."""
        dev, i = self.device, env_idx
        qpos = torch.as_tensor(init["qpos"], device=dev, dtype=torch.float32)[i]
        self.agent.reset(qpos)
        for n, pose in init["objects"].items():
            pq = torch.as_tensor(pose, device=dev, dtype=torch.float32)[i]
            a = getattr(self, n)
            a.set_pose(Pose.create_from_pq(pq[:, :3], pq[:, 3:]))
            a.set_linear_velocity(torch.zeros(len(i), 3, device=dev))
            a.set_angular_velocity(torch.zeros(len(i), 3, device=dev))
        if init.get("goal") is not None and hasattr(self, "goal_site"):
            g = torch.as_tensor(init["goal"], device=dev, dtype=torch.float32)[i]
            self.goal_site.set_pose(Pose.create_from_pq(g, self.goal_site.pose.q[i]))

    def calibrate_rho(self, seed=9 * 10 ** 7, batches=4):
        """Nominal spawn means of the task objects from unperturbed resets (as gaps.attach does for rho:s)."""
        saved, self._rho_means = self._dr_spec.get("rho"), None
        self._dr_spec["rho"] = 1.0
        acc = None
        for b in range(batches):
            self.reset(seed=list(range(seed + b * self.num_envs, seed + (b + 1) * self.num_envs)))
            m = [getattr(self, n).pose.p[:, :2].mean(0) for n in OBJECTS[self._dr_task()]]
            acc = m if acc is None else [x + y for x, y in zip(acc, m)]
        self._rho_means = [x / batches for x in acc]
        if saved is None:
            self._dr_spec.pop("rho")
        else:
            self._dr_spec["rho"] = saved

    def evaluate(self):
        task = self._dr_task()
        k = torch.as_tensor(self._dr_ep.get("tol", np.ones(self.num_envs)), device=self.device,
                            dtype=torch.float32)
        if torch.allclose(k, torch.ones_like(k)):
            return super().evaluate()
        if task == "PickCube-v1":
            base = self.goal_thresh
            self.goal_thresh = base / k
            try:
                return super().evaluate()
            finally:
                self.goal_thresh = base
        info = super().evaluate()
        if task == "StackCube-v1":
            from daily_envs import _half

            hb = _half(self, "cubeB")
            off = self.cubeA.pose.p - self.cubeB.pose.p
            info["success"] = info["success"] & (torch.linalg.norm(off[..., :2], axis=1)
                                                 <= torch.minimum(hb[0], hb[1]) / k)
        elif task == "PullCubeTool-v1":
            d = torch.linalg.norm(self.cube.pose.p[:, :2] - self.agent.robot.get_links()[0].pose.p[:, :2], dim=1)
            if getattr(self, "_dr_fresh", None) is None or len(self._dr_fresh) != self.num_envs:
                self._dr_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
                self._dr_d0 = torch.zeros(self.num_envs, device=self.device)
            fresh = self._dr_fresh
            self._dr_d0[fresh] = d[fresh]  # first evaluation after a reset sees the initial state
            fresh[:] = False
            info["success"] = info["success"] & (d < self._dr_d0 - k * (self._dr_d0 - 0.6))
        else:
            raise NotImplementedError(f"tol DR for {task}")
        return info

    def reset(self, *args, **kwargs):
        self._dr_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._dr_d0 = torch.zeros(self.num_envs, device=self.device)
        return super().reset(*args, **kwargs)

    def set_robot_state(self, qpos, qvel):
        """Teleport the robot of every env mid-episode (GPU: apply, update kinematics, fetch)."""
        self.agent.robot.set_qpos(qpos)
        self.agent.robot.set_qvel(qvel)
        if self.gpu_sim_enabled:
            self.scene._gpu_apply_all()
            self.scene.px.gpu_update_articulation_kinematics()
            self.scene._gpu_fetch_all()

    def dr_values(self):
        """Current per-env xi: {name: (num_envs,) array}."""
        return {**{k: np.asarray(v) for k, v in self._dr_build.items()},
                **{k: np.asarray(v) for k, v in self._dr_ep.items()},
                **({k: np.asarray(v) for k, v in self._dr_vis.items()} if self._dr_vis is not None else {})}


@functools.lru_cache(maxsize=None)
def dr_hdrs():
    """1k copies of DR_HDRS (cv2 reads / writes Radiance .hdr)."""
    import cv2

    DR_ASSETS.mkdir(exist_ok=True)
    out = []
    for name in DR_HDRS:
        p = DR_ASSETS / f"env_{name}"
        if not p.exists():
            img = cv2.imread(str(ROOT / "assets_hdr" / name), cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(p), cv2.resize(img, (1024, 512), interpolation=cv2.INTER_AREA))
        out.append(str(p))
    return out


def prior_spec(visual_params=False):
    """The full broad prior (DR baselines, our pipeline without calibration); visual_params: + the parametric visual
    prior (otherwise visual DR, if on, draws freely)."""
    return {**PRIOR, **(vis_prior() if visual_params else {})}


def make_dr_env(task, num_envs, spec, seed=0, visual=False, obs_mode="rgb", variant="A", calibrate_rho=True, **kw):
    """Daily env with per-env xi ~ spec (and visual DR); rho spawn means calibrated unless calibrate_rho=False."""
    import daily_envs  # noqa: F401  (registers the Daily envs)
    from mani_skill.utils.registration import REGISTERED_ENVS
    from realism import shader_config

    reg = REGISTERED_ENVS[daily_envs.daily_id(task)]
    cls = type("DR" + reg.cls.__name__, (DRMixin, reg.cls), {"_dr_task_id": task})
    kwargs = {**reg.default_kwargs, **dict(num_envs=num_envs, obs_mode=obs_mode, sim_backend="gpu",
                                           control_mode="pd_ee_delta_pose", sensor_configs=shader_config(variant)),
              **kw}
    env = cls(realism=variant, dr=spec, dr_seed=seed, dr_visual=visual, **kwargs)
    if calibrate_rho and "rho" in spec:
        env.calibrate_rho()
    return env
