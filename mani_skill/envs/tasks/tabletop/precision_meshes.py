"""Procedural meshes for the precision tasks (InsertKey-v1, AssembleNut-v1).

Every mesh is generated once with trimesh, smooth-shaded with sharp edges kept, given UVs (cylindrical for revolved
parts, box projection otherwise) so appearance layers can put a texture on it, and cached as a .glb under
ASSET_DIR/procedural/precision/. The same file serves as visual and, for convex parts, as convex collision, so the
rendered shape and the simulated shape agree to the mesh tolerance.

All lengths in meters. Revolved parts are built around +z and rotated onto the axis each task needs.
"""
import functools

import numpy as np
import trimesh

from mani_skill import ASSET_DIR

CACHE = ASSET_DIR / "procedural" / "precision"
VERSION = 8  # bump when any geometry below changes, so stale caches are not reused
UV_TILE = 0.05  # one texture repeat per 5 cm


def chamfered_box(half, chamfer):
    """Convex box with every edge and corner bevelled by `chamfer`."""
    half = np.asarray(half, dtype=np.float64)
    c = min(chamfer, 0.45 * half.min())
    pts = []
    for k in range(3):
        for s in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
            p = s * (half - c)
            p[k] = s[k] * half[k]
            pts.append(p)
    return trimesh.convex.convex_hull(np.array(pts))


def revolve(profile, sections=64):
    """Solid of revolution about +z from a (radius, z) polyline; closed at the axis if the profile touches r = 0."""
    return trimesh.creation.revolve(np.asarray(profile, dtype=np.float64), sections=sections)


def _uv(mesh, mode, tile=UV_TILE):
    v = mesh.vertices
    if mode in ("cyl", "cyl_axial"):  # about z; "cyl": texture u around the circumference, "cyl_axial": u along z
        r = np.linalg.norm(v[:, :2], axis=1).mean() + 1e-6
        u = (np.arctan2(v[:, 1], v[:, 0]) + np.pi) * r / tile
        uv = np.stack([u, v[:, 2] / tile], 1)
        return uv[:, ::-1].copy() if mode == "cyl_axial" else uv
    # box projection by each vertex's dominant normal axis (vertices are split at sharp edges by smooth_shaded)
    ax = np.abs(mesh.vertex_normals).argmax(1)
    uv = np.zeros((len(v), 2))
    for k, (a, b) in enumerate(((1, 2), (0, 2), (0, 1))):
        m = ax == k
        uv[m] = v[m][:, [a, b]] / tile
    return uv


def finish(mesh, uv_mode="box", transform=None, tile=UV_TILE):
    """Smooth-shade (keep edges sharper than 30 deg), add UVs, then apply `transform` (UVs travel with vertices)."""
    m = mesh.copy()
    m.merge_vertices()
    m = m.smooth_shaded if len(m.faces) > 12 else m
    uv = _uv(m, uv_mode, tile)
    m = trimesh.Trimesh(m.vertices, m.faces, process=False,
                        visual=trimesh.visual.TextureVisuals(uv=uv, material=trimesh.visual.material.PBRMaterial(
                            baseColorFactor=[200, 200, 200, 255])))
    if transform is not None:
        m.apply_transform(transform)
    return m


def cached(name, build):
    """Path of the cached glb for `name`, building it with `build()` -> Trimesh on first use."""
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{name}.v{VERSION}.glb"
    if not path.exists():
        tmp = path.with_suffix(".tmp.glb")
        build().export(tmp)
        tmp.replace(path)  # atomic, so parallel builders never read a half-written file
    return str(path)


# ---------------------------------------------------------------- InsertKey

def loft_x(xs, ylo, yhi, half_t):
    """Watertight prism along x whose cross-section at xs[i] is the rectangle y in [ylo[i], yhi[i]], z in +-half_t
    (a flat blade with an arbitrary top/bottom outline, e.g. key bitting)."""
    v, f = [], []
    for x, lo, hi in zip(xs, ylo, yhi):
        v += [(x, lo, -half_t), (x, hi, -half_t), (x, hi, half_t), (x, lo, half_t)]
    for i in range(len(xs) - 1):
        a, b = 4 * i, 4 * (i + 1)
        for k in range(4):
            k1 = (k + 1) % 4
            f += [(a + k, b + k, b + k1), (a + k, b + k1, a + k1)]
    e = 4 * (len(xs) - 1)
    f += [(0, 2, 1), (0, 3, 2), (e, e + 1, e + 2), (e, e + 2, e + 3)]
    m = trimesh.Trimesh(np.array(v), np.array(f), process=True)
    m.fix_normals()
    return m


@functools.lru_cache(maxsize=None)
def key_meshes(head_half, blade_len, blade_width, blade_half_t):
    """Key frame: head (a rounded plastic fob) centered at the origin, flat blade along +x from the head face.

    The blade lies in the xy plane; its top edge (+y) carries five V cuts (the bitting) and a sloped tip, its bottom
    edge is straight. Returns {"key_head": path, "key_blade": path}. The head is convex; the blade's convex hull
    (used as its collision) is the blade without the cuts, which never touch the keyway.
    """
    hx, hy, hz = head_half

    def head():
        r, c = 0.006, 0.0015  # corner radius, edge bevel
        pts = []
        for zz, inset in ((hz, c), (hz - c, 0.0), (-hz + c, 0.0), (-hz, c)):
            for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
                cx, cy = sx * (hx - r), sy * (hy - r)
                a0 = np.arctan2(sy, sx) - np.pi / 4
                for t in np.linspace(a0, a0 + np.pi / 2, 8):
                    pts.append((cx + (r - inset) * np.cos(t), cy + (r - inset) * np.sin(t), zz))
        return finish(trimesh.convex.convex_hull(np.array(pts)))

    def blade():
        w, tip = blade_width / 2, 0.006
        xs = np.linspace(0, blade_len, 181)
        top = np.full_like(xs, w)
        cut_x = np.linspace(0.008, blade_len - tip - 0.005, 5)
        depth = np.array([0.0025, 0.0045, 0.0015, 0.0040, 0.0030])
        for cx, d in zip(cut_x, depth):  # 90 deg V cuts
            top = np.minimum(top, w - d + np.abs(xs - cx))
        t = np.clip((xs - (blade_len - tip)) / tip, 0, 1)
        top = np.minimum(top, w - t * 0.7 * blade_width)  # tip slopes down toward the straight bottom edge
        bot = -w + t * 0.15 * blade_width
        return finish(loft_x(xs + hx, bot, top, blade_half_t))

    key = f"{hx:.4f}_{hy:.4f}_{hz:.4f}_{blade_len:.4f}_{blade_width:.4f}_{blade_half_t:.4f}"
    return {"key_head": cached(f"key_head_{key}", head), "key_blade": cached(f"key_blade_{key}", blade)}


def lock_body_boxes(depth, width, height, bore_half, bore_depth):
    """Lock housing as boxes around a square bore that holds the turning plug, (center, half_size) each. Lock frame:
    origin on the table at the center of the footprint (|x| <= depth / 2, |y| <= width / 2), top face at z = height;
    the bore (half side `bore_half`, `bore_depth` deep) opens in the top face. The plug link sits in the bore; parent
    and child links of an articulation do not collide, so only the key meets the plug's keyway."""
    X, Y, H, B = depth / 2, width / 2, height, bore_half
    out = []

    def box(x0, x1, y0, y1, z0, z1):
        out.append((((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2), ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)))

    box(-X, X, -Y, -B, 0, H)
    box(-X, X, B, Y, 0, H)
    box(-X, -B, -B, B, 0, H)
    box(B, X, -B, B, 0, H)
    box(-B, B, -B, B, 0, H - bore_depth)
    return out


def disk_minus_slot(radius, z0, z1, slot_half):
    """Convex point sets of a disk (between heights z0 and z1) minus a centered slot with half extents (x, y): the two
    circular segments beside the slot's long sides and the two end pieces beyond its ends."""
    sx, sy = slot_half
    th = np.linspace(0, 2 * np.pi, 41)  # <= 64 hull vertices per piece (GPU PhysX limit)
    circ = np.stack([radius * np.cos(th), radius * np.sin(th)], 1)  # (x, y)
    yw = np.sqrt(radius ** 2 - sx ** 2)
    pieces = []
    for sgn in (1, -1):
        m = sgn * circ[:, 0] >= sx
        pieces.append(np.concatenate([circ[m], [(sgn * sx, yw), (sgn * sx, -yw)]]))
    for sgn in (1, -1):
        m = (np.abs(circ[:, 0]) <= sx) & (sgn * circ[:, 1] > 0)
        pieces.append(np.concatenate([circ[m], [(sx, sgn * yw), (-sx, sgn * yw), (sx, sgn * sy), (-sx, sgn * sy)]]))
    return [np.array([(x, y, z) for z in (z0, z1) for x, y in xy]) for xy in pieces]


BODY_SLOT_SLACK = 0.001


def plug_pieces(cap_radius, cap_proud, body_radius, height, slot_half, slot_depth):
    """Convex point sets of the turning plug in the lock frame: a cap on the top face (covers the square bore), the
    cylinder body below it with the keyway through both, and the body's floor under the keyway."""
    th = np.linspace(0, 2 * np.pi, 25)
    floor_z = height - slot_depth
    floor = np.array([(body_radius * np.cos(t), body_radius * np.sin(t), z) for z in (floor_z - 0.003, floor_z)
                      for t in th])
    # the keyway is tight only in the cap (it carries the turn); below it is 1 mm wider per side, as a guide: a
    # tight 4-5 cm keyway jams a slightly misaimed blade when it turns
    body_slot = (slot_half[0] + BODY_SLOT_SLACK, slot_half[1] + BODY_SLOT_SLACK)
    return (disk_minus_slot(cap_radius, height, height + cap_proud, slot_half)
            + disk_minus_slot(body_radius, floor_z, height, body_slot) + [floor])


@functools.lru_cache(maxsize=None)
def lock_meshes(depth, width, height, bore_half, bore_depth, cap_radius, cap_proud, body_radius, slot_half,
                slot_depth):
    """{"lock_body": path, "lock_plug": path, "lock_plug_<i>": path per convex plug piece}, all in the lock frame."""

    def body():
        parts = [trimesh.creation.box(np.array(h) * 2, trimesh.transformations.translation_matrix(c))
                 for c, h in lock_body_boxes(depth, width, height, bore_half, bore_depth)]
        return finish(trimesh.util.concatenate(parts))

    pieces = plug_pieces(cap_radius, cap_proud, body_radius, height, slot_half, slot_depth)
    key = "_".join(f"{v:.4f}" for v in (depth, width, height, bore_half, bore_depth, cap_radius, cap_proud,
                                         body_radius, *slot_half, slot_depth))
    out = {"lock_body": cached(f"lock_body_{key}", body),
           "lock_plug": cached(f"lock_plug_{key}", lambda: finish(trimesh.util.concatenate(
               [trimesh.convex.convex_hull(p) for p in pieces])))}
    for i, p in enumerate(pieces):
        out[f"lock_plug_{i}"] = cached(f"lockcol_plug{i}_{key}", lambda p=p: trimesh.convex.convex_hull(p))
    return out


# ---------------------------------------------------------------- AssembleNut

@functools.lru_cache(maxsize=None)
def nut_meshes(inner_r, outer_r, half_thick, handle_center_x, handle_half):
    """Round nut (washer with a 1 mm chamfer on both bores) centered at the origin, handle along +x."""

    def ring():
        c = 0.001
        t = half_thick
        prof = [(inner_r + c, -t), (outer_r - c, -t), (outer_r, -t + c), (outer_r, t - c), (outer_r - c, t),
                (inner_r + c, t), (inner_r, t - c), (inner_r, -t + c), (inner_r + c, -t)]
        return finish(revolve(prof, 96), "cyl")

    def handle():
        return finish(chamfered_box(handle_half, 0.002), "box",
                      trimesh.transformations.translation_matrix([handle_center_x, 0, 0]))

    key = f"{inner_r:.4f}_{outer_r:.4f}_{half_thick:.4f}_{handle_center_x:.4f}"
    return {"nut_ring": cached(f"nut_ring_{key}", ring), "nut_handle": cached(f"nut_handle_{key}", handle)}


@functools.lru_cache(maxsize=None)
def peg_mesh(radius, height, chamfer=0.0015):
    """Round peg standing on z = 0 with a chamfered top edge; convex."""

    def build():
        prof = [(0, 0), (radius, 0), (radius, height - chamfer), (radius - chamfer, height), (0, height)]
        return finish(revolve(prof, 72), "cyl_axial", tile=0.25)  # wood grain along the peg, no visible repeat

    return cached(f"peg_{radius:.4f}_{height:.4f}_{chamfer:.4f}", build)
