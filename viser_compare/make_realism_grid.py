"""Compose the cumulative realism grid from render_realism.py outputs and measure the visual gap."""
import io
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFilter, ImageFont

D = Path(__file__).parent / "renders_realism"
REAL = Path.home() / ".maniskill/data/tasks/bridge_v2_real2sim_dataset/real_inpainting"
BG_FAR = REAL / "open_drawer_a0.png"  # lab floor / shelves
FONT = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 15)


def seg_ids(npz, names):
    table = {s.split(":", 1)[1]: int(s.split(":", 1)[0]) for s in npz["seg_names"]}
    return [table[n] for n in names if n in table]


def greenscreen(rgb, seg, ids, photo):
    """Replace pixels of the given segmentation ids (plus empty sky, id 0) with a real photo."""
    bg = np.array(Image.open(photo).convert("RGB").resize(rgb.shape[1::-1], Image.BICUBIC))
    mask = np.isin(seg, ids + [0])
    out = rgb.copy()
    out[mask] = bg[mask]
    return out


def camera_fx(rgb, seed=0):
    """Real-camera effects: white balance, exposure, vignetting, blur, sensor noise, JPEG."""
    rng = np.random.default_rng(seed)
    f = rgb.astype(np.float32) / 255
    f = f * np.array([1.07, 1.0, 0.88])  # warm white balance
    f = np.clip(f, 0, 1) ** 0.85 * 1.04  # exposure / tone curve
    h, w = f.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    r = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    f = f * (1 - 0.28 * r[..., None] ** 2)  # vignetting
    img = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(0.7))
    f = np.asarray(img).astype(np.float32) / 255
    f = f + rng.normal(0, 0.018, f.shape) + rng.normal(0, 0.012, f.shape) * np.sqrt(f)  # read + shot noise
    img = Image.fromarray((np.clip(f, 0, 1) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=65)
    return np.array(Image.open(buf))


A, B, C, Dn, E, G = (np.load(D / f"{k}.npz") for k in "ABCDEG")
cams = ["base_camera", "hand_camera"]
cols = [
    ("A  Sim (train)\nminimal + flat mean-color obj.", {c: A[c] for c in cams}),
    ("B  + Ray-traced lighting\nrt_soft_ao", {c: B[c] for c in cams}),
    ("C  + Indoor HDR\nenvironment light", {c: C[c] for c in cams}),
    ("D  + Scanned object\ntexture (YCB)", {c: Dn[c] for c in cams}),
    ("E  + Cables &\nwrist-camera bracket", {c: E[c] for c in cams}),
]


def far_bg(npz):
    return {c: greenscreen(npz[c], npz[c + "__seg"], seg_ids(npz, ["ground"]), BG_FAR) for c in cams}


cols.append(("F  + Real-photo far\nbackground", far_bg(E)))
# Real Bridge tabletop (rectified from the photo) as the sim table material: geometry, perspective and shadows stay correct.
full = far_bg(G)
cols.append(("G  + Real Bridge tabletop\ntexture on the sim table", full))
cols.append(("H  + Camera effects\n(all factors)", {c: camera_fx(full[c], i) for i, c in enumerate(cams)}))

# ---- visual-gap metrics vs. the sim side (column A) ----
enc = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
enc.fc = torch.nn.Identity()
norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.no_grad()
def feat(x):
    t = torch.from_numpy(x).permute(2, 0, 1).float()[None] / 255
    return enc(norm(torch.nn.functional.interpolate(t, 224, mode="bilinear")))[0]


metrics = []
for lab, imgs in cols:
    row = {}
    for c in cams:
        mae = np.abs(imgs[c].astype(float) - cols[0][1][c]).mean()
        cos = 1 - torch.nn.functional.cosine_similarity(feat(imgs[c]), feat(cols[0][1][c]), 0).item()
        row[c] = (mae, cos)
    metrics.append(row)
    print(lab.replace("\n", " "), {c: f"MAE={m:.1f} feat_dist={d:.3f}" for c, (m, d) in row.items()})

# ---- grid ----
T, H, M = 256, 48, 50
W = Image.new("RGB", (T * len(cols), H + (T + M) * len(cams)), "white")
dr = ImageDraw.Draw(W)
for j, (lab, imgs) in enumerate(cols):
    dr.multiline_text((j * T + 6, 2), lab, fill="black", font=FONT, spacing=2)
    for i, c in enumerate(cams):
        y = H + i * (T + M)
        W.paste(Image.fromarray(imgs[c]).resize((T, T), Image.BICUBIC), (j * T, y))
        mae, cos = metrics[j][c]
        dr.text((j * T + 6, y + T + 2), f"{c}\nMAE {mae:.1f} · feat. dist {cos:.3f}", fill="#333", font=FONT)
W.save(D / "realism_grid.png")
for (lab, imgs), k in zip(cols, "ABCDEFGH"):
    for c in cams:
        Image.fromarray(imgs[c]).save(D / f"{k}__{c}.png")
print("saved", D / "realism_grid.png")
