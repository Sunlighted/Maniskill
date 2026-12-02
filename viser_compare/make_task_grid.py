"""Per-task A (sim) vs G (fake real) grid from render_tasks.py outputs, with visual-gap metrics.

Usage: make_task_grid.py [renders_dir] [task ...]
"""
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).parent / (sys.argv[1] if len(sys.argv) > 1 else "renders_tasks")
BG_FAR = Path.home() / ".maniskill/data/tasks/bridge_v2_real2sim_dataset/real_inpainting/open_drawer_a0.png"
FONT = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 15)
TASKS = ["PickCube-v1", "PushCube-v1", "PullCube-v1", "StackCube-v1", "StackPyramid-v1", "PullCubeTool-v1",
         "LiftPegUpright-v1", "PegInsertionSide-v1", "PlugCharger-v1", "PlaceSphere-v1", "RollBall-v1"]
TASKS = sys.argv[2:] or TASKS
CAMS = ["base_camera", "hand_camera"]


def far_bg(npz, cam):
    """Greenscreen the ground and empty sky with a real lab photo."""
    rgb, seg = npz[cam], npz[cam + "__seg"]
    ids = [int(s.split(":", 1)[0]) for s in npz["seg_names"] if s.split(":", 1)[1] == "ground"] + [0]
    bg = np.array(Image.open(BG_FAR).convert("RGB").resize(rgb.shape[1::-1], Image.BICUBIC))
    out = rgb.copy()
    m = np.isin(seg, ids)
    out[m] = bg[m]
    return out


enc = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
enc.fc = torch.nn.Identity()
norm = torchvision.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


@torch.no_grad()
def feat(x):
    t = torch.from_numpy(x).permute(2, 0, 1).float()[None] / 255
    return enc(norm(torch.nn.functional.interpolate(t, 224, mode="bilinear")))[0]


T, L, H = 256, 190, 30
W = Image.new("RGB", (L + 4 * T, H + T * len(TASKS)), "white")
dr = ImageDraw.Draw(W)
for j, lab in enumerate(["A  Sim (train): base", "G  Fake real (eval): base", "A  Sim (train): hand", "G  Fake real (eval): hand"]):
    dr.text((L + j * T + 6, 6), lab, fill="black", font=FONT)
for i, task in enumerate(TASKS):
    a, g = np.load(D / f"{task}_A.npz"), np.load(D / f"{task}_G.npz")
    y = H + i * T
    txt = [task]
    for k, c in enumerate(CAMS):
        ia, ig = a[c], far_bg(g, c)
        W.paste(Image.fromarray(ia), (L + 2 * k * T, y))
        W.paste(Image.fromarray(ig), (L + (2 * k + 1) * T, y))
        mae = np.abs(ia.astype(float) - ig).mean()
        dist = 1 - torch.nn.functional.cosine_similarity(feat(ia), feat(ig), 0).item()
        txt.append(f"{c.split('_')[0]}: MAE {mae:.1f}\n  feat. dist {dist:.3f}")
        Image.fromarray(ig).save(D / f"{task}_G__{c}.png")
        Image.fromarray(ia).save(D / f"{task}_A__{c}.png")
    dr.multiline_text((8, y + 60), "\n".join(txt), fill="black", font=FONT, spacing=4)
    print(" | ".join(t.replace("\n", " ") for t in txt))
W.save(D / "task_grid.png")
print("saved", D / "task_grid.png")
