"""A / G / G+ grid for a precision task from render_precision.py outputs: start view, inserting view, base / hand camera."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).parent / "renders_precision"
FONT = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", 18)
task = sys.argv[1]
S = 384
cols = [("start_view", "start"), ("inserting_view", "inserting"), ("inserting_base", "base camera"),
        ("inserting_hand", "hand camera")]
rows = []
for v in ("A", "G", "G+"):
    z = np.load(D / "variants" / f"{task}_{v}.npz")
    rows.append([Image.fromarray(z[k]).resize((S, S), Image.LANCZOS) for k, _ in cols])
top, left = 30, 50
img = Image.new("RGB", (left + S * 4, top + S * 3), "white")
d = ImageDraw.Draw(img)
for j, (_, name) in enumerate(cols):
    d.text((left + j * S + 8, 4), name, fill="black", font=FONT)
for i, v in enumerate(("A", "G", "G+")):
    d.text((8, top + i * S + S // 2 - 10), v, fill="black", font=FONT)
    for j, im in enumerate(rows[i]):
        img.paste(im, (left + j * S, top + i * S))
img.save(D / f"{task}_realism_grid.png")
print(D / f"{task}_realism_grid.png")
