"""2 x 2 sim-vs-real figure for one column of a two-column paper: each panel split along its diagonal, sim (A) upper
left, photoreal (G+) lower right. Usage: fig_compose.py IMG_DIR OUT_STEM [--sim-label S] [--real-label R]"""
import argparse, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("img_dir"); ap.add_argument("out")
ap.add_argument("--sim-label", default="Sim"); ap.add_argument("--real-label", default="Real")
ap.add_argument("--real-variant", default="G+")
a = ap.parse_args()
PANELS = [("InsertKey-v1", "(a) Precision insertion"), ("BalanceBar-v1", "(b) Hidden COM"),
          ("SlidePuck-v1", "(c) Dynamic sliding"), ("PlaceFragile-v1", "(d) Fragile placement")]
plt.rcParams.update({"font.family": "serif", "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(2, 2, figsize=(3.35, 3.55), gridspec_kw=dict(wspace=0.04, hspace=0.13))
for ax, (task, cap) in zip(axes.ravel(), PANELS):
    s = np.asarray(Image.open(f"{a.img_dir}/{task}_A.png").convert("RGB")).astype(float)
    r = np.asarray(Image.open(f"{a.img_dir}/{task}_{a.real_variant}.png").convert("RGB")).astype(float)
    n = s.shape[0]
    i, j = np.mgrid[:n, :n]
    img = np.where((i + j < n)[..., None], s, r)  # anti-diagonal: sim upper left, real lower right
    img[np.abs(i + j - n) <= max(1, n // 300)] = 255
    ax.imshow(img.astype(np.uint8), interpolation="lanczos")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(0.4)
    box = dict(boxstyle="round,pad=0.18", fc="black", ec="none", alpha=0.55)
    ax.text(0.04, 0.96, a.sim_label, transform=ax.transAxes, ha="left", va="top", color="white", fontsize=6.5, bbox=box)
    ax.text(0.96, 0.04, a.real_label, transform=ax.transAxes, ha="right", va="bottom", color="white", fontsize=6.5,
            bbox=box)
    ax.set_xlabel(cap, labelpad=2)
fig.savefig(a.out + ".pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
fig.savefig(a.out + ".png", bbox_inches="tight", pad_inches=0.01, dpi=300)
print("wrote", a.out + ".pdf/.png")
