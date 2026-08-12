"""Render real-human-handwriting style vectors (from IAM-derived training
data in the Graves RNN repo) to images, and quantify RNN non-determinism."""
import os
import sys

SRC_DIR = "/tmp/HandWrite/backend/app/models_src/handwriting-synthesis-master"
OUT = "/home/tarun/article/experiments/out"
os.chdir(SRC_DIR)
sys.path.insert(0, SRC_DIR)

import numpy as np
import drawing
import svgwrite


def render_style(style_idx, out_path):
    strokes = np.load(f"styles/style-{style_idx}-strokes.npy")
    coords = drawing.offsets_to_coords(strokes)
    coords = drawing.denoise(coords)
    coords[:, :2] = drawing.align(coords[:, :2])
    coords[:, 1] *= -1
    coords[:, :2] -= coords[:, :2].min()

    x_max, y_max = coords[:, 0].max(), coords[:, 1].max()
    view_w, view_h = int(x_max) + 20, int(y_max) + 20

    dwg = svgwrite.Drawing(filename=out_path)
    dwg.viewbox(width=view_w, height=view_h)
    prev_eos = 1.0
    p = "M0,0 "
    for x, y, eos in coords:
        p += "{}{},{} ".format("M" if prev_eos == 1.0 else "L", x, y)
        prev_eos = eos
    path = dwg.path(p).stroke(color="#1a1a6e", width=2, linecap="round").fill("none")
    dwg.add(path)
    dwg.save()
    print(f"rendered style-{style_idx}: {len(strokes)} strokes -> {out_path}")


def diff_ratio(a, b):
    from PIL import Image
    import numpy as np
    ia = np.asarray(Image.open(a).convert("L"))
    ib = np.asarray(Image.open(b).convert("L"))
    diff = np.abs(ia.astype(int) - ib.astype(int)) > 30
    return diff.mean()


for s in [9, 2, 4]:
    render_style(s, f"{OUT}/human_style{s}.svg")

print(f"runA vs runB pixel diff ratio: {diff_ratio(f'{OUT}/graves_runA.png', f'{OUT}/graves_runB.png'):.4f}")
