"""Assemble final blog assets into article/assets/."""
import os
from PIL import Image, ImageDraw, ImageFont

OUT = "/home/tarun/article/experiments/out"
ASSETS = "/home/tarun/article/assets"
os.makedirs(ASSETS, exist_ok=True)


def paste_into(imgs, cols, gap=8, label_h=30, title=None):
    """Grid of images with optional per-cell captions (list aligned with imgs)."""
    cells = []
    for item in imgs:
        if isinstance(item, tuple):
            img, cap = item
        else:
            img, cap = item, None
        cells.append((img, cap))
    w = max(img.width for img, _ in cells)
    h = max(img.height for img, _ in cells)
    rows = (len(cells) + cols - 1) // cols
    W = cols * w + (cols + 1) * gap
    H = rows * (h + label_h) + (rows + 1) * gap + (40 if title else 0)
    canvas = Image.new("RGB", (W, H), (245, 245, 245))
    d = ImageDraw.Draw(canvas)
    if title:
        d.text((gap, 8), title, fill=(0, 0, 0))
        y0 = 40
    else:
        y0 = gap
    try:
        font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", 16)
        font_small = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans.ttf", 14)
    except Exception:
        font = font_small = ImageFont.load_default()
    for i, (img, cap) in enumerate(cells):
        r, c = divmod(i, cols)
        x = gap + c * (w + gap)
        y = y0 + r * (h + label_h + gap)
        canvas.paste(img.resize((w, h), Image.LANCZOS), (x, y))
        if cap:
            d.text((x, y + h + 6), cap, fill=(40, 40, 40), font=font_small)
    return canvas


# --- Graves styles grid (4 styles, same text) ---
style_imgs = []
for s, name in [(0, "style 0"), (4, "style 4"), (8, "style 8"), (12, "style 12")]:
    img = Image.open(f"{OUT}/graves_style{s}.png")
    style_imgs.append((img, name))
paste_into(style_imgs, 2).save(f"{ASSETS}/graves_styles.png")

# --- Graves bias grid (default is bias 0.75) ---
bias_imgs = []
for b, src in [(0.2, "graves_bias0.2.png"), (0.5, "graves_bias0.5.png"),
               (0.75, "graves_default.png"), (1.0, "graves_bias1.0.png")]:
    img = Image.open(f"{OUT}/{src}")
    bias_imgs.append((img, f"bias {b}"))
paste_into(bias_imgs, 2).save(f"{ASSETS}/graves_bias.png")

# --- Individual images, resized ---
resize_to = {
    "graves_default.png": 1000,
    "font_caveat.png": 1000,
    "font_typed.png": 1000,
    "sd_turbo_seed1.png": 700,
    "sd_turbo_seed42.png": 700,
    "sd_turbo_seed7.png": 700,
    "human_style9.png": 900,
}
for src, w in resize_to.items():
    img = Image.open(f"{OUT}/{src}")
    ratio = w / img.width
    img = img.resize((w, int(img.height * ratio)), Image.LANCZOS)
    img.save(f"{ASSETS}/{src}")

# --- OCR accuracy chart (tesseract word accuracy, horizontal bars) ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

data = [
    ("SD-Turbo (image gen)", 0.0),
    ("Graves RNN output", 18.9),
    ("real handwriting (IAM)", 18.2),
    ("Caveat handwriting font", 89.2),
    ("typed text (DejaVu)", 100.0),
]
labels = [d[0] for d in data][::-1]
vals = [d[1] for d in data][::-1]
colors = ["#c0392b", "#c0392b", "#e67e22", "#27ae60", "#27ae60"][::-1]
fig, ax = plt.subplots(figsize=(7.2, 3.2), dpi=150)
bars = ax.barh(labels, vals, color=colors, height=0.62)
ax.set_xlim(0, 108)
ax.set_xlabel("tesseract word accuracy (%)")
for bar, v in zip(bars, vals):
    ax.text(v + 2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%",
            va="center", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
ax.tick_params(labelsize=9)
plt.tight_layout()
plt.savefig(f"{ASSETS}/ocr_accuracy.png", bbox_inches="tight")

print("assets written:", sorted(os.listdir(ASSETS)))
