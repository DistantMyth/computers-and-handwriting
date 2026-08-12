"""Baseline: render the sample text with a handwriting font (Caveat)
and with a plain typed font (DejaVu Sans), for comparison with ML output."""
from PIL import Image, ImageDraw, ImageFont

SAMPLE = [
    "The quick brown fox jumps over the lazy dog and runs to the river.",
    "Handwriting is a continuous stream of strokes, not discrete letters,",
    "which makes it hard for computers to read and to write by hand.",
]

OUT = "/home/tarun/article/experiments/out"
INK = (26, 26, 110, 255)  # dark blue, same as HandWrite default

def render(font_path, font_size, name, line_spacing=1.4):
    font = ImageFont.truetype(font_path, font_size)
    line_h = int(font_size * line_spacing)
    pad = 20
    width = 1400
    img = Image.new("RGB", (width, pad * 2 + line_h * len(SAMPLE)), (255, 255, 255))
    d = ImageDraw.Draw(img)
    y = pad
    for line in SAMPLE:
        d.text((pad, y), line, font=font, fill=INK)
        y += line_h
    img.save(f"{OUT}/{name}.png")
    print(f"Saved {name}.png {img.size}")

render("/home/tarun/.local/share/fonts/Caveat-Variable.ttf", 42, "font_caveat")
render("/usr/share/fonts/TTF/DejaVuSans.ttf", 34, "font_typed")

# DejaVu path check
import os
print("dejavu exists:", os.path.exists("/usr/share/fonts/TTF/DejaVuSans.ttf"))
