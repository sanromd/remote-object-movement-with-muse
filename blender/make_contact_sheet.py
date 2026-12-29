#!/usr/bin/env python3
"""Contact sheet: sun-azimuth sweep strip + displacement examples."""
import json, os
from PIL import Image, ImageDraw

base = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(base, "dataset", "manifest.json")) as f:
    meta = json.load(f)

def pick(cond, **kw):
    for fr in meta["frames"]:
        if fr["condition"] == cond and all(abs(fr[k] - v) < 1e-6 for k, v in kw.items()):
            return fr
    raise KeyError((cond, kw))

cells = []
for az in (-40, -20, 0, 20, 40):
    fr = pick("static_changing_azimuth", sun_azimuth_deg=float(az))
    cells.append((fr, f"static az {az:+d}"))
for disp in (-2.0, 0.0, 3.0):
    fr = pick("moving_fixed_light", displacement_px_up=disp)
    cells.append((fr, f"fixed light disp {disp:+.1f}px up"))

W, H, label_h = 320, 240, 22
cols = 5
rows = (len(cells) + cols - 1) // cols
sheet = Image.new("RGB", (cols * W, rows * (H + label_h)), (20, 20, 20))
d = ImageDraw.Draw(sheet)
for i, (fr, label) in enumerate(cells):
    img = Image.open(os.path.join(base, "dataset", fr["file"])).convert("RGB")
    img = img.resize((W, H))
    x, y = (i % cols) * W, (i // cols) * (H + label_h)
    sheet.paste(img, (x, y + label_h))
    d.text((x + 6, y + 5), label, fill=(255, 255, 255))
out = os.path.join(base, "contact-sheet.png")
sheet.save(out)
print(out, sheet.size)
