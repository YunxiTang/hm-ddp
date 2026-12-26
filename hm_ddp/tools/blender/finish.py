"""Flatten renders onto white and crop to the content with a margin.

    finish.py [--same] SRC DST [SRC DST ...]

With --same, all pictures (of one size) are cropped to the same box, for panels of one figure.
"""
import sys
import numpy as np
from PIL import Image

args = sys.argv[1:]
same = "--same" in args
if same:
    args.remove("--same")
images, boxes = [], []
for src in args[::2]:
    im = np.asarray(Image.open(src).convert("RGBA")).astype(float) / 255
    rgb = im[..., :3] * im[..., 3:] + (1 - im[..., 3:])
    ink = np.abs(rgb - rgb[2, 2]).sum(-1) > 0.3  # differs from the corner colour, not faint floor shading
    ys, xs = np.nonzero(ink)
    m = int((0.01 if same else 0.05) * max(rgb.shape[:2]))
    images.append(rgb)
    boxes.append((max(ys.min() - m, 0), min(ys.max() + m, rgb.shape[0]),
                  max(xs.min() - m, 0), min(xs.max() + m, rgb.shape[1])))
if same:
    b = np.array(boxes)
    boxes = [(b[:, 0].min(), b[:, 1].max(), b[:, 2].min(), b[:, 3].max())] * len(b)
for rgb, (y0, y1, x0, x1), dst in zip(images, boxes, args[1::2]):
    Image.fromarray((rgb[y0:y1, x0:x1] * 255).round().astype(np.uint8)).save(dst, optimize=True)
    print(dst, x1 - x0, y1 - y0)
