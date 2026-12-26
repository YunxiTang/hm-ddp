"""Join the two poses of the hammer and of the cup into one teaser tile each.

    teaser_objects.py DIR    DIR/teaser_<object>_<0,1>_rgba.png -> DIR/gallery_sharpa_<object>.png

The hammer's poses go one above the other, with the hand at the same place, so that the handle is seen
to move; the cup's go side by side.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

out = Path(sys.argv[1])
for name, axis, gap, m in (("hammer", 0, 30, 12), ("cup", 1, 40, 12)):
    images = []
    for i in range(2):
        im = np.asarray(Image.open(out / f"teaser_{name}_{i}_rgba.png").convert("RGBA")).astype(float) / 255
        images.append(im[..., :3] * im[..., 3:] + 1 - im[..., 3:])
    boxes = []
    for im in images:
        ys, xs = np.nonzero((1 - im).sum(-1) > 0.1)
        boxes.append([ys.min() - m, ys.max() + m, xs.min() - m, xs.max() + m])
    b = np.array(boxes)
    keep = 2 if axis == 0 else 0  # the direction in which both poses share the crop
    b[:, keep], b[:, keep + 1] = b[:, keep].min(), b[:, keep + 1].max()
    b = b.clip(0, [images[0].shape[0]] * 2 + [images[0].shape[1]] * 2)
    parts = [im[y0:y1, x0:x1] for im, (y0, y1, x0, x1) in zip(images, b)]
    space = np.ones((gap, parts[0].shape[1], 3) if axis == 0 else (parts[0].shape[0], gap, 3))
    tile = np.concatenate([parts[0], space, parts[1]], axis)
    Image.fromarray((tile * 255).round().astype(np.uint8)).save(out / f"gallery_sharpa_{name}.png", optimize=True)
    print(name, tile.shape[1], tile.shape[0], f"{tile.shape[1] / tile.shape[0]:.2f}")
