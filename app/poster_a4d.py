"""Render a poster for a 4DAnything model: the object at the middle frame, seen from the input camera, transparent
background, cropped to the object. Written next to the web model as poster.webp (and poster.png), like poster.py.
Usage (in the a4d container, PYTHONPATH=/opt/a4d): python poster_a4d.py <clip folder> <out_dir> [--height 720]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from anything4d.io.gaussians import load_gaussians
from anything4d.render.gaussians import layout_matrix, render, transform


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    rec, pre = a.clip / "recon", a.clip / "precompute"
    lay = json.loads((rec / "layout.json").read_text())["layout"]
    files = sorted((rec / "object").glob("*.npz"))
    t = len(files) // 2
    cams = np.load(pre / "cameras.npz")
    K = cams["intrinsics"][t].astype(np.float64)
    W, H = (int(v) for v in cams["image_size"])
    A, b, s = layout_matrix(lay[t])
    g = transform(load_gaussians(str(files[t])), A, b, s)
    img, al = render(g, np.eye(4), K, W, H, bg=(0.0, 0.0, 0.0), with_alpha=True)   # premultiplied on black
    rgb = img.astype(np.float64) / 255
    straight = np.where(al[..., None] > 1e-4, rgb / np.maximum(al[..., None], 1e-4), 0).clip(0, 1)
    rgba = (np.concatenate((straight, al[..., None].clip(0, 1)), -1) * 255 + 0.5).astype(np.uint8)
    ys, xs = np.nonzero(al > 0.05)
    if len(ys):                                   # crop to the object with a margin, keep 3:4 portrait framing
        cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
        bh = (ys.max() - ys.min()) * 1.12
        bw = max((xs.max() - xs.min()) * 1.12, bh * 0.75)
        bh = max(bh, bw / 0.75)
        y0, y1 = int(max(0, cy - bh / 2)), int(min(H, cy + bh / 2))
        x0, x1 = int(max(0, cx - bw / 2)), int(min(W, cx + bw / 2))
        rgba = rgba[y0:y1, x0:x1]
    im = Image.fromarray(rgba, "RGBA")
    scale = a.height / im.height
    im = im.resize((max(1, round(im.width * scale)), a.height), Image.LANCZOS)
    a.out.mkdir(parents=True, exist_ok=True)
    im.save(a.out / "poster.webp", quality=88)
    im.save(a.out / "poster.png", optimize=True)
    print(f"poster: {a.out / 'poster.webp'} {im.size}")


if __name__ == "__main__":
    main()
