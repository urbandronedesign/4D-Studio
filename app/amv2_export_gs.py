"""Package ActionMeshV2's Gaussians for the per-frame player (web/index.html): one PLY per frame, frames.json, a poster.

ActionMeshV2 decodes its Gaussians again at every frame, so there is nothing to link from one frame to the next: the
frames are played as a sequence of ordinary 3D Gaussian splatting files, which PlayCanvas reads as they are. Each PLY
is rewritten without its unused normals (56 bytes per Gaussian instead of 68).
Usage (in the amv2 container): python amv2_export_gs.py <run folder> <out_dir> [--height 720]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

SH_C0 = 0.28209479177387814


def read_ply(path: Path):
    """(names, (N, P) float32 array) of a binary little-endian PLY whose vertex properties are all floats."""
    raw = path.read_bytes()
    end = raw.index(b"end_header\n") + len(b"end_header\n")
    names, count = [], 0
    for line in raw[:end].decode("ascii").splitlines():
        w = line.split()
        if w[:2] == ["element", "vertex"]:
            count = int(w[2])
        elif w[:1] == ["property"]:
            if w[1] not in ("float", "float32"):
                raise ValueError(f"{path}: property {w[-1]} is {w[1]}, expected float")
            names.append(w[-1])
    return names, np.frombuffer(raw, dtype="<f4", count=count * len(names), offset=end).reshape(count, len(names))


def write_ply(path: Path, names, data):
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(data)}",
            *(f"property float {n}" for n in names), "end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(head) + "\n").encode("ascii"))
        f.write(np.ascontiguousarray(data, dtype="<f4").tobytes())


def poster(names, data, height, yaw=25.0, pitch=10.0):
    """RGBA (H, W, 4) uint8 of one frame: its opaque Gaussians as points with their base colour, Y up, front +Z."""
    col = {n: k for k, n in enumerate(names)}
    opacity = 1 / (1 + np.exp(-data[:, col["opacity"]]))
    keep = opacity > 0.3
    p = data[keep][:, [col["x"], col["y"], col["z"]]].astype(np.float64)
    rgb = (0.5 + SH_C0 * data[keep][:, [col["f_dc_0"], col["f_dc_1"], col["f_dc_2"]]]).clip(0, 1)
    y, t = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    pv = p @ (rx @ ry).T
    lo, hi = np.percentile(pv[:, :2], 0.5, axis=0), np.percentile(pv[:, :2], 99.5, axis=0)
    width = int(height * 0.75)
    scale = (height * 0.9) / max(hi[1] - lo[1], (hi[0] - lo[0]) / 0.75, 1e-9)
    px = np.round((pv[:, 0] - (lo[0] + hi[0]) / 2) * scale + width / 2).astype(int)
    py = np.round(height / 2 - (pv[:, 1] - (lo[1] + hi[1]) / 2) * scale).astype(int)
    src = np.tile(np.arange(len(px)), 9)
    qx = np.concatenate([px + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    qy = np.concatenate([py + dy for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    ok = (qx >= 0) & (qx < width) & (qy >= 0) & (qy < height)
    src, pix = src[ok], (qy * width + qx)[ok]
    order = np.lexsort((pv[src, 2], pix))
    pix, src = pix[order], src[order]
    last = np.r_[pix[1:] != pix[:-1], True]
    img = np.zeros((height * width, 4))
    img[pix[last], :3] = rgb[src[last]]
    img[pix[last], 3] = 1
    return (img.reshape(height, width, 4) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    sel = json.loads((a.run / "selection.json").read_text())
    files = sorted((a.run / "result" / "gaussians").glob("frame_*.ply"))
    if not files:
        raise SystemExit(f"error: no Gaussian frames in {a.run / 'result' / 'gaussians'}")
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("frame_*.ply"):
        old.unlink()
    lo, hi, counts, sizes, names_out = None, None, [], [], None
    for k, f in enumerate(files):
        names, data = read_ply(f)
        cols = [i for i, n in enumerate(names) if n not in ("nx", "ny", "nz")]
        names_out = [names[i] for i in cols]
        dst = a.out / f"frame_{k:04d}.ply"
        write_ply(dst, names_out, data[:, cols])
        xyz = data[:, [names.index("x"), names.index("y"), names.index("z")]]
        opaque = xyz[data[:, names.index("opacity")] > 0]            # opacity logit > 0: more than half opaque
        opaque = opaque if len(opaque) else xyz
        a_lo, a_hi = np.percentile(opaque, 0.5, axis=0), np.percentile(opaque, 99.5, axis=0)
        lo = a_lo if lo is None else np.minimum(lo, a_lo)
        hi = a_hi if hi is None else np.maximum(hi, a_hi)
        counts.append(len(data)); sizes.append(dst.stat().st_size)
        if k == 0:
            im = Image.fromarray(poster(names, data, a.height), "RGBA")
            im.save(a.out / "poster.webp", quality=88); im.save(a.out / "poster.png", optimize=True)
    fps = sel["fps"]
    manifest = {"run": a.run.name, "kind": "actionmeshv2-gaussians", "yUp": True, "fps": round(fps, 4),
                "frames": [f"frame_{k:04d}.ply" for k in range(len(files))], "sizes": sizes,
                "avgMB": round(sum(sizes) / len(sizes) / 1048576, 3), "variants": ["full"],
                "center": [round(float(v), 5) for v in (lo + hi) / 2], "radius": round(float(np.linalg.norm(hi - lo) / 2), 5),
                "count": len(files), "seconds": round(len(files) / fps, 3), "gaussians": int(np.mean(counts)),
                "bytes": int(sum(sizes))}
    (a.out / "frames.json").write_text(json.dumps(manifest))
    print(f"gaussians: {len(files)} frames, {manifest['gaussians']} per frame, {sum(sizes) / 1e6:.0f} MB, "
          f"radius {manifest['radius']}")


if __name__ == "__main__":
    main()
