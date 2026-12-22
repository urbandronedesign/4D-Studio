"""Poster and facts for an ActionMeshV2 result: the mesh in its first pose, seen a little from the side, on a
transparent background (poster.webp, poster.png), and mesh.json (frames, fps, vertices, faces, size) for the app.

No renderer is needed: points sampled on the surface are projected and depth-tested (numpy only), lit by their
face normal. A textured or vertex-coloured mesh keeps its colours when trimesh can read them, else it is clay.
Usage (in the amv2 container): python poster_amv2.py <run folder> <out_dir> [--height 720]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image

CLAY = np.array([0.80, 0.82, 0.86])


def render(mesh: trimesh.Trimesh, height: int, yaw=25.0, pitch=10.0, samples=600_000) -> np.ndarray:
    """RGBA (H, W, 4) uint8 of the mesh, orthographic, Y up, its front (+Z) turned by yaw and pitch degrees."""
    points, faces = trimesh.sample.sample_surface(mesh, samples, seed=0)[:2]
    normals = mesh.face_normals[faces]
    colors = np.tile(CLAY, (len(points), 1))
    try:
        visual = mesh.visual if mesh.visual.kind == "vertex" else mesh.visual.to_color()
        vc = np.asarray(visual.vertex_colors, dtype=np.float64)[:, :3] / 255
        if len(vc) == len(mesh.vertices) and vc.std() > 1e-3:
            colors = vc[mesh.faces[faces]].mean(axis=1)
    except Exception:  # no usable colours: clay
        pass
    y, p = np.radians(yaw), np.radians(pitch)
    ry = np.array([[np.cos(y), 0, -np.sin(y)], [0, 1, 0], [np.sin(y), 0, np.cos(y)]])
    rx = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    rot = rx @ ry                                      # world -> view; the camera looks down -Z
    pv, nv = points @ rot.T, normals @ rot.T
    lo, hi = pv[:, :2].min(0), pv[:, :2].max(0)
    scale = (height * 0.9) / max(hi[1] - lo[1], (hi[0] - lo[0]) / 0.75, 1e-9)
    width = int(height * 0.75)
    px = np.round((pv[:, 0] - (lo[0] + hi[0]) / 2) * scale + width / 2).astype(int)
    py = np.round(height / 2 - (pv[:, 1] - (lo[1] + hi[1]) / 2) * scale).astype(int)
    light = np.array([0.35, 0.55, 0.76])
    rgb = colors * (0.35 + 0.65 * np.abs(nv @ light))[:, None]     # abs: meshes with flipped faces still read
    z = pv[:, 2]
    # every point covers 3x3 pixels, so that no gap between samples lets the far side of the mesh show through
    src = np.tile(np.arange(len(px)), 9)
    qx = np.concatenate([px + dx for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    qy = np.concatenate([py + dy for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    ok = (qx >= 0) & (qx < width) & (qy >= 0) & (qy < height)
    src, pix = src[ok], (qy * width + qx)[ok]
    order = np.lexsort((z[src], pix))                  # per pixel, the nearest point (largest z) comes last
    pix, src = pix[order], src[order]
    last = np.r_[pix[1:] != pix[:-1], True]
    img = np.zeros((height * width, 4))
    img[pix[last], :3] = rgb[src[last]]
    img[pix[last], 3] = 1
    return (img.reshape(height, width, 4).clip(0, 1) * 255 + 0.5).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--height", type=int, default=720)
    a = ap.parse_args()
    glb = a.run / "result" / "animated.glb"
    sel = json.loads((a.run / "selection.json").read_text())
    scene = trimesh.load(glb, force="scene")
    mesh = scene.to_geometry() if hasattr(scene, "to_geometry") else scene.dump(concatenate=True)
    joints = 0
    try:                                               # the skin's joint count, from the glTF JSON chunk
        raw = glb.read_bytes()
        n = int.from_bytes(raw[12:16], "little")
        gltf = json.loads(raw[20:20 + n])
        joints = max((len(s.get("joints", [])) for s in gltf.get("skins", [])), default=0)
    except Exception:
        pass
    a.out.mkdir(parents=True, exist_ok=True)
    info = {"frames": sel["count"], "fps": round(sel["fps"], 4), "seconds": round(sel["count"] / sel["fps"], 3),
            "vertices": int(len(mesh.vertices)), "faces": int(len(mesh.faces)), "joints": joints,
            "bytes": glb.stat().st_size}
    (a.out / "mesh.json").write_text(json.dumps(info, indent=1))
    print(f"mesh: {info}")
    im = Image.fromarray(render(mesh, a.height), "RGBA")
    im.save(a.out / "poster.webp", quality=88)
    im.save(a.out / "poster.png", optimize=True)
    print(f"poster: {a.out / 'poster.webp'} {im.size}")


if __name__ == "__main__":
    main()
