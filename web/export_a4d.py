"""Export a 4DAnything reconstruction (one object, per-frame Gaussians) into the web 4D player's .s4d format.

4DAnything (https://github.com/nathalie000/4DAnything) writes, for a clip folder <clip>:
    precompute/cameras.npz   intrinsics (F,3,3) in pixels, cam_c2w (F,4,4) OpenCV camera-to-world, image_size (W,H)
    precompute/scene.npz     VGGT-Omega depth (F,h,w), used for the scale (optional: pointmaps.npz otherwise)
    recon/layout.json        per frame: object -> camera rotation (wxyz), translation, scale
    recon/object/NNNN.npz    the deformed Gaussians of frame N, in object space (same count every frame)

The player renders Gaussians that move linearly in time (position(t) = mu + v * (t - t0)) and fade with
exp(-0.5 ((t - t0) / sigma_t)^2), hidden below header.marginal_threshold. One record per Gaussian and per pair of
consecutive frames reproduces the per-frame motion exactly: the record sits at the midpoint of the two frames, moves
from the first position to the second during that frame interval, and is hidden outside it (marginal threshold 0.98,
so opacity stays within 2 % of its value while it is visible). The player needs no change.
Frame i is shown at i / fps + DELTA (1 % of a frame later), so that each frame time falls inside exactly one interval;
the last interval is stretched by 2 DELTA to hold the last frame. Consecutive intervals overlap by 0.4 % of a frame,
where the same splat is drawn twice at the same place, rather than leave a gap where nothing would be drawn.

World: frame 0's camera (as 4DAnything's scene videos), converted from OpenCV to Y up, scaled so the median scene
depth is 2 units. Colour: SH band 0 only (4DAnything has no higher bands).

Usage: python export_a4d.py --clip <clip folder> --out model_sh0.s4d --fps 12 [--max-records 2000000]
The default cap keeps the file within the size of the larger 4DAnyone models (about 70 MB, 2 M records).
Only numpy is needed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

C0 = 0.28209479177387814
FLIP = np.array([-1.0, -1.0, 1.0])            # 4DAnything layout (PyTorch3D camera) -> OpenCV camera
YUP = np.diag([1.0, -1.0, -1.0])              # OpenCV axes (y down, z forward) -> player world (y up, z backward)
MARGINAL = 0.98
HOME_FOV = 40.0                               # degrees, the player's starting lens
DELTA = 0.01                                  # of a frame: where the player samples frame i
OVERLAP = 0.002                               # of a frame: intervals overlap by this much on each side, so the
                                              # rounding of t0 (u16) and sigma (f16) never opens a gap between them


def quat_to_matrix(q):
    """wxyz (..., 4) -> rotation matrices (..., 3, 3)."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(q.shape[:-1] + (3, 3))


def matrix_to_quat(m):
    """Rotation matrices (..., 3, 3) -> wxyz with w >= 0."""
    m = np.asarray(m, np.float64)
    t = np.trace(m, axis1=-2, axis2=-1)
    q = np.stack([np.sqrt(np.maximum(0, 1 + t)) / 2,
                  np.copysign(np.sqrt(np.maximum(0, 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2])) / 2, m[..., 2, 1] - m[..., 1, 2]),
                  np.copysign(np.sqrt(np.maximum(0, 1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2])) / 2, m[..., 0, 2] - m[..., 2, 0]),
                  np.copysign(np.sqrt(np.maximum(0, 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2])) / 2, m[..., 1, 0] - m[..., 0, 1])], -1)
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(q[..., :1] < 0, -q, q)


def qmul(a, b):
    """Hamilton product of wxyz quaternions, broadcasting."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def load_frame(path):
    """Activated Gaussians of one saved frame, unfiltered (the same rows every frame), as 4DAnything's load_gaussians."""
    g = np.load(path, allow_pickle=True)
    ip = json.loads(str(g["init_params"]))
    aabb = np.array(ip["aabb"], np.float64)
    xyz = g["_xyz"].astype(np.float64) * aabb[3:] + aabb[:3]
    raw = g["_scaling"].astype(np.float64) + np.log(np.expm1(ip["scaling_bias"]))
    sp = np.logaddexp(0, raw) if ip["scaling_activation"] == "softplus" else np.exp(raw)
    scale = np.sqrt(sp ** 2 + ip["mininum_kernel_size"] ** 2)
    quat = g["_rotation"].astype(np.float64) + np.array([1.0, 0, 0, 0])
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    base = 0.5 + C0 * g["_features_dc"][:, 0, :3].astype(np.float64)
    ob = ip["opacity_bias"]
    opacity = 1 / (1 + np.exp(-(g["_opacity"][:, 0].astype(np.float64) + np.log(ob / (1 - ob)))))
    return {"xyz": xyz, "scale": scale, "quat": quat, "base": base, "opacity": opacity}


def layout_matrix(lay):
    """Object -> OpenCV camera for one frame of layout.json: rotation A, translation b, uniform scale s."""
    R = quat_to_matrix(np.asarray(lay["rotation_wxyz"], np.float64))
    return np.diag(FLIP) @ R.T, FLIP * np.asarray(lay["translation"], np.float64), float(lay["scale"][0])


def scene_scale(pre: Path):
    """Factor that brings the median scene depth to 2 units (as 4DAnything's scene videos)."""
    if (pre / "scene.npz").exists():
        d = np.load(pre / "scene.npz")["depth"]
    else:
        d = np.load(pre / "pointmaps.npz")["pointmaps"][:, 2]
    d = d[np.isfinite(d) & (d > 0)]
    return 2.0 / float(np.median(d)) if d.size else 1.0


def load_clip(clip: Path):
    """Per-frame Gaussians in the player's world, plus the cameras. Returns (frames, cameras, size)."""
    pre, rec = clip / "precompute", clip / "recon"
    lay = json.loads((rec / "layout.json").read_text())["layout"]
    cams = np.load(pre / "cameras.npz")
    K, c2w = cams["intrinsics"].astype(np.float64), cams["cam_c2w"].astype(np.float64)
    W, H = (int(v) for v in cams["image_size"])
    files = sorted((rec / "object").glob("*.npz"))
    if not files:
        raise SystemExit(f"no per-frame Gaussians in {rec / 'object'}")
    F = len(files)
    if len(lay) < F or len(c2w) < F:
        raise SystemExit(f"{F} frames of Gaussians but {len(lay)} layouts and {len(c2w)} cameras")
    k = scene_scale(pre)
    w2c0 = np.linalg.inv(c2w[0])
    frames, cameras = [], []
    for t, f in enumerate(files):
        g = load_frame(f)
        A, b, s = layout_matrix(lay[t])
        M = w2c0 @ c2w[t]                                    # camera t -> camera 0 (OpenCV)
        Rw = YUP @ M[:3, :3] @ A                             # object -> world rotation
        tw = k * (YUP @ (M[:3, :3] @ b + M[:3, 3]))
        frames.append({"xyz": (k * s) * g["xyz"] @ Rw.T + tw, "scale": (k * s) * g["scale"],
                       "quat": qmul(matrix_to_quat(Rw)[None], g["quat"]), "base": g["base"], "opacity": g["opacity"]})
        cw = np.eye(4)                                       # camera t in the world, OpenCV camera axes
        cw[:3, :3] = YUP @ M[:3, :3]
        cw[:3, 3] = k * (YUP @ M[:3, 3])
        cameras.append({"name": f"{t:04d}", "K": K[t].tolist(), "w2c": np.linalg.inv(cw).tolist(), "width": W, "height": H})
    counts = {len(fr["xyz"]) for fr in frames}
    if len(counts) != 1:
        raise SystemExit(f"the frames do not have the same number of Gaussians ({sorted(counts)}): not a 4DAnything track")
    return frames, cameras, (W, H)


def build_records(frames, fps, min_opacity, max_records):
    """One record per kept Gaussian and per frame interval (one per Gaussian for a single frame)."""
    F = len(frames)
    op_all = np.stack([fr["opacity"] for fr in frames])                     # (F, N)
    keep = np.flatnonzero(op_all.max(0) > min_opacity)
    segs = max(1, F - 1)
    if len(keep) * segs > max_records:                                      # keep the most visible Gaussians
        weight = op_all.mean(0)[keep] * np.cbrt(np.prod(frames[0]["scale"][keep], 1))
        keep = keep[np.sort(np.argsort(-weight, kind="stable")[: max(1, max_records // segs)])]
    n = len(keep)
    root = math.sqrt(2 * math.log(1 / MARGINAL))
    out = {k: [] for k in ("mu", "v", "t0", "sig", "scale", "quat", "base", "op")}
    for i in range(segs):
        a, b = frames[i], frames[min(i + 1, F - 1)]
        xa, xb = a["xyz"][keep], b["xyz"][keep]
        qa, qb = a["quat"][keep], b["quat"][keep]
        qb = np.where((qa * qb).sum(-1, keepdims=True) < 0, -qb, qb)        # same hemisphere, then nlerp
        v = (xb - xa) * fps if F > 1 else np.zeros_like(xa)
        start = (i - OVERLAP) / fps                                         # interval [start, end] of this record
        end = (i + 1 + OVERLAP + (2 * DELTA if i == segs - 1 else 0)) / fps if F > 1 else 0.0
        t0 = (start + end) / 2
        out["mu"].append(xa + v * (t0 - i / fps))
        out["v"].append(v)
        out["t0"].append(np.full(n, t0))
        out["sig"].append(np.full(n, (end - start) / 2 / root if F > 1 else 6e4))
        out["scale"].append((a["scale"][keep] + b["scale"][keep]) / 2)
        out["quat"].append(qa + qb)
        out["base"].append(a["base"][keep])
        out["op"].append((a["opacity"][keep] + b["opacity"][keep]) / 2)
    r = {k: np.concatenate(v) for k, v in out.items()}
    r["quat"] /= np.linalg.norm(r["quat"], axis=-1, keepdims=True)
    r["quat"][r["quat"][:, 0] < 0] *= -1
    return r, n, len(frames[0]["xyz"])


def write_s4d(path: Path, r, frames_n, fps, cameras, source):
    """Write records in the S4D2 layout (i16 quaternion, f16 colour, no SH bands), sorted by start time."""
    n = len(r["t0"])
    half = r["sig"] * math.sqrt(2 * math.log(1 / MARGINAL)) if frames_n > 1 else np.zeros(n)
    t_start = r["t0"] - half
    order = np.argsort(t_start, kind="stable")
    r = {k: v[order] for k, v in r.items()}
    t_start = t_start[order]
    mu = r["mu"]
    lo, hi = mu.min(0), mu.max(0)
    tlo, thi = float(r["t0"].min()), float(r["t0"].max())
    q16 = lambda x, l, h: np.clip(np.round((x - l) / np.maximum(h - l, 1e-9) * 65535), 0, 65535).astype("<u2")
    rec = np.dtype([("mu", "<u2", 3), ("t0", "<u2"), ("v", "<f2", 3), ("sig", "<f2"), ("ls", "<f2", 3), ("q", "<i2", 4),
                    ("dc", "<f2", 3), ("op", "u1"), ("pad", "u1")])
    out = np.zeros(n, rec)
    out["mu"] = q16(mu, lo, hi)
    out["t0"] = q16(r["t0"], tlo, thi)
    out["v"] = r["v"]
    out["sig"] = np.minimum(r["sig"], 6e4)
    out["ls"] = np.log(np.maximum(r["scale"], 1e-7))
    out["q"] = np.clip(np.round(r["quat"] * 32767), -32767, 32767)
    out["dc"] = r["base"]
    out["op"] = np.round(np.clip(r["op"], 0, 1) * 255)

    solid = r["op"] > 0.5 if (r["op"] > 0.5).any() else np.ones(n, bool)
    plo, phi = np.percentile(mu[solid], 1, 0), np.percentile(mu[solid], 99, 0)
    center = (plo + phi) / 2
    radius = float(max(np.max(phi - plo) / 2, 1e-3))
    # Home view: a 40 degree lens looking from where the clip was filmed (frame 0's camera direction), far enough back to
    # see the object's whole path. Not frame 0's camera itself: a telephoto shot (the kangaroo example is about 10
    # degrees) aimed where the clip starts would crop the object as soon as it moves. The exact cameras stay in
    # header.cameras for ?eval renders.
    cam = cameras[0]
    c2w = np.linalg.inv(np.asarray(cam["w2c"]))
    fov_y = HOME_FOV
    forward = c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])                  # OpenCV camera: +z looks forward
    eye = center - forward * radius / math.tan(math.radians(fov_y) / 2) * 1.1
    progress = []
    step = max(1, n // 256)
    for c in list(range(step, n, step)) + [n]:
        progress.append([int(c), float(t_start[c]) if c < n else None])
    header = {
        "format": "s4d/2", "count": int(n), "stride": int(rec.itemsize), "sh_degree": 0, "sh_scale": 0.0, "sh_scales": [],
        "enc": {"quat": "i16", "color": "f16"}, "marginal_threshold": MARGINAL if frames_n > 1 else 0.0,
        "cameras": cameras, "fps": fps, "frames": frames_n,
        "times": [DELTA / fps, (frames_n - 1 + DELTA) / fps] if frames_n > 1 else [0.0, 0.0],
        "bbox": [lo.tolist(), hi.tolist()], "trange": [tlo, thi],
        "center": center.tolist(), "radius": radius, "up": [0, 1, 0],
        "home": {"eye": eye.tolist(), "target": center.tolist(), "fov_y": fov_y, "name": cam["name"]},
        "sync_sort": True,                    # each Gaussian lives one frame: the player draws at the sorted time
        "progress": progress, "source": source,
    }
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"S4D2")
        f.write(np.uint32(len(hb)).tobytes())
        f.write(hb)
        f.write(out.tobytes())
    return header


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True, type=Path, help="4DAnything clip folder (with precompute/ and recon/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, required=True, help="frame rate of the frames 4DAnything used (source fps / stride)")
    ap.add_argument("--min-opacity", type=float, default=0.02, help="drop Gaussians never more opaque than this")
    ap.add_argument("--max-records", type=int, default=2_000_000,
                    help="cap on records (Gaussians x frame intervals); keeps the most visible Gaussians")
    a = ap.parse_args()
    frames, cameras, _ = load_clip(a.clip)
    r, n, total = build_records(frames, a.fps, a.min_opacity, a.max_records)
    h = write_s4d(a.out, r, len(frames), a.fps, cameras,
                  {"pipeline": "4danything", "clip": a.clip.name, "gaussians_total": total, "gaussians_kept": n})
    print(json.dumps({"out": str(a.out), "frames": len(frames), "fps": a.fps, "gaussians": n, "dropped": total - n,
                      "records": h["count"], "mb": round(a.out.stat().st_size / 2**20, 2),
                      "radius": round(h["radius"], 3), "center": np.round(h["center"], 3).tolist()}, indent=1))


if __name__ == "__main__":
    main()
