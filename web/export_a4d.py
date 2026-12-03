"""Export a 4DAnything reconstruction (one object, per-frame Gaussians) into the web 4D player's .s4d format.

4DAnything (https://github.com/nathalie000/4DAnything) writes, for a clip folder <clip>:
    precompute/cameras.npz   intrinsics (F,3,3) in pixels, cam_c2w (F,4,4) OpenCV camera-to-world, image_size (W,H)
    precompute/scene.npz     VGGT-Omega depth (F,h,w), used for the scale (optional: pointmaps.npz otherwise)
    recon/layout.json        per frame: object -> camera rotation (wxyz), translation, scale
    recon/object/NNNN.npz    the deformed Gaussians of frame N, in object space (same Gaussians every frame: only
                             their positions and rotations change; scale, colour and opacity stay the same)
    selection.json           optional, written by app/pipeline_a4d.sh: the source time of each frame (seconds)

Two layouts (--format):
  track (default, "S4D3")  every Gaussian once (scale, colour, opacity), then for each frame its position (u16 x 3 in
                           the model's bounding box) and object-space rotation (i8 x 4), plus one object rotation and
                           scale per frame in the header. The player interpolates between frames. Nothing is dropped:
                           10 bytes per Gaussian per frame, stored as the change from the previous frame and split into
                           byte planes, which halves the gzipped download (see write_track).
  records ("S4D2")         the player's generic format, Gaussians that move linearly in time (position(t) = mu + v (t - t0))
                           and fade with exp(-0.5 ((t - t0) / sigma_t)^2), hidden below header.marginal_threshold. One
                           record per Gaussian and per pair of consecutive frames reproduces the per-frame motion: the
                           record moves from the first position to the second during that interval and is hidden
                           outside it (marginal threshold 0.98, so opacity stays within 2 %). Frame i is shown at
                           t_i + DELTA (1 % of the interval later), so each frame time falls inside exactly one interval;
                           consecutive intervals overlap by 0.2 % per side rather than leave a gap. 38 bytes per Gaussian
                           per frame, so --max-records keeps only the most visible Gaussians of a large object.

World: frame 0's camera (as 4DAnything's scene videos), converted from OpenCV to Y up, scaled so the median scene
depth is 2 units. Colour: SH band 0 only (4DAnything has no higher bands).

Usage: python export_a4d.py --clip <clip folder> --out model_sh0.s4d --fps 12 [--format track|records]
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


def clip_times(clip: Path, frames_n: int, fps: float):
    """Time of each frame in seconds from the first: selection.json when the pipeline wrote one, else i / fps."""
    sel = clip / "selection.json"
    if sel.exists():
        t = np.asarray(json.loads(sel.read_text())["times"], np.float64)
        if len(t) == frames_n and np.all(np.diff(t) > 0):
            return t - t[0]
        print(f"warning: {sel} does not match the {frames_n} reconstructed frames; using {fps} fps")
    return np.arange(frames_n) / fps


def load_clip(clip: Path, object_space: bool = False):
    """Per-frame Gaussians in the player's world, plus the cameras. Returns (frames, cameras, size).
    Each frame also carries "Rw" (object -> world rotation) and "ks" (object -> world scale); with object_space the
    frame also keeps the Gaussians' object-space rotations ("qobj") and scales ("sobj")."""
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
        fr = {"xyz": (k * s) * g["xyz"] @ Rw.T + tw, "base": g["base"], "opacity": g["opacity"], "Rw": Rw, "ks": k * s}
        if object_space:
            fr.update(qobj=g["quat"], sobj=g["scale"])
        else:
            fr.update(scale=(k * s) * g["scale"], quat=qmul(matrix_to_quat(Rw)[None], g["quat"]))
        frames.append(fr)
        cw = np.eye(4)                                       # camera t in the world, OpenCV camera axes
        cw[:3, :3] = YUP @ M[:3, :3]
        cw[:3, 3] = k * (YUP @ M[:3, 3])
        cameras.append({"name": f"{t:04d}", "K": K[t].tolist(), "w2c": np.linalg.inv(cw).tolist(), "width": W, "height": H})
    counts = {len(fr["xyz"]) for fr in frames}
    if len(counts) != 1:
        raise SystemExit(f"the frames do not have the same number of Gaussians ({sorted(counts)}): not a 4DAnything track")
    return frames, cameras, (W, H)


def build_records(frames, times, min_opacity, max_records):
    """One record per kept Gaussian and per frame interval (one per Gaussian for a single frame). times: seconds."""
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
        dt = times[i + 1] - times[i] if F > 1 else 1.0
        v = (xb - xa) / dt if F > 1 else np.zeros_like(xa)
        start = times[i] - OVERLAP * dt                                     # interval [start, end] of this record
        end = times[i + 1] + (OVERLAP + (2 * DELTA if i == segs - 1 else 0)) * dt if F > 1 else 0.0
        t0 = (start + end) / 2
        out["mu"].append(xa + v * (t0 - times[i]))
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


def framing(points, opacity, cameras):
    """Centre, radius and home view of a model from its (solid) points: a 40 degree lens looking from where the clip
    was filmed (frame 0's camera direction), far enough back to see the object's whole path. Not frame 0's camera
    itself: a telephoto shot (the kangaroo example is about 10 degrees) aimed where the clip starts would crop the
    object as soon as it moves. The exact cameras stay in header.cameras for ?eval renders."""
    solid = opacity > 0.5 if (opacity > 0.5).any() else np.ones(len(points), bool)
    plo, phi = np.percentile(points[solid], 1, 0), np.percentile(points[solid], 99, 0)
    center = (plo + phi) / 2
    radius = float(max(np.max(phi - plo) / 2, 1e-3))
    cam = cameras[0]
    c2w = np.linalg.inv(np.asarray(cam["w2c"]))
    forward = c2w[:3, 2] / np.linalg.norm(c2w[:3, 2])                  # OpenCV camera: +z looks forward
    eye = center - forward * radius / math.tan(math.radians(HOME_FOV) / 2) * 1.1
    return {"center": center.tolist(), "radius": radius, "up": [0, 1, 0],
            "home": {"eye": eye.tolist(), "target": center.tolist(), "fov_y": HOME_FOV, "name": cam["name"]}}


def write_s4d(path: Path, r, times, cameras, source):
    """Write records in the S4D2 layout (i16 quaternion, f16 colour, no SH bands), sorted by start time."""
    n, frames_n = len(r["t0"]), len(times)
    fps = (frames_n - 1) / float(times[-1] - times[0]) if frames_n > 1 else 1.0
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

    progress = []
    step = max(1, n // 256)
    for c in list(range(step, n, step)) + [n]:
        progress.append([int(c), float(t_start[c]) if c < n else None])
    header = {
        "format": "s4d/2", "count": int(n), "stride": int(rec.itemsize), "sh_degree": 0, "sh_scale": 0.0, "sh_scales": [],
        "enc": {"quat": "i16", "color": "f16"}, "marginal_threshold": MARGINAL if frames_n > 1 else 0.0,
        "cameras": cameras, "fps": round(fps, 6), "frames": frames_n,
        "times": [float(times[0] + DELTA * (times[1] - times[0])), float(times[-1] + DELTA * (times[-1] - times[-2]))]
                 if frames_n > 1 else [0.0, 0.0],
        "key_times": [round(float(t), 6) for t in times],
        "bbox": [lo.tolist(), hi.tolist()], "trange": [tlo, thi], **framing(mu, r["op"], cameras),
        "sync_sort": True,                    # each Gaussian lives one frame: the player draws at the sorted time
        "progress": progress, "source": source,
    }
    write_file(path, b"S4D2", header, [out.tobytes()])
    return header


def write_file(path: Path, magic: bytes, header, blocks):
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-len(hb) % 4)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(magic)
        f.write(np.uint32(len(hb)).tobytes())
        f.write(hb)
        for b in blocks:
            f.write(b)
    tmp.replace(path)


STATIC = np.dtype([("ls", "<f2", 3), ("dc", "<f2", 3), ("op", "u1"), ("pad", "u1", 3)])   # 16 bytes per Gaussian


def write_track(path: Path, frames, times, cameras, min_opacity, source):
    """Write the S4D3 track layout: header, static block (N x 16 bytes), then one 10 N byte block per frame:
      positions: u16 per axis, quantised in header.bbox; frame 0 as is, later frames as the difference from the previous
                 frame (mod 2^16); written axis by axis (x, y, z), each as its N low bytes then its N high bytes;
      rotations: object-space quaternion (wxyz) x 127 as i8; frame 0 as is, later frames as the difference (mod 2^8);
                 written component by component (w, x, y, z), N bytes each.
    Small differences make long runs of 0x00 / 0xFF bytes, which gzip compresses well.
    header.frame_xf[f] = object -> world rotation (wxyz) and scale of frame f."""
    F = len(frames)
    op = frames[0]["opacity"]
    keep = np.flatnonzero(op > min_opacity)
    n = len(keep)
    xyz = np.stack([fr["xyz"][keep] for fr in frames])                    # (F, n, 3) world
    lo, hi = xyz.min((0, 1)), xyz.max((0, 1))
    span = np.maximum(hi - lo, 1e-9)
    st = np.zeros(n, STATIC)
    st["ls"] = np.log(np.maximum(frames[0]["sobj"][keep], 1e-7))
    st["dc"] = frames[0]["base"][keep]
    st["op"] = np.round(np.clip(op[keep], 0, 1) * 255)
    blocks = [st.tobytes()]
    prev_p = prev_q = None
    for fr in frames:
        p = np.clip(np.round((fr["xyz"][keep] - lo) / span * 65535), 0, 65535).astype(np.int64)
        q = fr["qobj"][keep] / np.linalg.norm(fr["qobj"][keep], axis=1, keepdims=True)
        q = np.clip(np.round(np.where(q[:, :1] < 0, -q, q) * 127), -127, 127).astype(np.int64)
        dp = (p - (prev_p if prev_p is not None else 0)) & 0xFFFF
        dq = (q - (prev_q if prev_q is not None else 0)) & 0xFF
        prev_p, prev_q = p, q
        blocks.append(np.stack([dp & 0xFF, dp >> 8], 1).transpose(2, 1, 0).astype(np.uint8).tobytes())   # (axis, lo/hi, n)
        blocks.append(dq.T.astype(np.uint8).tobytes())                                                     # (component, n)
    xf = [[*matrix_to_quat(fr["Rw"]).tolist(), float(fr["ks"])] for fr in frames]
    # streaming: the player can show frame f once frame f + 1 has arrived (it interpolates between them)
    static_bytes, frame_bytes = n * STATIC.itemsize, n * 10
    header = {
        "format": "s4d/track", "count": int(n), "frames": F, "static_stride": STATIC.itemsize, "frame_stride": 10,
        "sh_degree": 0, "enc": {"pos": "u16 delta, byte planes", "quat": "i8 delta, planar", "color": "f16"},
        "fps": round((F - 1) / float(times[-1] - times[0]), 6) if F > 1 else 1.0,
        "times": [float(times[0]), float(times[-1])], "key_times": [round(float(t), 6) for t in times],
        "bbox": [lo.tolist(), hi.tolist()], "frame_xf": xf, "cameras": cameras,
        **framing(xyz[:, ::max(1, F * n // 1_000_000)].reshape(-1, 3), np.tile(op[keep][::max(1, F * n // 1_000_000)], F),
                  cameras), "source": source,
        "bytes": {"static": static_bytes, "frame": frame_bytes},
    }
    write_file(path, b"S4D3", header, blocks)
    return header, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clip", required=True, type=Path, help="4DAnything clip folder (with precompute/ and recon/)")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fps", type=float, required=True,
                    help="frame rate of the frames 4DAnything used (used when the clip has no selection.json)")
    ap.add_argument("--format", choices=["track", "records"], default="track")
    ap.add_argument("--min-opacity", type=float, default=0.02, help="drop Gaussians never more opaque than this")
    ap.add_argument("--max-records", type=int, default=2_000_000,
                    help="records format only: cap on records (Gaussians x frame intervals); keeps the most visible")
    a = ap.parse_args()
    frames, cameras, _ = load_clip(a.clip, object_space=a.format == "track")
    times = clip_times(a.clip, len(frames), a.fps)
    total = len(frames[0]["xyz"])
    src = {"pipeline": "4danything", "clip": a.clip.name, "gaussians_total": total}
    if a.format == "track":
        h, n = write_track(a.out, frames, times, cameras, a.min_opacity, {**src})
        h["source"]["gaussians_kept"] = n
    else:
        r, n, _ = build_records(frames, times, a.min_opacity, a.max_records)
        h = write_s4d(a.out, r, times, cameras, {**src, "gaussians_kept": n})
    print(json.dumps({"out": str(a.out), "format": a.format, "frames": len(frames), "fps": h["fps"], "gaussians": n,
                      "dropped": total - n, "mb": round(a.out.stat().st_size / 2**20, 2),
                      "radius": round(h["radius"], 3), "center": np.round(h["center"], 3).tolist()}, indent=1))


if __name__ == "__main__":
    main()
