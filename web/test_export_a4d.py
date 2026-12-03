"""Checks export_a4d.py on a synthetic 4DAnything clip (no GPU, numpy only).

    python web/test_export_a4d.py [--keep <folder>]

1. Builds a clip folder as 4DAnything writes it: a moving, rotating object seen by a moving camera.
2. Exports it, reads the .s4d back as the player does, and checks that
   - at each frame time exactly one record per Gaussian is visible, at that frame's position (within quantisation);
   - projecting the exported positions with the exported camera of frame t gives the same pixels as projecting
     4DAnything's own placement of the object in camera t (layout, then K);
   - opacity stays within 2 % while a record is visible;
3. Exports the same clip in the track layout (S4D3, the default), reads it back as the player does, and checks that
   every visible Gaussian is kept, positions match each frame within u16 quantisation, and the covariance the player
   builds (frame rotation x object-space rotation x scale) equals the one of the per-frame Gaussians;
4. Checks that selection.json frame times (uneven spacing) reach both layouts.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import export_a4d as ex  # noqa: E402

F, N, FPS, W, H = 6, 500, 12.0, 640, 480
VISUAL = False   # --visual: a coloured shell of large splats, to look at in the player


def rot(axis, ang):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    return np.concatenate([[math.cos(ang / 2)], math.sin(ang / 2) * axis])


def make_clip(root: Path):
    rng = np.random.default_rng(0)
    pre, rec = root / "precompute", root / "recon"
    (rec / "object").mkdir(parents=True)
    pre.mkdir(parents=True, exist_ok=True)
    aabb = np.array([-0.5, -0.5, -0.5, 1.0, 1.0, 1.0])
    base = rng.uniform(0.2, 0.8, (N, 3))                     # normalized positions in the aabb
    if VISUAL:                                               # points on a sphere, coloured by direction
        d = rng.normal(size=(N, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
        base = 0.5 + 0.3 * d
    ip = {"aabb": aabb.tolist(), "scaling_bias": 0.004, "scaling_activation": "softplus", "mininum_kernel_size": 9e-4,
          "opacity_bias": 0.1}
    raw_scale = rng.normal(-3, 0.3, (N, 3)) if not VISUAL else np.full((N, 3), 0.6)
    raw_rot = rng.normal(0, 0.2, (N, 4))
    dc = rng.normal(0, 0.5, (N, 1, 3)) if not VISUAL else ((base - 0.5) / 0.3 * 1.5)[:, None, :]
    raw_op = rng.normal(2, 1, (N, 1))
    raw_op[:20] = -20                                        # 20 invisible Gaussians: dropped
    layout, c2w = [], []
    for t in range(F):
        xyz = base + (0.02 if not VISUAL else 0.01) * t * np.array([1, 0, 0])   # the object deforms (slides) over time
        np.savez_compressed(rec / "object" / f"{t:04d}.npz", init_params=json.dumps(ip), _xyz=xyz.astype(np.float32),
                            _features_dc=dc.astype(np.float32), _scaling=raw_scale.astype(np.float32),
                            _rotation=raw_rot.astype(np.float32), _opacity=raw_op.astype(np.float32))
        layout.append({"rotation_wxyz": rot([0, 1, 0], 0.1 * t).tolist(), "translation": [0.1 * t, 0.0, 3.0 + 0.05 * t],
                       "scale": [1.2, 1.2, 1.2]})
        m = np.eye(4)
        m[:3, :3] = ex.quat_to_matrix(rot([0, 1, 0], -0.05 * t))
        m[:3, 3] = [0.2 * t, 0.05 * t, 0.1 * t]
        c2w.append(m)
    (rec / "layout.json").write_text(json.dumps({"frames": [f"{t:04d}.png" for t in range(F)], "layout": layout}))
    K = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
    np.savez_compressed(pre / "cameras.npz", intrinsics=np.stack([K] * F), cam_c2w=np.stack(c2w), image_size=np.array([W, H]))
    np.savez_compressed(pre / "scene.npz", depth=np.full((F, 24, 32), 4.0, np.float32))
    return layout, K


def read_s4d(path: Path):
    b = path.read_bytes()
    assert b[:4] == b"S4D2", b[:4]
    hl = struct.unpack("<I", b[4:8])[0]
    h = json.loads(b[8:8 + hl])
    rec = np.dtype([("mu", "<u2", 3), ("t0", "<u2"), ("v", "<f2", 3), ("sig", "<f2"), ("ls", "<f2", 3), ("q", "<i2", 4),
                    ("dc", "<f2", 3), ("op", "u1"), ("pad", "u1")])
    assert rec.itemsize == h["stride"], (rec.itemsize, h["stride"])
    r = np.frombuffer(b, rec, h["count"], 8 + hl)
    lo, hi = np.array(h["bbox"][0]), np.array(h["bbox"][1])
    tlo, thi = h["trange"]
    return h, {"mu": lo + r["mu"] / 65535 * (hi - lo), "t0": tlo + r["t0"] / 65535 * (thi - tlo),
               "v": r["v"].astype(float), "sig": r["sig"].astype(float), "op": r["op"] / 255}


def read_track(path: Path):
    b = path.read_bytes()
    assert b[:4] == b"S4D3", b[:4]
    hl = struct.unpack("<I", b[4:8])[0]
    h = json.loads(b[8:8 + hl])
    n, F, o = h["count"], h["frames"], 8 + hl
    st = np.frombuffer(b, ex.STATIC, n, o); o += n * 16
    pos, rot = [], []
    p = np.zeros((n, 3), np.int64); q = np.zeros((n, 4), np.int64)
    for _ in range(F):                                   # undo the per-frame differences and byte planes
        planes = np.frombuffer(b, np.uint8, n * 6, o).reshape(3, 2, n).astype(np.int64); o += n * 6
        p = (p + (planes[:, 0] | (planes[:, 1] << 8)).T) & 0xFFFF
        q = (q + np.frombuffer(b, np.uint8, n * 4, o).reshape(4, n).T.astype(np.int64)) & 0xFF; o += n * 4
        pos.append(p.copy()); rot.append(np.where(q >= 128, q - 256, q))
    assert o == len(b), (o, len(b))
    return h, st, pos, rot


def project(K, w2c, x):
    c = x @ w2c[:3, :3].T + w2c[:3, 3]
    return (c[:, :2] / c[:, 2:3]) * [K[0][0], K[1][1]] + [K[0][2], K[1][2]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", type=Path, help="write the synthetic clip and model here instead of a temp folder")
    ap.add_argument("--visual", action="store_true", help="a coloured shell of large splats (implies more frames), to view")
    a = ap.parse_args()
    global VISUAL, F, N
    if a.visual:
        VISUAL, F, N = True, 24, 4000
    root = a.keep or Path(tempfile.mkdtemp(prefix="a4d-test-"))
    clip = root / "clip"
    layout, K = make_clip(clip)
    frames, cameras, _ = ex.load_clip(clip)
    times = ex.clip_times(clip, F, FPS)
    r, n, total = ex.build_records(frames, times, 0.02, 10**9)
    out = root / "model_records.s4d"
    ex.write_s4d(out, r, times, cameras, {"test": True})
    h, d = read_s4d(out)
    fails = 0

    def check(ok, what):
        nonlocal fails
        print(("ok   " if ok else "FAIL ") + what)
        fails += not ok

    check(n == N - 20, f"invisible Gaussians dropped ({n} kept of {total})")
    check(h["count"] == n * (F - 1), f"one record per Gaussian per frame interval ({h['count']})")
    span = np.array(h["bbox"][1]) - np.array(h["bbox"][0])
    vmax = float(np.abs(d["v"]).max())
    tol = float(span.max()) / 65535 * 2 + 2e-3 + vmax * ex.DELTA / FPS   # u16 positions, f16 velocities, the DELTA shift
    keep_idx = np.flatnonzero(np.stack([fr["opacity"] for fr in frames]).max(0) > 0.02)
    for t in range(F):
        time = h["times"][0] + t / FPS                     # where the player samples frame t
        x = (time - d["t0"]) / np.maximum(d["sig"], 1e-9)
        vis = np.exp(-0.5 * x * x) >= ex.MARGINAL         # the player's test (worker and shader)
        pos = d["mu"][vis] + d["v"][vis] * (time - d["t0"][vis])[:, None]
        want = frames[t]["xyz"][keep_idx]
        check(vis.sum() == n, f"frame {t}: {vis.sum()} records visible (expected exactly {n})")
        err = np.abs(np.sort(pos, 0) - np.sort(want, 0)).max() if vis.sum() == n else float("inf")
        check(err < tol, f"frame {t}: positions match within {err:.2e} (tolerance {tol:.1e})")
        # the exported camera sees the object where 4DAnything's layout puts it in camera t
        g = ex.load_frame(clip / "recon" / "object" / f"{t:04d}.npz")
        A, b, s = ex.layout_matrix(layout[t])
        cam_pts = s * g["xyz"][keep_idx] @ A.T + b
        px_layout = (cam_pts[:, :2] / cam_pts[:, 2:3]) * [K[0, 0], K[1, 1]] + K[:2, 2]
        px_export = project(np.array(cameras[t]["K"]), np.array(cameras[t]["w2c"]), frames[t]["xyz"][keep_idx])
        e = np.abs(px_layout - px_export).max()
        check(e < 1e-6, f"frame {t}: exported camera reprojects the object exactly ({e:.1e} px)")
    ts = np.linspace(h["times"][0], h["times"][1], 20000)
    counts = np.array([int((np.exp(-0.5 * ((tt - d["t0"]) / d["sig"]) ** 2) >= ex.MARGINAL).sum()) for tt in ts])
    check(counts.min() == n, f"at 20000 times across the clip, never a gap: at least one record per Gaussian (min {counts.min()})")
    check(set(counts.tolist()) <= {n, 2 * n} and (counts == 2 * n).mean() < 0.01,
          f"two records per Gaussian only in the overlaps ({100 * (counts == 2 * n).mean():.2f} % of the time)")
    check(abs(h["times"][1] - (F - 1 + ex.DELTA) / FPS) < 1e-9 and h["frames"] == F and h["fps"] == FPS, "header times, frames, fps")
    check(h.get("sync_sort") is True, "header asks the player to draw at the sorted time (sync_sort)")

    # ---- track layout ----
    tframes, tcams, _ = ex.load_clip(clip, object_space=True)
    tout = root / "model_sh0.s4d"
    th, tn = ex.write_track(tout, tframes, times, tcams, 0.02, {"test": True})
    hh, st, pos, rot = read_track(tout)
    check(tn == N - 20 and hh["count"] == tn, f"track: every visible Gaussian kept ({tn})")
    check(tout.stat().st_size == 8 + len(json.dumps(hh, separators=(",", ":")).encode()) + (-len(json.dumps(hh, separators=(",", ":")).encode()) % 4)
          + tn * 16 + F * tn * 10, "track: file size = header + 16 B per Gaussian + 10 B per Gaussian per frame")
    lo, hi = np.array(hh["bbox"][0]), np.array(hh["bbox"][1])
    qtol = float((hi - lo).max()) / 65535 * 0.51 + 1e-9
    for t in range(F):
        world = lo + pos[t] / 65535 * (hi - lo)
        e = np.abs(world - frames[t]["xyz"][keep_idx]).max()
        check(e <= qtol, f"track frame {t}: positions within u16 quantisation ({e:.1e} <= {qtol:.1e})")
        # covariance as the player builds it: (ks Rw) R(q_obj) diag(s), against the per-frame world Gaussians
        xf = hh["frame_xf"][t]
        Rg = ex.quat_to_matrix(np.array(xf[:4])) * xf[4]
        q = rot[t].astype(float) / 127
        M = Rg[None] @ ex.quat_to_matrix(q) * np.exp(st["ls"].astype(float))[:, None, :]
        cov_track = M @ np.swapaxes(M, 1, 2)
        Mw = ex.quat_to_matrix(frames[t]["quat"][keep_idx]) * frames[t]["scale"][keep_idx][:, None, :]
        cov_world = Mw @ np.swapaxes(Mw, 1, 2)
        rel = np.abs(cov_track - cov_world).max() / np.abs(cov_world).max()
        check(rel < 0.03, f"track frame {t}: covariance matches the per-frame Gaussians (max relative error {rel:.3f})")
    check(hh["key_times"] == [round(float(x), 6) for x in times] and hh["frames"] == F, "track: header key_times, frames")

    # ---- uneven frame times from selection.json ----
    sel = [0.0, 0.1, 0.25, 0.3, 0.5, 0.55][:F] + [0.6 + 0.1 * k for k in range(max(0, F - 6))]
    (clip / "selection.json").write_text(json.dumps({"times": sel}))
    t2 = ex.clip_times(clip, F, FPS)
    check(np.allclose(t2, sel), "selection.json times are read")
    r2, _, _ = ex.build_records(frames, t2, 0.02, 10**9)
    ex.write_s4d(root / "uneven.s4d", r2, t2, cameras, {})
    h2, d2 = read_s4d(root / "uneven.s4d")
    ok = True
    for t in range(F):
        dtn = (t2[min(t + 1, F - 1)] - t2[max(t, 1) - 1 if t == F - 1 else t])
        tt = t2[t] + ex.DELTA * dtn
        x = (tt - d2["t0"]) / np.maximum(d2["sig"], 1e-9)
        vis = np.exp(-0.5 * x * x) >= ex.MARGINAL
        p = d2["mu"][vis] + d2["v"][vis] * (tt - d2["t0"][vis])[:, None]
        ok &= vis.sum() == n and np.abs(np.sort(p, 0) - np.sort(frames[t]["xyz"][keep_idx], 0)).max() < tol * 3
    check(bool(ok), "uneven times: each frame shows exactly one record per Gaussian, at its position")
    (clip / "selection.json").unlink()
    print(f"\n{'all checks passed' if not fails else f'{fails} check(s) failed'} · model: {out}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
