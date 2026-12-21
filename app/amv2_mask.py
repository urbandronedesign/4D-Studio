"""Cut the subject out of every frame, for ActionMeshV2: RGB frames in, RGBA frames out (alpha = the subject).

ActionMeshV2 crops the subject by the frames' alpha. Without one it falls back on RMBG-1.4, which its README says only
handles flat backgrounds; BiRefNet (MIT), which 4D Studio's other pipelines already use, does real footage.
The mask is binary, without specks, because ActionMeshV2 takes the bounding box of every non-zero alpha value.
Usage (in the amv2 container): python amv2_mask.py <frames folder> <out folder> [--model ZhengPeng7/BiRefNet]
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModelForImageSegmentation

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SIZE = 1024


def clean(mask: np.ndarray) -> np.ndarray:
    """The mask (H, W bool) without connected parts smaller than 2 % of its largest one."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA].copy()
    areas[0] = 0                                    # the background
    return (areas >= 0.02 * areas.max())[labels] & mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--model", default="ZhengPeng7/BiRefNet")
    ap.add_argument("--batch", type=int, default=4)
    a = ap.parse_args()
    files = sorted(p for p in a.src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    if not files:
        sys.exit(f"error: no frames in {a.src}")
    a.dst.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageSegmentation.from_pretrained(a.model, trust_remote_code=True).to(device).eval()
    if device == "cuda":
        model.half()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    print(f"[masks] BiRefNet on {device}, {len(files)} frames", flush=True)
    for start in range(0, len(files), a.batch):
        group = files[start:start + a.batch]
        images = [np.asarray(Image.open(p).convert("RGB")) for p in group]
        x = torch.stack([torch.from_numpy(im) for im in images]).to(device).permute(0, 3, 1, 2).float() / 255
        h, w = x.shape[-2:]
        x = (F.interpolate(x, size=(SIZE, SIZE), mode="bilinear", align_corners=False) - mean) / std
        with torch.no_grad():
            pred = model(x.half() if device == "cuda" else x)[-1].sigmoid().float()
        pred = F.interpolate(pred, size=(h, w), mode="bilinear", align_corners=False)[:, 0].cpu().numpy()
        for p, im, m in zip(group, images, pred):
            mask = clean(m > 0.5)
            share = mask.mean()
            if share < 0.002:
                sys.exit(f"error: no subject found in frame {p.name} (use a clip where one subject stands out clearly)")
            if share > 0.98:
                sys.exit(f"error: the mask covers the whole of frame {p.name}: the subject must stand out from its background")
            rgba = np.dstack([im, mask.astype(np.uint8) * 255])
            Image.fromarray(rgba, "RGBA").save(a.dst / (p.stem + ".png"), compress_level=3)
        print(f"[masks] {min(start + a.batch, len(files))}/{len(files)}", flush=True)
    print("[masks] done", flush=True)


if __name__ == "__main__":
    main()
