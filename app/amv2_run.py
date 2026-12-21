"""Run ActionMeshV2 on a folder of RGBA frames (the subject cut out by amv2_mask.py), as its inference/video_to_4d.py
does, with one change for Video -> 4D: the mesh is generated from a tight crop of the first frame.

ActionMeshV2 crops every frame with one box, the one that holds the subject over the whole clip, and gives the first
of these crops to TripoSG. A subject that moves across the picture is then small in the image its mesh is made from,
and the mesh is soft. Here the first frame is cropped to the subject alone for TripoSG; the mesh it gives is then
animated as a given asset (it is in the same pose and seen from the same side, which is all ActionMeshV2 asks).
Usage (in the amv2 container, cwd /opt/amv2):
    python amv2_run.py --input <frames> --output <folder> --fps 24 --weights <dir> --dinov2 <dir> --triposg <dir>
                       [--asset mesh.glb] [--first_frame tight|shared] [--low_vram] [--seed 42]
"""
import argparse
import logging
import os

from actionmeshv2.pipeline import ActionMeshV2, ActionMeshV2Config
from actionmeshv2.video import load_frames, preprocess_frames

logger = logging.getLogger("actionmeshv2")


def keep_alpha(frame):
    """The frames already carry the subject's mask (amv2_mask.py): no background removal model is loaded."""
    return frame


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--asset")
    ap.add_argument("--fps", type=float, required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--dinov2", required=True)
    ap.add_argument("--triposg", required=True)
    ap.add_argument("--triposplat", help="TripoSplat weights (Gaussians only)")
    ap.add_argument("--representation", choices=("mesh", "gaussians"), default="mesh")
    ap.add_argument("--first_frame", choices=("tight", "shared"), default="tight")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--low_vram", action="store_true")
    a = ap.parse_args()
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    full = load_frames(a.input)
    if len(full) < ActionMeshV2Config.window_size:
        raise ValueError(f"at least {ActionMeshV2Config.window_size} frames are needed, got {len(full)}")
    frames = preprocess_frames(full, keep_alpha)                 # squares, one box for the whole clip

    amv2 = ActionMeshV2.from_pretrained(a.weights, representation=a.representation, dinov2=a.dinov2, triposg=a.triposg,
                                        triposplat=a.triposplat or "VAST-AI/TripoSplat", seed=a.seed, low_vram=a.low_vram)
    amv2.load_models(generate=a.asset is None)
    asset = a.asset
    if a.representation == "gaussians":
        # TripoSplat crops the first frame by its mask itself; the result is one PLY of Gaussians per frame
        animation = amv2.animate(frames, asset)
        animation.save(a.output)
        logger.info(f"Saved to {os.path.abspath(a.output)}")
        return
    if asset is None and a.first_frame == "tight":
        (first,) = preprocess_frames(full[:1], keep_alpha)       # the first frame, cropped to the subject alone
        shared = frames[0].getchannel("A").getbbox()
        share = max(shared[2] - shared[0], shared[3] - shared[1]) / frames[0].width if shared else 1.0
        logger.info(f"First frame for the mesh: tight crop, {first.width} px (the subject fills "
                    f"{round(100 * share)} % of the shared crop, {frames[0].width} px)")
        with amv2._stage("Reference generated from the first frame"):
            asset = amv2.representation.generate(first, a.seed).mesh
    animation = amv2.animate(frames, asset)
    animation.save(a.output, fps=a.fps)
    logger.info(f"Saved to {os.path.abspath(a.output)}")


if __name__ == "__main__":
    main()
