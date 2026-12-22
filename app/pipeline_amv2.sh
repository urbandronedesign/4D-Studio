#!/usr/bin/env bash
# Video -> ActionMeshV2 (one subject, an animated mesh) -> animated.glb. Runs inside the amv2 container (cwd /opt/amv2).
#   [TRIM_IN=<s>] [TRIM_OUT=<s>] bash pipeline_amv2.sh <video> <run> <stride> <max frames> [asset]
# <video> is relative to /app (data/source/...) or absolute. Every <stride>-th frame of the clip, or of
# [TRIM_IN, TRIM_OUT) seconds when set, is used, up to <max frames>; ActionMeshV2 needs at least 16. The frames are
# extracted to <out>/input/, masked with BiRefNet into <out>/frames/ (RGBA), and the mesh plays at the clip's frame
# rate divided by <stride>. [asset] is a mesh (GLB or OBJ, relative to /app or absolute) posed as the first frame
# used, Y up: it is animated instead of a mesh generated from that frame, and keeps its topology, UVs and textures.
# Re-running a run skips the steps that already finished.
set -euo pipefail
video="$1"; run="$2"; stride="$3"; max_frames="$4"; asset="${5:-}"
# 6th argument: mesh (animated.glb, the default) or gaussians (coloured 3D Gaussians, one PLY per frame, played as a
# sequence; no asset of your own in this mode)
rep="${6:-mesh}"
if [ "$rep" = gaussians ]; then asset=""; fi
case "$video" in /*) ;; *) video="/app/$video" ;; esac
if [ -n "$asset" ]; then case "$asset" in /*) ;; *) asset="/app/$asset" ;; esac; fi
out="/app/data/actionmeshv2/$run"; web="/app/data/web/$run"
t0=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S)] +$(( ($(date +%s) - t0) / 60 )) min: $*"; }
# The app reads this line to tell which stage failed (see diagnose() in server.mjs).
stage="Checking the video"
trap 'echo "FAILED during: $stage"' ERR

mkdir -p "$out"
if [ ! -f "$out/selection.json" ]; then
  n=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$video")
  rate=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$video")
  python - "$n" "$rate" "$stride" "$max_frames" "${TRIM_IN:-}" "${TRIM_OUT:-}" "$out/selection.json" <<'PY'
import json, sys
n, rate, stride, most, tin, tout, dst = sys.argv[1:]
n, stride, most = int(n or 0), max(1, int(stride)), int(most)
num, _, den = rate.partition("/")
fps = float(num) / float(den or 1) if float(den or 1) else 0.0
if fps <= 0:
    sys.exit("error: could not read the frame rate of the video")
i0 = min(n - 1, max(0, round(float(tin) * fps))) if tin else 0
i1 = min(n, max(i0 + 1, round(float(tout) * fps))) if tout else n      # exclusive
idx = list(range(i0, i1, stride))[:most]
if len(idx) < 16:
    sys.exit(f"error: the clip is too short for ActionMeshV2 ({len(idx)} frames, at least 16)")
json.dump({"source_frames": n, "source_fps": fps, "trim": [i0 / fps, i1 / fps], "stride": stride, "first": i0,
           "count": len(idx), "fps": fps / stride}, open(dst, "w"), indent=1)
cut = "" if i0 + len(idx) * stride >= i1 else f" (the first {len(idx)}: the rest is left out)"
print(f"clip: {n} frames at {fps:.3f} fps; using {len(idx)} frames from {i0}, one every {stride}{cut}, "
      f"played at {fps / stride:.3f} fps")
PY
fi
sel() { python -c "import json; print(json.load(open('$out/selection.json'))['$1'])"; }
out_fps=$(sel fps); first=$(sel first); count=$(sel count); stride=$(sel stride)

stage="Extracting the frames"
if [ ! -f "$out/input/.done" ]; then
  rm -rf "$out/input"; mkdir -p "$out/input"
  last=$(( first + (count - 1) * stride ))
  # the long side is brought down to 1280 px: the subject is cropped and resized by the models anyway
  ffmpeg -v error -i "$video" \
    -vf "select='between(n\,$first\,$last)*not(mod(n-$first\,$stride))',scale='if(gt(iw\,ih)\,min(1280\,iw)\,-2)':'if(gt(iw\,ih)\,-2\,min(1280\,ih))'" \
    -vsync 0 -start_number 0 "$out/input/%04d.png"
  got=$(ls "$out/input" | wc -l)
  if [ "$got" -ne "$count" ]; then echo "error: extracted $got frames, expected $count"; exit 2; fi
  touch "$out/input/.done"
fi
stamp "frames: $count picked${TRIM_IN:+, from ${TRIM_IN} s}${TRIM_OUT:+ to ${TRIM_OUT} s}${asset:+, asset: $(basename "$asset")}"

if [ -f "$out/frames/.done" ]; then
  stamp "SKIP masks (the subject is already cut out)"
else
  stage="Masking the subject"
  stamp "START masks"
  python /app/appsrc/amv2_mask.py "$out/input" "$out/frames"
  touch "$out/frames/.done"
  stamp "DONE masks"
fi

if [ "$rep" = gaussians ]; then done_file="$out/result/gaussians/.done"; else done_file="$out/result/animated.glb"; fi
if [ -f "$done_file" ]; then
  stamp "SKIP actionmeshv2 (already animated)"
else
  stage="Animating the mesh"
  stamp "START actionmeshv2"
  # The weights are memory-mapped when loaded, which is very slow on the models folder (a Windows folder seen from
  # the container): 5.6 min of a 6.5 min job, measured. They are copied once to /cache, a volume on Docker's own disk
  # (about 19 GB, 1.5 min), and read from there. The copy is redone when the weights were downloaded again since.
  weights=/app/models
  if [ -d /cache ] && [ -w /cache ]; then
    dirs=(facebook/ActionMeshV2 facebook/dinov2-large)
    if [ "$rep" = gaussians ]; then dirs+=(VAST-AI/TripoSplat); else dirs+=(VAST-AI/TripoSG); fi
    for d in "${dirs[@]}"; do
      if [ ! -f "/cache/$d/.copied" ] || [ /app/models/.mesh-ready -nt "/cache/$d/.copied" ]; then
        stamp "copying $d to the weights cache"
        rm -rf "/cache/$d"; mkdir -p "/cache/$d"
        cp -r "/app/models/$d/." "/cache/$d/" && touch "/cache/$d/.copied"
      fi
    done
    weights=/cache
  fi
  # folders, not repository names: nothing is looked up or downloaded during a job
  args=(--input "$out/frames" --output "$out/result.tmp" --fps "$out_fps" --weights "$weights/facebook/ActionMeshV2"
        --dinov2 "$weights/facebook/dinov2-large" --triposg "$weights/VAST-AI/TripoSG"
        --triposplat "$weights/VAST-AI/TripoSplat" --representation "$rep")
  if [ -n "$asset" ]; then args+=(--asset "$asset"); fi
  # on a small GPU, keep each model on the GPU only while it is used (same result, slower)
  gpu_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo 0)
  if [ "${AMV2_LOW_VRAM:-}" = 1 ] || { [ "${gpu_mb:-0}" -gt 0 ] && [ "$gpu_mb" -lt 20000 ]; }; then args+=(--low_vram); fi
  rm -rf "$out/result.tmp"
  # amv2_run.py is inference/video_to_4d.py with the mesh generated from a tight crop of the first frame
  python /app/appsrc/amv2_run.py "${args[@]}"
  rm -rf "$out/result"; mv "$out/result.tmp" "$out/result"
  if [ "$rep" = gaussians ]; then touch "$out/result/gaussians/.done"; fi
  stamp "DONE actionmeshv2"
fi

stage="Packaging for the web"
stamp "START web export"
mkdir -p "$web"
if [ "$rep" = gaussians ]; then
  # the frames, then frames.json last: the app takes the capture as finished when it sees that file
  python /app/appsrc/amv2_export_gs.py "$out" "$web"
else
  python /app/appsrc/poster_amv2.py "$out" "$web" || echo "poster failed (not fatal)"
  cp "$out/result/animated.glb" "$web/animated.glb.tmp" && mv "$web/animated.glb.tmp" "$web/animated.glb"
fi
stamp "DONE web export"
