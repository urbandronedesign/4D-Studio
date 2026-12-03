#!/usr/bin/env bash
# Video -> 4DAnything (one object, one forward pass) -> web model. Runs inside the a4d container (cwd /opt/a4d).
#   bash pipeline_a4d.sh <video> <run> <frames> [object name]
# <video> is relative to /app (data/source/...) or absolute. <frames> is the most frames 4DAnything sees: they are
# spread evenly over the whole clip. [object name] picks the object by text (Grounding-DINO); empty = the most
# salient one. Re-running a run skips the steps that already finished.
set -euo pipefail
video="$1"; run="$2"; frames="$3"; prompt="${4:-}"
case "$video" in /*) ;; *) video="/app/$video" ;; esac
out="/app/data/4danything/$run"; web="/app/data/web/$run"
t0=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S)] +$(( ($(date +%s) - t0) / 60 )) min: $*"; }
# The app reads this line to tell which stage failed (see diagnose() in server.mjs).
stage="Checking the video"
trap 'echo "FAILED during: $stage"' ERR

n=$(ffprobe -v error -select_streams v:0 -count_packets -show_entries stream=nb_read_packets -of csv=p=0 "$video")
rate=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$video")
fps=$(awk -F/ '{ if ($2 > 0) printf "%.6f", $1 / $2; else print 0 }' <<< "$rate")
if [ "${n:-0}" -lt 8 ]; then echo "error: the clip is too short for 4DAnything (${n:-0} frames, at least 8)"; exit 2; fi
stride=$(( (n + frames - 1) / frames ))
used=$(( (n + stride - 1) / stride ))
out_fps=$(awk "BEGIN { printf \"%.6f\", $fps / $stride }")
stamp "clip: $n frames at $fps fps -> $used frames, every ${stride}th ($out_fps fps)${prompt:+, object: $prompt}"

if [ -f "$out/precompute/cameras.npz" ]; then
  stamp "SKIP precompute (masks, depth and cameras already computed)"
else
  stage="Finding the object"
  stamp "START precompute"
  args=(--input "$video" --out "$out" --stride "$stride" --num-frames "$frames")
  if [ -n "$prompt" ]; then args+=(--prompt "$prompt"); fi
  python inference/precompute.py "${args[@]}"
  stamp "DONE precompute"
fi

if [ -f "$out/recon/meta.json" ]; then
  stamp "SKIP 4danything (already reconstructed)"
else
  stage="Reconstructing in 4D"
  stamp "START 4danything"
  python inference/infer.py --out "$out"
  stamp "DONE 4danything"
fi

stage="Packaging for the web"
stamp "START web export"
mkdir -p "$web"
python /app/web/export_a4d.py --clip "$out" --out "$web/model_sh0.s4d" --fps "$out_fps"
PYTHONPATH=/opt/a4d python /app/appsrc/poster_a4d.py "$out" "$web" || echo "poster failed (not fatal)"
stamp "DONE web export"
