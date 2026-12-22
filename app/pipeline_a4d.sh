#!/usr/bin/env bash
# Video -> 4DAnything (one object, one forward pass) -> web model. Runs inside the a4d container (cwd /opt/a4d).
#   [TRIM_IN=<s>] [TRIM_OUT=<s>] bash pipeline_a4d.sh <video> <run> <frames> [object name]
# <video> is relative to /app (data/source/...) or absolute. <frames> is the most frames 4DAnything sees: exactly that
# many (or every frame of a shorter clip) are picked, evenly spaced over the clip, or over [TRIM_IN, TRIM_OUT) seconds
# when set. They are extracted to <out>/input/, and their source times written to <out>/selection.json so the web model
# plays at the clip's real speed. [object name] picks the object by text (Grounding-DINO); empty = the most salient one.
# Re-running a run skips the steps that already finished.
set -euo pipefail
video="$1"; run="$2"; frames="$3"; prompt="${4:-}"
case "$video" in /*) ;; *) video="/app/$video" ;; esac
out="/app/data/4danything/$run"; web="/app/data/web/$run"
t0=$(date +%s)
stamp() { echo "[$(date +%H:%M:%S)] +$(( ($(date +%s) - t0) / 60 )) min: $*"; }
# The app reads this line to tell which stage failed (see diagnose() in server.mjs).
stage="Checking the video"
trap 'echo "FAILED during: $stage"' ERR

mkdir -p "$out"
if [ -f "$out/precompute/cameras.npz" ] && [ ! -f "$out/selection.json" ]; then
  # a run made before frames were picked exactly (every stride-th frame): keep its frames, play at source fps / stride
  rate=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$video")
  out_fps=$(python -c "import json; r = '$rate'.split('/'); s = json.load(open('$out/precompute/precompute.json'))['stride']; print(round(float(r[0]) / float(r[1] if len(r) > 1 else 1) / s, 6))")
  legacy=1
else
  legacy=0
fi
if [ "$legacy" = 0 ] && [ ! -f "$out/selection.json" ]; then
  n=$(ffprobe -v error -select_streams v:0 -count_frames -show_entries stream=nb_read_frames -of csv=p=0 "$video")
  rate=$(ffprobe -v error -select_streams v:0 -show_entries stream=avg_frame_rate -of csv=p=0 "$video")
  # frame indices, evenly spread over the (trimmed) clip, and their times
  python - "$n" "$rate" "$frames" "${TRIM_IN:-}" "${TRIM_OUT:-}" "$out/selection.json" <<'PY'
import json, sys
n, rate, want, tin, tout, dst = sys.argv[1:]
n, want = int(n or 0), int(want)
num, _, den = rate.partition("/")
fps = float(num) / float(den or 1) if float(den or 1) else 0.0
if fps <= 0:
    sys.exit("error: could not read the frame rate of the video")
i0 = min(n - 1, max(0, round(float(tin) * fps))) if tin else 0
i1 = min(n, max(i0 + 1, round(float(tout) * fps))) if tout else n      # exclusive
span = i1 - i0
if span < 8:
    sys.exit(f"error: the clip is too short for 4DAnything ({span} frames, at least 8)")
used = min(want, span)
idx = sorted({round(i0 + k * (span - 1) / (used - 1)) for k in range(used)})
json.dump({"source_frames": n, "source_fps": fps, "trim": [i0 / fps, i1 / fps], "indices": idx,
           "times": [round((i - idx[0]) / fps, 6) for i in idx]}, open(dst, "w"), indent=1)
print(f"clip: {n} frames at {fps:.3f} fps; using {len(idx)} of frames {i0}-{i1 - 1} "
      f"({(i1 - i0) / fps:.2f} s, one every {(span - 1) / max(1, len(idx) - 1):.2f} frames, {len(idx) / ((i1 - i0) / fps):.1f} per second)")
PY
fi
if [ "$legacy" = 0 ]; then
out_fps=$(python -c "import json; s = json.load(open('$out/selection.json')); print(round(len(s['times']) / (s['trim'][1] - s['trim'][0]), 6))")
if [ ! -f "$out/input/.done" ]; then
  rm -rf "$out/input"; mkdir -p "$out/input"
  sel=$(python -c "import json; print('+'.join(f'eq(n\\,{i})' for i in json.load(open('$out/selection.json'))['indices']))")
  ffmpeg -v error -i "$video" -vf "select='$sel'" -vsync 0 -start_number 0 "$out/input/%04d.png"
  got=$(ls "$out/input" | wc -l)
  want=$(python -c "import json; print(len(json.load(open('$out/selection.json'))['indices']))")
  if [ "$got" -ne "$want" ]; then echo "error: extracted $got frames, expected $want"; exit 2; fi
  touch "$out/input/.done"
fi
stamp "frames: $(ls "$out/input" | grep -c png) picked${prompt:+, object: $prompt}${TRIM_IN:+, from ${TRIM_IN} s}${TRIM_OUT:+ to ${TRIM_OUT} s}"
fi

if [ -f "$out/precompute/cameras.npz" ]; then
  stamp "SKIP precompute (masks, depth and cameras already computed)"
else
  stage="Finding the object"
  stamp "START precompute"
  args=(--input "$out/input" --out "$out")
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
