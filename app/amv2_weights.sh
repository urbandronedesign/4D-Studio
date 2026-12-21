#!/usr/bin/env bash
# Download everything the ActionMeshV2 mesh pipeline needs into the models volume (about 20 GB), so no job downloads
# in the middle of a run. Runs inside the amv2 container (cwd /opt/amv2):
#   bash /app/appsrc/amv2_weights.sh
# None of these repositories is gated: no Hugging Face token is needed.
set -eo pipefail
cd /opt/amv2
# The same calls, with the same file patterns, as ActionMeshV2.from_pretrained(representation="mesh", local_dir=...):
# they land in /app/models/<repository>, where the pipeline looks for them.
python - <<'PY'
from actionmeshv2.models.layers import fetch_weights

local = "/app/models"
fetch_weights("facebook/ActionMeshV2", local, ["config.json", "LICENSE.txt", "motion_diffusion_model/*", "mesh/*"])
fetch_weights("facebook/dinov2-large", local, ["*.json", "*.safetensors"])
fetch_weights("VAST-AI/TripoSG", local)
# the Gaussian output (ActionMeshV2 · Gaussians): its decoupler and coupler, and TripoSplat (8.5 GB more)
fetch_weights("facebook/ActionMeshV2", local, ["gaussians/*"])
fetch_weights("VAST-AI/TripoSplat", local)
PY
# BiRefNet, for the subject masks (app/amv2_mask.py); it goes to the Hugging Face cache on the same volume
python -c "from transformers import AutoModelForImageSegmentation as M; M.from_pretrained('ZhengPeng7/BiRefNet', trust_remote_code=True)"
# the markers the app looks for; newer than the weights cache's own, so the next job copies the weights again
touch /app/models/.mesh-ready /app/models/.gaussians-ready
echo "ActionMeshV2 weights: ready"
