#!/usr/bin/env bash
# Download everything 4DAnything needs into the models volume, so no job downloads in the middle of a run.
# Runs inside the a4d container (cwd /opt/a4d), after `hf auth login` or with HF_TOKEN set:
#   bash /app/appsrc/a4d_weights.sh
# Two repositories are gated: accept their terms on huggingface.co first, with the account of the token:
#   facebook/sam-3d-objects, facebook/VGGT-Omega
set -eo pipefail
cd /opt/a4d
mkdir -p /app/models/checkpoints

# SAM 3D Objects (gated), as scripts/download_checkpoints.sh does
if [ ! -f checkpoints/sam3d/pipeline.yaml ]; then
  hf download facebook/sam-3d-objects --repo-type model --local-dir checkpoints/sam3d_download
  mv checkpoints/sam3d_download/checkpoints checkpoints/sam3d && rm -rf checkpoints/sam3d_download
fi
# The object-scale workspace is the same weights with scene scale off. Upstream hard-links the files and copies them
# when that fails (13 GB more on a Windows folder); a relative symbolic link is tried before the copy.
if [ ! -f checkpoints/sam3d_objscale/pipeline.yaml ]; then
  mkdir -p checkpoints/sam3d_objscale
  for f in checkpoints/sam3d/*; do
    b=$(basename "$f"); [ "$b" = pipeline.yaml ] && continue
    ln -f "$f" "checkpoints/sam3d_objscale/$b" 2>/dev/null || ln -sf "../sam3d/$b" "checkpoints/sam3d_objscale/$b" 2>/dev/null \
      || cp "$f" "checkpoints/sam3d_objscale/$b"
  done
  sed 's/use_scene_scale: true/use_scene_scale: false/' checkpoints/sam3d/pipeline.yaml > checkpoints/sam3d_objscale/pipeline.yaml
  grep -q "use_scene_scale: false" checkpoints/sam3d_objscale/pipeline.yaml
fi
# 4DAnything's own weights, checked against upstream's SHA-256 (its script skips what is already there)
bash scripts/download_checkpoints.sh

# Models the precompute step would otherwise fetch on first use
hf download facebook/VGGT-Omega vggt_omega_1b_512.pt
hf download facebook/sam2.1-hiera-large
hf download IDEA-Research/grounding-dino-base
python -c "from rembg import new_session; new_session('birefnet-general')"
echo "4DAnything weights: ready"
