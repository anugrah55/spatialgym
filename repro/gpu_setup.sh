#!/usr/bin/env bash
# Perception stack for SpatialClaw's GPU tool server (SAM3.1 + Depth-Anything-3), run from the repo root.
set -euo pipefail
echo "[gpu_setup] python deps"
pip install -q -e tools/third_party/sam3 >/dev/null
pip install -q "numpy<2" xformers imageio plyfile pillow_heif evo typer open3d >/dev/null
python -c "import torch;print('[gpu_setup] torch',torch.__version__,'cuda',torch.cuda.is_available(),torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "[gpu_setup] weights: DA3NESTED-GIANT-LARGE-1.1"
hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 >/dev/null
echo "[gpu_setup] weights: SAM3.1 (gated)"
mkdir -p tools/third_party/sam3/weights
if hf download facebook/sam3.1 --include "*.pt" "*.txt.gz" --local-dir tools/third_party/sam3/weights >/dev/null 2>&1; then
  ln -sf ../sam3/assets/bpe_simple_vocab_16e6.txt.gz tools/third_party/sam3/weights/bpe_simple_vocab_16e6.txt.gz
  echo "[gpu_setup] SAM3.1 OK"
elif [ "${REQUIRE_SAM3:-1}" = 1 ]; then
  echo "[gpu_setup] ERROR: no access to facebook/sam3.1 (gated). Request access on the model page."; exit 4
else
  echo "[gpu_setup] WARNING: SAM3.1 unavailable; continuing without it (dry run only)"
fi
