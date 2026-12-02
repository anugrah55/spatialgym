#!/usr/bin/env bash
set -eo pipefail
cd /root
apt-get update -qq && apt-get install -y -qq git curl >/dev/null
pip install -q --break-system-packages uv
uv venv -q -p 3.12 /root/venv
source /root/venv/bin/activate
uv pip install -q "trl[vllm]" peft datasets pillow numpy openai "huggingface_hub>=1.0" "openenv-core[core]>=0.3.0"
uv pip install -q flash-linear-attention || echo "WARN fla failed"
python -c "import torch,vllm,trl,transformers;print('torch',torch.__version__,'vllm',vllm.__version__,'trl',trl.__version__,'tf',transformers.__version__)"
python -c "import fla;print('fla',fla.__version__)" || true
echo SETUP_DONE
