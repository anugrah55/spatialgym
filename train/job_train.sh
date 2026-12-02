#!/usr/bin/env bash
# GRPO training job (HF Jobs). Pulls SpatialGym code from $ART_REPO, trains, uploads outputs.
set -euo pipefail
WORK=${WORK:-/work}   # any writable dir works (Lor / plain GPU box: e.g. $HOME/sg)
export SPATIALGYM_MAX_STEPS=${SPATIALGYM_MAX_STEPS:-8}
ART_REPO=${ART_REPO:-anugrah55/spatialgym-runs}
RUN_ID=${RUN_ID:-grpo-$(date -u +%Y%m%dT%H%M%S)}
log(){ echo "[train $(date -u +%H:%M:%S)] $*"; }
log "deps"
pip install -q -U "huggingface_hub>=1.0" >/dev/null
pip install -q "trl[vllm]" peft datasets trackio pillow "numpy" "openenv-core[core]>=0.3.0" >/dev/null 2>&1 || pip install "trl[vllm]" peft datasets trackio pillow numpy
pip install -q flash-linear-attention causal-conv1d --no-build-isolation >/dev/null 2>&1 || pip install -q flash-linear-attention >/dev/null 2>&1 || echo "[train] WARNING: fla kernels not installed"
python -c "import fla; print('[train] fla', fla.__version__)" || true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -c "import torch,trl,vllm,transformers;print('[train] torch',torch.__version__,'trl',trl.__version__,'vllm',vllm.__version__,'tf',transformers.__version__,'gpu',torch.cuda.get_device_name(0))"
log "code"
mkdir -p $WORK && cd $WORK
hf download "$ART_REPO" --repo-type dataset --include "code/*" --local-dir $WORK/art >/dev/null
cp -r $WORK/art/code/* $WORK/
cd $WORK
OUT=$WORK/outputs/$RUN_ID; mkdir -p $OUT
log "train ${TRAIN_ARGS:-}"
set +e
python train/grpo_spatialgym.py --output-dir $OUT ${TRAIN_ARGS:-} 2>&1 | tee $OUT/train.log
RC=${PIPESTATUS[0]}
set -e
log "rc=$RC; uploading logs (weights only if --push-to was given)"
rm -rf $OUT/checkpoint-* 2>/dev/null || true
grep -rlE 'hf_[A-Za-z0-9]{20,}' $OUT 2>/dev/null | xargs -r sed -i -E 's/hf_[A-Za-z0-9]{20,}/<REDACTED_HF_TOKEN>/g' || true
find $OUT -name "*.safetensors" -delete || true
hf upload "$ART_REPO" $OUT runs/$RUN_ID --repo-type dataset --commit-message "train $RUN_ID rc=$RC" >/dev/null
log "done"
exit $RC
