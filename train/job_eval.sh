#!/usr/bin/env bash
# Evaluate a vLLM-served model (and optionally a LoRA adapter) on the SpatialGym eval seeds.
#   BASE_MODEL   e.g. Qwen/Qwen3.5-4B
#   ADAPTER      optional HF repo of a LoRA adapter (served as model name "spatialgym")
#   PER_FAMILY   episodes per (level, family)   LEVELS  e.g. 0,1,2,3
set -euo pipefail
WORK=${WORK:-/work}   # any writable dir works (Lor / plain GPU box: e.g. $HOME/sg)
export SPATIALGYM_MAX_STEPS=${SPATIALGYM_MAX_STEPS:-8}
ART_REPO=${ART_REPO:-anugrah55/spatialgym-runs}
RUN_ID=${RUN_ID:-eval-$(date -u +%Y%m%dT%H%M%S)}
PER_FAMILY=${PER_FAMILY:-8}; LEVELS=${LEVELS:-0,1,2,3}
log(){ echo "[eval $(date -u +%H:%M:%S)] $*"; }
pip install -q -U "huggingface_hub>=1.0" >/dev/null
pip install -q vllm openai numpy pillow "openenv-core[core]>=0.3.0" >/dev/null 2>&1 || pip install vllm openai numpy pillow
mkdir -p $WORK && cd $WORK
hf download "$ART_REPO" --repo-type dataset --include "code/*" --local-dir $WORK/art >/dev/null
cp -r $WORK/art/code/* $WORK/
LORA_ARGS=""
if [ -n "${ADAPTER:-}" ]; then
  hf download "$ADAPTER" ${ADAPTER_REVISION:+--revision $ADAPTER_REVISION} --exclude "completions/*" --local-dir $WORK/adapter >/dev/null
  LORA_ARGS="--enable-lora --max-lora-rank 64 --lora-modules spatialgym=$WORK/adapter"
fi
log "serve $BASE_MODEL $LORA_ARGS"
nohup vllm serve "$BASE_MODEL" --served-model-name base --max-model-len 65536 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser ${TOOL_PARSER:-qwen3_coder} --limit-mm-per-prompt '{"image": 40}' \
  $LORA_ARGS > $WORK/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 10; done
curl -s localhost:8000/v1/models | head -c 400; echo
OUT=$WORK/out/$RUN_ID; mkdir -p $OUT
cd $WORK/env
for M in base ${ADAPTER:+spatialgym}; do
  log "eval model=$M"
  python -m spatialgym.agent --model $M --base-url http://localhost:8000/v1 --api-key none --tool-calling \
    --no-thinking --levels $LEVELS --per-family $PER_FAMILY --concurrency ${CONC:-16} --max-tokens 4096 \
    --temperature 0.6 --out $OUT/$M.jsonl 2>&1 | tail -3 || true
done
cp $WORK/vllm.log $OUT/ || true
hf upload "$ART_REPO" $OUT runs/$RUN_ID --repo-type dataset --commit-message "eval $RUN_ID" >/dev/null
log "done"
