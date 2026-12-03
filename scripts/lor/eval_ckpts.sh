#!/usr/bin/env bash
# eval_ckpts.sh RUN_ID REPO -> evaluates each commit titled "step N" of REPO
set -eo pipefail
. /root/hf.env; . /root/venv/bin/activate
export SPATIALGYM_MAX_STEPS=8; RUN_ID=$1; REPO=$2; OUT=/root/sg/out/$RUN_ID; mkdir -p $OUT
MODS=""; NAMES=""
for line in $(python -c "
from huggingface_hub import list_repo_commits
for c in list_repo_commits('$REPO'):
    if 'step' in c.title: print(c.title.split()[-1]+':'+c.commit_id)"); do
  s=${line%%:*}; rev=${line##*:}
  hf download $REPO --revision $rev --exclude "completions/*" --local-dir /root/sg/ckpt-$s >/dev/null
  MODS="$MODS v4-step$s=/root/sg/ckpt-$s"; NAMES="$NAMES v4-step$s"
done
echo "models:$NAMES"
nohup vllm serve Qwen/Qwen3.5-4B --served-model-name base --max-model-len 65536 --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --limit-mm-per-prompt '{"image": 40}' \
  --enable-lora --max-lora-rank 64 --max-loras 4 --lora-modules $MODS > $OUT/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -s localhost:8000/v1/models >/dev/null && break; sleep 10; done
cd /root/sg/env
for M in $NAMES; do
  echo "eval $M $(date -u +%H:%M)"
  python -m spatialgym.agent --model $M --base-url http://localhost:8000/v1 --api-key none --tool-calling \
    --no-thinking --levels 0,1,2,3 --per-family 8 --concurrency 24 --max-tokens 4096 --temperature 0.6 \
    --out $OUT/$M.jsonl 2>&1 | tail -2 || true
done
pkill -f "vllm serve" || true
hf upload anugrah55/spatialgym-runs $OUT runs/$RUN_ID --repo-type dataset --commit-message "eval $RUN_ID" >/dev/null
echo EVAL_DONE
