#!/usr/bin/env bash
# SpatialClaw Table 2 reproduction on one 2-GPU machine (Lor GPU VM), fully self-hosted:
#   GPU 0: Gemma-4-31B-IT FP8 on vLLM, flags as in the paper's launcher (launch_vllm.py, models.json)
#   GPU 1: SpatialClaw's GPU tool server (SAM3.1 + Depth-Anything-3)
# Every finished run is redacted and uploaded to $ART_REPO right away.
#   RUNS="mindcube:cot mmsi:cot mindcube:code mmsi:code"  NSAMPLES=200  CONC=32
# Needs /root/hf.env (export HF_TOKEN=...) and /root/venv with vllm (see vm_setup.sh).
set -eo pipefail
. /root/hf.env
ART_REPO=${ART_REPO:-anugrah55/spatialclaw-repro}; SC_COMMIT=486b1b9
RUNS=${RUNS:-"mindcube:cot mmsi:cot mindcube:code mmsi:code"}; N=${NSAMPLES:-200}; CONC=${CONC:-32}
W=/root/repro; mkdir -p $W; cd $W
log(){ echo "[repro $(date -u +%H:%M:%S)] $*"; }

if [ ! -f $W/.setup_done ]; then
  log "system deps + SpatialClaw @ $SC_COMMIT"
  apt-get update -qq && apt-get install -y -qq git ffmpeg unzip libgl1 >/dev/null
  rm -rf SpatialClaw && git clone -q https://github.com/NVlabs/SpatialClaw.git && cd SpatialClaw && git checkout -q $SC_COMMIT
  git submodule update -q --init --recursive
  /root/venv/bin/hf download "$ART_REPO" --repo-type dataset --include "repro/*" --local-dir $W/art >/dev/null
  git apply $W/art/repro/spatialclaw-hf-router.patch   # reads vLLM's `reasoning` field; no-op otherwise
  log "agent env (torch 2.8 cu128 + xformers)"
  uv venv -q --clear -p 3.12 /root/agent   # --clear: setup can be rerun after a failure
  . /root/agent/bin/activate
  uv pip install -q torch==2.8.0 torchvision==0.23.0 xformers==0.0.32.post2 --index-url https://download.pytorch.org/whl/cu128
  echo "torch==2.8.0" > $W/constraints.txt; echo "torchvision==0.23.0" >> $W/constraints.txt
  uv pip install -q -c $W/constraints.txt -r spatial_agent/requirements/requirements-agent.txt "pyarrow<20" "huggingface_hub>=1.0"
  uv pip install -q -c $W/constraints.txt -e tools/third_party/sam3
  uv pip install -q -c $W/constraints.txt "numpy<2" imageio plyfile pillow_heif evo typer open3d
  python -c "import torch,xformers;print('[repro] agent torch',torch.__version__,'xformers',xformers.__version__,torch.cuda.device_count(),'gpus')"
  log "weights + data"
  hf download depth-anything/DA3NESTED-GIANT-LARGE-1.1 >/dev/null
  mkdir -p tools/third_party/sam3/weights
  hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir tools/third_party/sam3/weights >/dev/null
  ln -sf ../sam3/assets/bpe_simple_vocab_16e6.txt.gz tools/third_party/sam3/weights/bpe_simple_vocab_16e6.txt.gz
  mkdir -p data
  hf download MLL-Lab/MindCube --repo-type dataset --local-dir data/MindCube >/dev/null
  (cd data/MindCube && unzip -q -o data.zip && rm -f data.zip)
  hf download RunsenXu/MMSI-Bench MMSI_Bench.parquet --repo-type dataset --local-dir data/MMSI-Bench >/dev/null
  /root/venv/bin/hf download prithivMLmods/gemma-4-31B-it-FP8 >/dev/null
  deactivate; touch $W/.setup_done
fi
cd $W/SpatialClaw

export PYTHONUNBUFFERED=1   # the GPU server prints READY without flushing
log "vLLM: Gemma-4-31B-IT FP8 on GPU 0"
curl -s localhost:8001/v1/models >/dev/null && log "vLLM already up; reusing it" || \
CUDA_VISIBLE_DEVICES=0 nohup /root/venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model prithivMLmods/gemma-4-31B-it-FP8 --served-model-name gemma-4-31b --tensor-parallel-size 1 \
  --max-model-len 256000 --max-num-seqs 64 --dtype auto --host 0.0.0.0 --port 8001 --trust-remote-code \
  --gpu-memory-utilization 0.90 --enable-prefix-caching --kv-cache-dtype fp8 \
  --reasoning-parser gemma4 --chat-template spatial_agent/launch_managers/vllm_manager/chat_templates/gemma4.jinja \
  > $W/vllm.log 2>&1 &
for i in $(seq 1 120); do curl -s localhost:8001/v1/models >/dev/null && break; sleep 15; done
curl -s localhost:8001/v1/models | head -c 200; echo
mkdir -p spatial_agent/logs
echo '{"gemma-4-31b": {"lor": {"pid": "0", "ip": "127.0.0.1", "port": "8001", "tp": "1", "gpus": [0]}}}' \
  > spatial_agent/logs/serve.json

. /root/agent/bin/activate
log "GPU tool server on GPU 1"
# ready = registered in spatial_agent/logs/gpu_server.json by a live process (more robust than the log line)
gpu_ready(){ python - <<'PY'
import json, os, sys
try: reg = json.load(open("spatial_agent/logs/gpu_server.json"))
except Exception: sys.exit(1)
sys.exit(0 if any(os.path.exists(f"/proc/{v['pid']}") for v in reg.values()) else 1)
PY
}
if gpu_ready; then log "GPU tool server already up; reusing it"; else
  CUDA_VISIBLE_DEVICES=1 nohup python -m spatial_agent.entrypoints.launch_gpu_server --num_gpus 1 \
    --reconstruct_backend da3 > $W/gpu_server.log 2>&1 &
  for i in $(seq 1 180); do gpu_ready && break; sleep 10; done
  gpu_ready || { tail -40 $W/gpu_server.log; exit 5; }
fi
log "GPU tool server ready"

CFG=spatial_agent/config/model/gemma-4-31b.json   # the paper's config, unchanged
for R in $RUNS; do
  BENCH=${R%%:*}; MODE=${R##*:}; RUN_ID=lor-${BENCH}-${MODE}-n${N}
  OUT=$W/out/$RUN_ID; mkdir -p $OUT
  # Resumable across lost machines: skip finished runs, resume from partial predictions on the Hub.
  if /root/venv/bin/hf download "$ART_REPO" runs/$RUN_ID/results_summary.json --repo-type dataset \
       --local-dir $W/hubcheck >/dev/null 2>&1; then log "skip $RUN_ID (already complete on the Hub)"; continue; fi
  RESUME=""
  if [ ! -s $OUT/predictions.jsonl ] && /root/venv/bin/hf download "$ART_REPO" runs/$RUN_ID/predictions.jsonl \
       --repo-type dataset --local-dir $W/hubcheck >/dev/null 2>&1; then
    cp $W/hubcheck/runs/$RUN_ID/predictions.jsonl $OUT/predictions.jsonl
  fi
  [ -s $OUT/predictions.jsonl ] && RESUME="--resume" && log "resuming $RUN_ID from $(wc -l < $OUT/predictions.jsonl) predictions"
  log "run $RUN_ID"
  ( while sleep 600; do   # partial predictions to the Hub every 10 min
      [ -s $OUT/predictions.jsonl ] || continue
      sed -E 's/hf_[A-Za-z0-9]{20,}/<REDACTED_HF_TOKEN>/g' $OUT/predictions.jsonl > $W/partial.jsonl
      /root/venv/bin/hf upload "$ART_REPO" $W/partial.jsonl runs/$RUN_ID/predictions.jsonl --repo-type dataset \
        --commit-message "partial $RUN_ID: $(wc -l < $W/partial.jsonl) predictions" >/dev/null 2>&1
    done ) & UPLOADER=$!
  set +e
  if [ "$MODE" = cot ]; then
    python -m spatial_agent.entrypoints.cot_baseline --dataset spatial_agent/config/dataset/$BENCH.json --model $CFG \
      --subsample $N --concurrency $CONC --work_dir $OUT $RESUME >> $OUT/stdout.log 2>&1
  else
    python -m spatial_agent.entrypoints.run --dataset spatial_agent/config/dataset/$BENCH.json --model $CFG \
      --executor_type $MODE --subsample $N --concurrency $CONC --work_dir $OUT $RESUME >> $OUT/stdout.log 2>&1
  fi
  RC=$?; set -e; kill $UPLOADER 2>/dev/null || true
  tail -5 $OUT/stdout.log
  grep -rlE 'hf_[A-Za-z0-9]{20,}' $OUT 2>/dev/null | xargs -r sed -i -E 's/hf_[A-Za-z0-9]{20,}/<REDACTED_HF_TOKEN>/g' || true
  if grep -rqE 'hf_[A-Za-z0-9]{20,}' $OUT; then log "token still present in $OUT; not uploading"; continue; fi
  cp $W/art/repro/lor_repro.sh $OUT/ 2>/dev/null || true; git diff > $OUT/applied.patch
  /root/venv/bin/hf upload "$ART_REPO" $OUT runs/$RUN_ID --repo-type dataset --commit-message "run $RUN_ID (rc=$RC)" >/dev/null
  log "uploaded $RUN_ID rc=$RC"; touch $W/done-$RUN_ID
done
log "ALL_RUNS_DONE"
