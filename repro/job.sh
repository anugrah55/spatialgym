#!/usr/bin/env bash
# SpatialClaw reproduction job (runs inside an HF Job container).
#   MODE   cot | code | react | single_pass   (cot = No-tool baseline; code = SpatialClaw)
#   BENCH  mindcube | mmsi
#   NSAMPLES samples: prefix of the repo's seed-42 shuffle (paper used 1000)
#   CONC   concurrent samples
# Needs secret HF_TOKEN. Pulls scripts from, and pushes results to, the HF dataset $ART_REPO.
set -euo pipefail
MODE=${MODE:?}; BENCH=${BENCH:?}; NSAMPLES=${NSAMPLES:-200}; N=$NSAMPLES; CONC=${CONC:-16}
ART_REPO=${ART_REPO:-anugrah55/spatialclaw-repro}
SC_COMMIT=486b1b9
RUN_ID=${RUN_ID:-${BENCH}-${MODE}-n${N}-$(date -u +%Y%m%dT%H%M%S)}
export SPATIALGYM_REASONING_EFFORT=${REASONING_EFFORT:-high}
W=/work; mkdir -p $W && cd $W
log(){ echo "[job $(date -u +%H:%M:%S)] $*"; }

log "system deps"
(apt-get update -qq && apt-get install -y -qq git ffmpeg unzip >/dev/null) || true
pip install -q -U "huggingface_hub>=1.0" >/dev/null

log "fetch SpatialClaw @ $SC_COMMIT + patch + configs"
git clone -q https://github.com/NVlabs/SpatialClaw.git && cd SpatialClaw && git checkout -q $SC_COMMIT
hf download "$ART_REPO" --repo-type dataset --include "repro/*" --local-dir $W/art >/dev/null
git apply $W/art/repro/spatialclaw-hf-router.patch
cp $W/art/repro/gemma-4-31b-hf-router.json spatial_agent/config/model/
if [ "$MODE" != "cot" ]; then git submodule update -q --init --recursive; fi

log "python deps"
pip install -q -r spatial_agent/requirements/requirements-agent.txt "pyarrow<20" >/dev/null
if [ "$MODE" != "cot" ]; then bash $W/art/repro/gpu_setup.sh; fi
if [ -n "${DRY_GPU:-}" ]; then OUT=$W/out/$RUN_ID; mkdir -p $OUT; bash $W/art/repro/start_gpu_server.sh $OUT; cat $OUT/gpu_server.log | tail -30; exit 0; fi

log "data: $BENCH"
mkdir -p data
if [ "$BENCH" = mindcube ]; then
  hf download MLL-Lab/MindCube --repo-type dataset --local-dir data/MindCube >/dev/null
  (cd data/MindCube && unzip -q -o data.zip && rm -f data.zip)
else
  hf download RunsenXu/MMSI-Bench MMSI_Bench.parquet --repo-type dataset --local-dir data/MMSI-Bench >/dev/null
fi
find data -maxdepth 4 | head -20

OUT=$W/out/$RUN_ID; mkdir -p $OUT
CFG=spatial_agent/config/model/gemma-4-31b-hf-router.json
DS=spatial_agent/config/dataset/$BENCH.json
log "run MODE=$MODE BENCH=$BENCH N=$N CONC=$CONC -> $OUT"
set +e
if [ "$MODE" = cot ]; then
  python -m spatial_agent.entrypoints.cot_baseline --dataset $DS --model $CFG \
     --subsample $N --concurrency $CONC --work_dir $OUT 2>&1 | tee $OUT/stdout.log
else
  bash $W/art/repro/start_gpu_server.sh $OUT
  python -m spatial_agent.entrypoints.run --dataset $DS --model $CFG --executor_type $MODE \
     --subsample $N --concurrency $CONC --work_dir $OUT 2>&1 | tee $OUT/stdout.log
fi
RC=${PIPESTATUS[0]}
set -e
log "exit code $RC; redacting secrets, uploading"
grep -rlE 'hf_[A-Za-z0-9]{20,}' $OUT 2>/dev/null | xargs -r sed -i -E 's/hf_[A-Za-z0-9]{20,}/<REDACTED_HF_TOKEN>/g' || true
if grep -rqE 'hf_[A-Za-z0-9]{20,}' $OUT; then log "token still present, refusing to upload"; exit 3; fi
cp $W/art/repro/job.sh $OUT/ ; git -C $W/SpatialClaw diff > $OUT/applied.patch
hf upload "$ART_REPO" $OUT runs/$RUN_ID --repo-type dataset --commit-message "run $RUN_ID (rc=$RC)" >/dev/null
log "done: https://huggingface.co/datasets/$ART_REPO/tree/main/runs/$RUN_ID"
exit $RC
