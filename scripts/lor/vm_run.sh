#!/usr/bin/env bash
# usage: vm_run.sh <eval|train> ; env vars passed through
set -eo pipefail
source /root/hf.env; source /root/venv/bin/activate
printf '#!/bin/sh\nexec uv pip "$@"\n' > /root/venv/bin/pip; chmod +x /root/venv/bin/pip
export WORK=/root/sg; mkdir -p $WORK
hf download anugrah55/spatialgym-runs --repo-type dataset --include "code/train/*" --local-dir $WORK/bootstrap >/dev/null
bash $WORK/bootstrap/code/train/job_$1.sh; rc=$?; echo "EXIT_CODE=$rc"
