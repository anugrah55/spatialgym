#!/usr/bin/env bash
# stop_at.sh REPO STEP : stop training once checkpoint "step STEP" is on the Hub (budget cap)
. /root/hf.env
while true; do
  /root/venv/bin/python -c "
from huggingface_hub import list_repo_commits
import sys
try: t=[c.title for c in list_repo_commits('$1')]
except Exception: t=[]
sys.exit(0 if any(x.endswith(' step $2') for x in t) else 1)" && { pkill -f grpo_spatialgym.py; echo "stopped at $2"; break; }
  sleep 120
done
