# Brief for a Lor agent: SpatialGym GPU runs

Paste this into a Lor task. It needs one Lor-managed machine with **one 80 GB GPU (A100/H100)**, Python 3.10+,
CUDA, and the secret `HF_TOKEN` (write access to `anugrah55/*`). Everything else is pulled from the Hub.

**Rules:** never print, log or upload `HF_TOKEN`; do not change task/scoring code in `env/spatialgym/`; if a step
fails twice the same way, stop and report the error instead of improvising.

## Context

SpatialGym is an OpenEnv RL environment for agentic spatial reasoning (code-as-action VLM agent, procedurally
rendered 3D scenes). Qwen3.5-4B was trained with GRPO + LoRA for 75 steps; the adapter is
`anugrah55/spatialgym-qwen3.5-4b-grpo` (revisions = checkpoints; `main` = step 75). Training reward went from
about -0.03 to +0.15. We now need (1) a proper eval of that adapter vs the base model, (2) more training.

Code lives in the private HF dataset `anugrah55/spatialgym-runs` under `code/`; both scripts below download it.

## Setup (once)

```bash
pip install -U "huggingface_hub>=1.0"
export WORK=$HOME/sg && mkdir -p $WORK
hf download anugrah55/spatialgym-runs --repo-type dataset --include "code/train/*" --local-dir $WORK/art
```

## Step 1: evaluate base vs step-75 adapter (~1-2 h)

```bash
RUN_ID=eval-step75-8steps BASE_MODEL=Qwen/Qwen3.5-4B ADAPTER=anugrah55/spatialgym-qwen3.5-4b-grpo \
PER_FAMILY=8 LEVELS=0,1,2,3 CONC=24 WORK=$HOME/sg bash $HOME/sg/art/code/train/job_eval.sh 2>&1 | tee eval.log
```

Output: `runs/eval-step75-8steps/{base,spatialgym}.jsonl` in `anugrah55/spatialgym-runs` (192 episodes each).
Report the mean `score` per level for both files. If vLLM fails to start, report the tail of `$WORK/vllm.log`.

## Step 2: continue GRPO from step 75 (~6-10 h; stop earlier if the budget runs low)

```bash
RUN_ID=grpo-v4-from75 WORK=$HOME/sg TRAIN_ARGS="--model Qwen/Qwen3.5-4B \
  --init-adapter anugrah55/spatialgym-qwen3.5-4b-grpo --seed-offset 100000 \
  --levels 0,1,1,2,3 --n-prompts 1600 --num-generations 8 --batch 2 --grad-accum 8 --lr 1e-5 \
  --lora-r 32 --max-completion-length 4096 --max-tool-iters 8 --save-steps 25 \
  --push-to anugrah55/spatialgym-qwen3.5-4b-grpo-v4" \
bash $HOME/sg/art/code/train/job_train.sh 2>&1 | tee train.log
```

Watch the per-step lines (`reward`, `calls`) in the log. Healthy: reward trending up from about +0.1, `calls` under 6.
If reward is flat at about -0.05 for 30+ steps (the model never calls `answer`), stop and report.

## Step 3: evaluate the new adapter

Rerun Step 1 with `RUN_ID=eval-v4 ADAPTER=anugrah55/spatialgym-qwen3.5-4b-grpo-v4`.

## Report back

Per-level mean score for base, step-75 and v4; the training reward curve (step, reward, calls); wall-clock and
credits used; any errors.
