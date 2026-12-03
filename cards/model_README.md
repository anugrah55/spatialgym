---
base_model: Qwen/Qwen3.5-4B
library_name: peft
license: other
license_name: all-rights-reserved
license_link: https://github.com/anugrah55/spatialgym/blob/main/LICENSE
tags:
  - grpo
  - trl
  - lora
  - openenv
  - spatial-reasoning
  - reinforcement-learning
datasets:
  - anugrah55/spatialgym-runs
---

# SpatialGym GRPO: Qwen3.5-4B LoRA (75 steps)

A LoRA adapter (r=32, all linear layers) for [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), trained with
GRPO (TRL `environment_factory`, 8 rollouts per prompt) in **[SpatialGym](https://github.com/anugrah55/spatialgym)**,
an OpenEnv environment where the model answers 3D spatial questions by writing Python against perception tools in a
persistent kernel (the SpatialClaw action interface).

## Results (192 held-out episodes, levels 0-3, 8-cell budget, same seeds)

| Model | L0 | L1 | L2 | L3 | Mean | Answered |
|---|---|---|---|---|---|---|
| Qwen3.5-4B base | 0.12 | 0.12 | 0.12 | 0.11 | 0.12 | 34 / 192 |
| **This adapter** | 0.46 | 0.32 | 0.27 | 0.34 | **0.35** | 132 / 192 |
| Scripted expert (tools only) | 0.99 | 0.90 | 0.95 | 0.90 | 0.94 | 192 / 192 |

Most of the gain is learning to finish within budget; accuracy when answering is the remaining headroom. Continued
training (KL 0.02-0.04, masked truncations; repos `-v4`, `-v5a/b/c/d`) stops a late collapse but does not beat
0.35 beyond noise. Full write-up, curves and failure analysis: the GitHub README and the
[explainer](https://huggingface.co/spaces/anugrah55/spatialgym).

## Use

Serve with vLLM (`--enable-lora --lora-modules spatialgym=<this repo>`, tool parser `qwen3_coder`) and run
`python -m spatialgym.agent --model spatialgym --tool-calling --no-thinking` from the SpatialGym repo.

AI disclosure: built with Claude Code.
