---
license: other
license_name: all-rights-reserved
license_link: https://github.com/anugrah55/spatialgym/blob/main/LICENSE
title: SpatialGym
emoji: 🧊
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
tags:
  - openenv
  - reinforcement-learning
  - spatial-reasoning
---

# SpatialClaw reproduction + SpatialGym (NeurIPS 2026 ML Intern Reproductions)

**Paper:** SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning (arXiv 2606.13673), Table 2, Gemma-4-31B.

## Verdict: verified

| Benchmark | No-tool: ours / paper | SpatialClaw: ours / paper |
|---|---|---|
| MindCube (n=200) | 59.0 / 57.5 | **73.5** / 72.8 |
| MMSI (No-tool n=200, SpatialClaw n=188) | 36.0 / 37.9 | **53.7** / 51.3 |

The multi-step code interface beats the no-tool baseline by 14.5 pts (MindCube) and 17.7 pts (MMSI); the paper
reports 15.3 and 13.4. All numbers are within about one standard error of the paper. Single-pass and structured
tool-call columns were not run. Full reasoning, deviations and log: [`REPRO.md`](REPRO.md).

## What is in this Space

| Requirement | Where |
|---|---|
| One script, start to finish | [`repro/vm_setup.sh`](repro/vm_setup.sh) then [`repro/lor_repro.sh`](repro/lor_repro.sh) (2x 80 GB GPU, `HF_TOKEN` with access to `facebook/sam3.1`) |
| Exact software versions | [`repro/env/`](repro/env): pinned lockfiles for the vLLM and agent environments, SpatialClaw + submodule commits, GPU/driver |
| Results vs paper | the table above, [`REPRO.md`](REPRO.md) |
| Logs of every run, failed ones included | dataset [anugrah55/spatialclaw-repro](https://huggingface.co/datasets/anugrah55/spatialclaw-repro) (`runs/`) |
| Agent trace | dataset [anugrah55/spatialgym-agent-trace](https://huggingface.co/datasets/anugrah55/spatialgym-agent-trace) (Claude Code, Claude Opus 5.5) |

The page (`index.html`) also presents **SpatialGym**, the OpenEnv RL environment built on this paper, with the GRPO
results and replayed episodes. Code: https://github.com/anugrah55/spatialgym.
