# SpatialClaw reproduction (NeurIPS 2026 ML Intern Reproductions)

Paper: *SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning* (arXiv 2606.13673).
Code: https://github.com/NVlabs/SpatialClaw at commit `486b1b9`.

## Claim under test (Table 2, Gemma4-31B backbone)

| Benchmark | No-tool | Single-pass code | Structured tool-call | SpatialClaw (multi-step code) |
|---|---|---|---|---|
| MindCube | 57.5 | 57.5 | 62.4 | **72.8** |
| MMSI | 37.9 | 42.3 | 43.0 | **51.3** |
| Avg. over 20 benchmarks | 53.4 | 55.2 | 56.7 | **59.9** |

Falsification criterion (hackathon claim card): with Gemma4-31B, the multi-step code interface does not
beat both structured tool-call and single-pass code, or the MindCube/MMSI gaps largely disappear.

## Scope

Reduced scale: MindCube and MMSI only (the two multi-view benchmarks with the largest claimed gaps),
the first N samples of the repo's own seed-42 shuffle (`--subsample N`). Because the shuffle and seed are
the paper's, N=200 is a subset of the paper's 1,000-sample evaluation set.

What this can establish: whether the interface ranking and the size of the gaps hold on these two
benchmarks. What it cannot establish: the 20-benchmark average (59.9 vs 56.7 vs 55.2).

## Deviations from the paper (kept up to date)

| # | Paper | Here | Why |
|---|---|---|---|
| 1 | Gemma4-31B FP8 on self-hosted vLLM | `google/gemma-4-31B-it` via Hugging Face Inference Providers (router) | No H100 budget for self-hosting. Provider quantization is not controlled. |
| 2 | Thinking via `chat_template_kwargs.enable_thinking` | Thinking via `reasoning_effort` (patch in `patches/`) | Hosted providers ignore `chat_template_kwargs`; verified 0 reasoning tokens without the patch, 200–500 with it. |
| 3 | 1,000-sample subset per benchmark | N-sample prefix of the same seed-42 shuffle | Budget. |

## Log

- 2026-11-30: repo cloned, paper read. Gemma-4-31B on the HF router accepts images; thinking turns on only
  with `reasoning_effort`. HF Jobs confirmed working. SAM3.1 weights are manually gated — access requested by
  the account owner (pending).
