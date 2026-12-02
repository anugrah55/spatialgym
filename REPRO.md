# SpatialClaw reproduction (NeurIPS 2026 ML Intern Reproductions)

Paper: *SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning* (arXiv 2606.13673).
Code: https://github.com/NVlabs/SpatialClaw at commit `486b1b9`.

## Verdict: verified (No-tool and SpatialClaw columns, MindCube and MMSI, 200-sample subsets)

| Benchmark | No-tool: ours / paper | SpatialClaw: ours / paper | Gain: ours / paper |
|---|---|---|---|
| MindCube (n=200) | 59.0 / 57.5 | **73.5** / 72.8 | +14.5 / +15.3 |
| MMSI (n=200; SpatialClaw n=188, see log) | 36.0 / 37.9 | **53.7** / 51.3 | +17.7 / +13.4 |

Every number is within about one binomial standard error (±3.5 pts) of the paper, and the central effect, multi-step
code beating the no-tool baseline by 13-15+ points, reproduces on both benchmarks with the paper's own model,
serving settings and config. **Not tested:** the single-pass code and structured tool-call columns (budget), so the
full interface ranking is only checked against the paper's reported numbers for those two columns (our SpatialClaw
scores exceed them by 10-11 pts on both benchmarks), and the 20-benchmark average is out of scope.

**Re-run:** on a machine with two 80 GB GPUs, `bash repro/vm_setup.sh && bash repro/lor_repro.sh` (needs `HF_TOKEN`
with access to the gated `facebook/sam3.1`). Exact package versions: `repro/env/`. Logs of every run, failed ones
included: `runs/` in the dataset [`anugrah55/spatialclaw-repro`](https://huggingface.co/datasets/anugrah55/spatialclaw-repro).
Agent trace: [`anugrah55/spatialgym-agent-trace`](https://huggingface.co/datasets/anugrah55/spatialgym-agent-trace).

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
| 2 | Thinking via `chat_template_kwargs.enable_thinking` | Thinking via `reasoning_effort` (patch in `repro/`) | Hosted providers ignore `chat_template_kwargs`; verified 0 reasoning tokens without the patch, 200–500 with it. |
| 3 | 1,000-sample subset per benchmark | N-sample prefix of the same seed-42 shuffle | Budget. |
| 4 | Provider not stated | Pinned to `parasail` (FP8, 262K context, the only FP8 provider) | Closest to the paper's FP8 serving; avoids provider mixing. |
| 5 | Reasoning field `reasoning_content` | Also read `reasoning` (patch) | HF router names the field `reasoning`; only used as a fallback when content is empty. |

## Results: self-hosted, the paper's serving setup (Lor H100 VM)

Gemma-4-31B-IT FP8 (`prithivMLmods/gemma-4-31B-it-FP8`, the checkpoint in the repo's `vllm_manager/models.json`) on
vLLM 0.34 with the launcher's flags (FP8 KV cache, `gemma4` reasoning parser and chat template, 256K context), the
repo's unchanged `gemma-4-31b.json` config (thinking via `chat_template_kwargs`), SAM3.1 + DA3 tool server on a second
H100. Script: [`repro/lor_repro.sh`](repro/lor_repro.sh). This removes deviations 1, 2, 4 and 5 below.

| Benchmark | Interface | This reproduction | Paper (Table 2) |
|---|---|---|---|
| MindCube | No-tool | **59.0%** (118/200) | 57.5% |
| MMSI | No-tool | **36.0%** (72/200) | 37.9% |
| MindCube | SpatialClaw (multi-step code) | **73.5%** (147/200) | 72.8% |
| MMSI | SpatialClaw (multi-step code) | **53.7%** (101/188; 12 samples not run) | 51.3% |

Remaining differences: 200 of the 1,000 samples (deviation 3), and tensor parallel 1 instead of 2 (same weights,
only kernel numerics differ). Runs: `runs/lor-*` in `anugrah55/spatialclaw-repro`.

## Earlier results (Gemma-4-31B FP8 via HF router, first 200 of the seed-42 shuffle)

| Benchmark | Interface | This reproduction | Paper (Table 2) |
|---|---|---|---|
| MMSI | No-tool | 33.0% (66/200) | 37.9% |
| MindCube | No-tool | 53.5% (107/200) | 57.5% |
| MMSI / MindCube | Single-pass code, Structured tool-call, SpatialClaw | pending (SAM3.1 access) | 42.3 / 43.0 / 51.3 and 57.5 / 62.4 / 72.8 |

At n = 200 the binomial standard error is ~3.3 pts (MMSI) and ~3.5 pts (MindCube); both No-tool numbers sit
4-5 pts (about 1.2-1.4 SE) below the paper. Runs and logs: `runs/mmsi-cot-n200`, `runs/mindcube-cot-n200` in the
HF dataset `anugrah55/spatialclaw-repro`.

## Log

- 2026-11-30: repo cloned, paper read. Gemma-4-31B on the HF router accepts images; thinking turns on only
  with `reasoning_effort`. HF Jobs confirmed working. SAM3.1 weights are manually gated — access has to be requested by
  the account owner (not yet granted).
- 2026-11-30: No-tool baselines done on 200 samples each (table above). Thinking verified on: 739-8,670 reasoning
  tokens per sample in the smoke run.
- 2026-11-30: GPU tool server dry run on A10G: install and DA3 weights fine; stops at the missing SAM3.1 checkpoint as
  expected. Found and fixed: run configs store the resolved API key (now redacted before upload; HF's secret scanner
  caught it), pyarrow>=20 needs numpy 2 (pinned <20), and a pipefail bug that skipped the upload when no secret was present.
- 2026-12-02: SAM3.1 access granted. Moved to a self-hosted 2×H100 Lor VM with the paper's vLLM settings. Fixed on the
  way: the SAM3.1 download (newer `hf` CLI reads a second `--include` pattern as a filename; the repo only has
  `sam3.1_multiplex.pt`), and the GPU server's `READY` line is printed without flush, so waiting for it in a log file
  hangs; readiness now comes from its registry file. MindCube No-tool: 59.0% vs the paper's 57.5%. The router run's
  53.5% was 4 pts low; the self-hosted setup closes that gap. MMSI No-tool: 36.0% vs 37.9% (router run: 33.0%).
  A first code-mode attempt crashed at once: `run.py` has no `--mode`, and argparse took `--mode code` as an
  abbreviation of `--model`. The interface flag is `--executor_type`.
- 2026-12-02: two 2×H100 VMs dropped off Lor mid-run (state WAITING, runtime never reconnected; host RAM stayed
  under 20 GB on the third, so not OOM). Runs are now resumable: partial predictions go to the Hub every 10 min and
  `--resume` continues from them (MindCube code mode resumed from 34). **MindCube SpatialClaw: 73.5% vs the paper's
  72.8%; gain over No-tool +14.5 pts vs +15.3 in the paper. Verified on this benchmark.**
- 2026-12-02: MMSI SpatialClaw survived two more VM drops through resume; the last VM reached its expiry with 181 of
  200 samples done (54.1% ± 3.7, paper 51.3%; gain over No-tool +18.1 pts vs +13.4). The remaining 19 were not run
  (Lor budget cap). Total Lor GPU spend for the whole project: $129.
- 2026-12-02: a last VM for the remaining 19 MMSI samples dropped after 7 (188/200 done, 101 correct, 53.7%).
  Stopped there to stay inside the budget; final Lor GPU spend for the project: about $132.
