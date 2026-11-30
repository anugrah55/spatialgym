# SpatialGym plan (deadline 2026-12-13)

Hackathon track: Best RL environment (OpenEnv format). Must build on a reproduced paper → SpatialClaw.
Hook from the paper itself (App. C): "A promising direction for future work is to apply reinforcement
learning to improve tool selection, coding of geometric operations, and error recovery within the agent loop."

## Pieces

1. **Reproduction** (`repro/`) — SpatialClaw Table 2 on MindCube + MMSI with Gemma4-31B, three interfaces.
   Runs on HF Jobs; LLM through HF router. Required for any award.
2. **SpatialGym environment** (`env/`) — OpenEnv environment:
   - procedurally generated 3D scenes (exact ground truth, unlimited, no contamination);
   - code-as-action in a persistent kernel (SpatialClaw's interface), with perception tools and *active*
     actions: move/request camera views at a cost;
   - numeric / structured answers and mirrored question pairs so guessing earns ~0;
   - curriculum knobs: object count, occlusion, number of views, viewpoint change, reasoning depth.
3. **Solver RL** — GRPO on a small VLM (Qwen3-VL 2B/4B) in SpatialGym; evaluate transfer to real MindCube/MMSI.
4. **Designer self-play** (stretch) — a second policy writes scenes+questions as code; rewarded when the
   solver fails on scenes the verifier accepts (unique, answerable). Verifier rejects ambiguous scenes.

## Fallbacks
- F1: environment + fixed curriculum + baseline evals of several VLMs.
- F2: F1 + solver training curve on generated scenes.
- Full: F2 + transfer to real benchmarks + designer self-play.
