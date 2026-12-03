# SpatialGym

**An OpenEnv RL environment for agentic spatial reasoning, built on a reproduction of SpatialClaw (NeurIPS 2026).**

SpatialClaw shows that a VLM agent reasons about 3D space better when it acts by writing Python into a persistent
kernel full of perception tools, instead of answering directly or calling tools through JSON. The paper is
training-free and ends with: *"A promising direction for future work is to apply reinforcement learning to improve
tool selection, coding of geometric operations, and error recovery within the agent loop."*
SpatialGym is the environment for doing exactly that.

| Piece | Where |
|---|---|
| Reproduction of SpatialClaw Table 2 (Gemma4-31B, MindCube + MMSI) | [`REPRO.md`](REPRO.md), [`repro/`](repro/) |
| The environment (OpenEnv server, client, playground) | [`env/`](env/) |
| GRPO training with TRL (Qwen3.5-4B, LoRA) | [`train/`](train/) |
| Results tables (generated from the run files) | [`results/summary.md`](results/summary.md) |

## Reproduction verdict: verified

Self-hosted Gemma-4-31B FP8 with the paper's serving settings and config, 200-sample subsets
(details, deviations and every run's logs: [`REPRO.md`](REPRO.md)):

| Benchmark | No-tool (paper) | SpatialClaw (paper) |
|---|---|---|
| MindCube | 59.0 (57.5) | **73.5** (72.8) |
| MMSI | 36.0 (37.9) | **53.7** (51.3) |

## The environment

- **Code as action.** Each step is one Python cell in a sandboxed, persistent kernel (AST check, restricted builtins,
  per-cell timeout, process isolation), as in SpatialClaw.
- **Tools like the paper's.** `depth(i)`, `points(i)`, `to_world(i, pts)`, `segment(i, text)` (masks carry no
  identity, like SAM3), in `oracle`, `noisy` or `none` mode.
- **Active perception.** `look(turn, elevation, distance)` renders a new view and costs reward. SpatialClaw's agent
  can only analyse the frames it is given.
- **Exact ground truth.** A dependency-free numpy ray tracer renders every view with exact depth and instance ids;
  scenes are procedurally generated, so there is no data to leak and no limit on episodes.
- **Six task families.** Paired distances, egocentric direction pairs, closest object, counting two shapes under
  occlusion with look-alikes, camera rotation between two views (pose hidden), and three real-height comparisons.
  Every question passes margin checks so the answer is never near a decision boundary.
- **Guess-resistant scoring.** Products of relative accuracies, pairs that must both be right, free-form names.
- **Curriculum.** Levels 0-3 add objects, occluding walls, look-alike objects and tool noise.
- **Self-play.** A designer policy writes scenes as JSON. A verifier accepts a scene only if it is physically valid
  *and* the scripted expert can solve it through the agent tools; the designer is rewarded when the solver fails on
  scenes that pass. ([`env/spatialgym/designer.py`](env/spatialgym/designer.py))

## Baselines (192 episodes each, same seeds; mean score per level)

| Agent | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| Guessing from the question text | 0.11 | 0.07 | 0.05 | 0.10 |
| Gemma-4-31B (paper backbone, thinking) | 0.72 | 0.63 | 0.67 | 0.54 |
| Scripted expert (tools only) | 0.99 | 0.90 | 0.95 | 0.90 |

Gemma-4-31B uses on average 2.8 of its 12 steps and 0.7 of its 6 camera moves: it answers early instead of gathering
evidence, which is what it loses on at the occlusion-heavy levels (counting at L3: 0.12; direction pairs at L3: 0.00).
Full per-family tables: [`results/summary.md`](results/summary.md).

## Training: GRPO on Qwen3.5-4B (LoRA r32, 8-step budget)

75 GRPO steps (TRL `environment_factory`, levels 0-2) raised the mean score on the held-out eval seeds from
**0.12 to 0.35** (192 episodes each, levels 0-3, all six families better):

| Model | L0 | L1 | L2 | L3 | Answered in budget |
|---|---|---|---|---|---|
| Qwen3.5-4B base | 0.12 | 0.12 | 0.12 | 0.11 | 34 / 192 |
| + GRPO, step 75 | 0.46 | 0.32 | 0.27 | 0.34 | 132 / 192 |

Most of the gain is learning to finish: the base model runs out of its 8 cells without calling `answer()` in 82% of
episodes. When the base model does answer, it scores 0.69 against 0.50 for the trained one, because it mostly answers
the easy questions. Adapter: `anugrah55/spatialgym-qwen3.5-4b-grpo`; runs: `runs/eval-step75-8steps/`.

### Continued training from step 75 (same 192 eval episodes)

| Run | Change | Score after +25 / +50 / +75 / +100 steps | Best vs step 75, paired on the same seeds |
|---|---|---|---|
| Round 2 | no KL penalty | 0.356 / 0.294 / stopped | −0.052 ± 0.043 at +50 |
| v5a | KL 0.04, truncated rollouts masked, lr 5e-6 | 0.340 / 0.318 / 0.332 / 0.351 | +0.005 ± 0.041 |
| v5b | KL 0.02, masked, lr 1e-5 | 0.370 / 0.369 / 0.321 / 0.322 | +0.024 ± 0.046 |
| v5c | masked only, lr 5e-6 | 0.303 / 0.357 / 0.311 / 0.310 | +0.011 ± 0.042 |
| v5d | from the base model, KL 0.02 + masked | stopped near step 45: never learned to finish | – |

No continued run moves the eval score beyond noise (largest paired gain z = 0.5; round 2's drop z = −1.2). The
training logs are clearer than the eval: without KL, rollouts grew (15% → 45% truncated) and policy entropy fell
(0.57 → 0.31), the start of a collapse; with KL 0.02-0.04 entropy stayed roughly flat. Masking truncated rollouts
blocks learning from scratch, because the truncation penalty is the signal that teaches the base model to answer in
time. The 4B policy plateaus near 0.35 while the scripted expert reaches 0.94 with the same tools, so the remaining
headroom is in perception and geometry, not in the environment. Adapters: `anugrah55/spatialgym-qwen3.5-4b-grpo-v4`,
`-v5a` ... `-v5d`; evals: `runs/eval-v4-ckpts/`, `runs/eval-v5a/` ... `runs/eval-v5c/`.

## Quick start

```bash
cd env && uv venv && uv pip install -e .
PYTHONPATH=. uvicorn server.app:app --port 8000      # OpenEnv API + playground at http://localhost:8000/
python -m spatialgym.agent --model google/gemma-4-31B-it:parasail --levels 2 --per-family 4 --out runs/x.jsonl
```

Or with Docker (pinned versions from `env/uv.lock`; `openenv validate env` passes):

```bash
docker build -t spatialgym env && docker run -p 8000:8000 spatialgym
```

```python
import asyncio
from env.client import SpatialGymEnv
from env.models import SpatialGymAction

async def main():
    env = await SpatialGymEnv.from_docker_image("spatialgym")   # starts and stops the container for you
    r = await env.reset(seed=7, level=2, family="rotation")
    r = await env.step(SpatialGymAction(code="answer({'direction': 'left', 'degrees': 30})"))
    print(r.reward, r.done)
    await env.close()

asyncio.run(main())
```

End-to-end check against any running server: `SPATIALGYM_URL=http://127.0.0.1:8000 python env/tests/test_client_e2e.py`.

## Known limitations

- **Counting can be partly solved without fusing views.** "Take the largest per-view count over several look()s"
  works whenever one viewpoint sees every counted object, which is common in these scene sizes (found in a
  Qwen3.5-4B baseline trace). Requiring that no reachable viewpoint sees them all was tried and rejected: almost
  every scene has such a viewpoint, so the generator could not produce level-3 counting tasks.

AI disclosure: built with Claude Code.
