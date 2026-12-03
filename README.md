<div align="center">

<img src="docs/assets/hero.gif" width="100%" alt="SpatialGym: an orbit around a procedurally generated level-3 scene">

### An OpenEnv RL environment where vision-language agents solve 3D spatial puzzles by writing Python, moving a camera, and earning exact, verifiable rewards.

[![OpenEnv](https://img.shields.io/badge/OpenEnv-validated-7c3aed?style=for-the-badge)](https://pypi.org/project/openenv-core/)
[![TRL GRPO](https://img.shields.io/badge/TRL-GRPO-ff9d00?style=for-the-badge)](https://github.com/huggingface/trl)
[![Reproduction](https://img.shields.io/badge/SpatialClaw_repro-verified-2ea44f?style=for-the-badge)](REPRO.md)
[![Docker](https://img.shields.io/badge/docker-ready-2496ed?style=for-the-badge&logo=docker&logoColor=white)](env/Dockerfile)

[![Explainer Space](https://img.shields.io/badge/%F0%9F%A4%97_Space-explainer-FFD21E)](https://huggingface.co/spaces/anugrah55/spatialgym)
[![Model](https://img.shields.io/badge/%F0%9F%A4%97_Model-Qwen3.5--4B_GRPO-FFD21E)](https://huggingface.co/anugrah55/spatialgym-qwen3.5-4b-grpo)
[![Runs](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-all_runs_and_logs-FFD21E)](https://huggingface.co/datasets/anugrah55/spatialgym-runs)
[![Agent trace](https://img.shields.io/badge/%F0%9F%A4%97_Dataset-agent_trace-FFD21E)](https://huggingface.co/datasets/anugrah55/spatialgym-agent-trace)
[![arXiv](https://img.shields.io/badge/arXiv-2606.13673-b31b1b)](https://arxiv.org/abs/2606.13673)
![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)

**[What it does](#-what-spatialgym-does)** · **[Why it's useful](#-why-its-useful)** · **[Use cases](#-use-cases)** ·
**[Results](#-results)** · **[Quick start](#-quick-start)** · **[API](#-tool-api)**

</div>

<br>

<table>
<tr>
<td align="center" width="25%"><h1>73.5%</h1><b>SpatialClaw on MindCube</b><br><sub>paper: 72.8% · reproduction ✅ verified</sub></td>
<td align="center" width="25%"><h1>0.12 → 0.35</h1><b>Qwen3.5-4B after 75 GRPO steps</b><br><sub>same 192 held-out episodes</sub></td>
<td align="center" width="25%"><h1>∞</h1><b>episodes, exact ground truth</b><br><sub>procedural scenes, nothing to leak</sub></td>
<td align="center" width="25%"><h1>0.94</h1><b>scripted expert, same tools</b><br><sub>the headroom is real</sub></td>
</tr>
</table>

> [!NOTE]
> [SpatialClaw](https://arxiv.org/abs/2606.13673) (NeurIPS 2026) shows that VLM agents reason about 3D space far better when
> they act by **writing Python** against perception tools. The paper is training-free and ends with: *"A promising
> direction for future work is to apply reinforcement learning to improve tool selection, coding of geometric
> operations, and error recovery within the agent loop."* **SpatialGym is the environment for that RL.** We also
> [reproduced the paper's central claim](#reproduction-spatialclaw-table-2) before building on it.

---

## 🎬 Watch an agent find what's hidden

<p align="center">
  <img src="docs/assets/episode_count.gif" width="100%" alt="Replay of a real level-3 counting episode: the trained agent writes Python cells, calls look() to move the camera around occluding walls, and answers exactly">
</p>

<p align="center"><sub>
A real held-out episode, replayed exactly (level 3, seed 53000). <b>The task:</b> count the spheres and planks in a scene
where walls hide some of them. The GRPO-trained Qwen3.5-4B calls <code>look()</code> five times to walk the camera
around the walls, finds a brown sphere that view 0 cannot see, and answers <code>{"spheres": 3, "planks": 1}</code>:
score 1.00. The untrained model, on the same scene, answers 4 spheres: score 0.00.
</sub></p>

---

## 🧊 What SpatialGym does

**In one sentence:** it hands an AI agent a 3D scene that it can only see through a camera and query through Python
tools, asks a spatial question whose answer the environment knows *exactly*, and rewards the agent for getting it
right while spending as few steps and camera moves as possible.

```mermaid
sequenceDiagram
    autonumber
    participant A as 🤖 Agent (any VLM)
    participant E as 🧊 SpatialGym server
    participant K as 🐍 Sandboxed kernel
    A->>E: reset(seed, level, family)
    E-->>A: the question + view 0 (two views for rotation tasks)
    loop one Python cell per step, within the cell budget
        A->>E: step(code)
        E->>K: run the cell (AST-checked, state persists)
        K-->>E: printed output, errors, new views from look()
        E-->>A: observation = text + images
    end
    A->>E: a cell that calls answer(...)
    E-->>A: reward = score − 0.02 × looks − 0.01 × (cells − 1)
```

The reward is simple and fully verifiable, with no human labels and no LLM judge:

```math
r \;=\; \underbrace{\text{score}(\text{answer},\ \text{ground truth})}_{\in\,[0,\,1]} \;-\; 0.02\, n_{\text{look}} \;-\; 0.01\,(n_{\text{cells}}-1)
```

### The action: one Python cell

The agent's action is code, as in SpatialClaw. Variables persist between cells, so the agent can build up evidence
step by step. This is a real cell an agent could write for a distance task:

```python
# where is everything? lift every pixel of view 0 into world coordinates
P = to_world(0, points(0))                         # H x W x 3, metres, floor at y = 0
cyl = segment(0, "black cylinder")[0]["mask"]      # one mask per visible instance
cube = segment(0, "blue cube")[0]["mask"]
a, b = P[cyl].mean(0), P[cube].mean(0)
print(round(float(np.hypot(*(a - b)[[0, 2]])), 2))  # floor distance between the two centres
```

### The tools (exactly what the agent gets back)

<table>
<tr>
<th align="center"><code>views[0]</code></th>
<th align="center"><code>depth(0)</code></th>
<th align="center"><code>segment(0, "sphere")</code></th>
<th align="center"><code>to_world(0, points(0))</code></th>
<th align="center"><code>look(turn=120)</code></th>
</tr>
<tr>
<td><img src="docs/assets/tool_rgb.png" width="160" alt="RGB view"></td>
<td><img src="docs/assets/tool_depth.png" width="160" alt="depth map"></td>
<td><img src="docs/assets/tool_segment.png" width="160" alt="segmentation masks"></td>
<td><img src="docs/assets/tool_world.png" width="160" alt="top-down world-frame point cloud"></td>
<td><img src="docs/assets/tool_look.png" width="160" alt="new view from look()"></td>
</tr>
<tr>
<td><sub>the image the agent starts with</sub></td>
<td><sub>metric depth in metres (noisy from level 1)</sub></td>
<td><sub>one mask per visible instance, <b>no identity</b>: the same object in two views is not linked</sub></td>
<td><sub>every pixel lifted to world coordinates, seen from above. The black wedges are what the walls hide.</sub></td>
<td><sub>a brand-new rendered view, for 0.02 reward</sub></td>
</tr>
</table>

<sub>Generated from the kernel's own tool session (`scripts/make_readme_assets.py`), so these are the exact arrays an
agent receives, noise included.</sub>

### An active camera: the agent decides where to look

<table>
<tr>
<td width="44%"><img src="docs/assets/camera_flight.gif" width="100%" alt="The camera flying between the poses the trained agent chose with look()"></td>
<td>

Static benchmarks hand the model a fixed set of frames. Here the agent can **move the camera**:
`look(turn, elevation, distance)` renders a new view from anywhere on an orbit around the scene, up to six times per
episode, each for a small reward cost.

So an agent has to learn **when looking pays off**, which is a skill no static benchmark can measure. The animation
flies between the exact camera poses the trained agent chose in the episode above. The mini-map shows the scene
from above, with the current camera in blue and earlier viewpoints in grey.

Gemma-4-31B, the paper's backbone, uses only **0.7 camera moves per episode on average** and answers early. On
level-3 counting it scores 0.12.

</td>
</tr>
</table>

### Six task families, each with a known answer

<table>
<tr>
<td width="33%" valign="top"><img src="docs/assets/family_distance.png" width="100%" alt="distance task scene"><br><b>📏 Distances</b><br><sub>"What is the distance in metres between the black cylinder and the cyan plank, and between the purple sphere and the yellow sphere?"<br><i>Scored by the product of two relative accuracies.</i></sub></td>
<td width="33%" valign="top"><img src="docs/assets/family_direction_pair.png" width="100%" alt="direction task scene"><br><b>🧭 Egocentric directions</b><br><sub>"Standing at the red plank, facing the cyan cylinder: is the orange plank front-left, front-right, back-left or back-right of you? And the green cylinder?"<br><i>Both must be right (guessing: 1/16).</i></sub></td>
<td width="33%" valign="top"><img src="docs/assets/family_closest.png" width="100%" alt="closest object task scene"><br><b>🎯 Closest object</b><br><sub>"Which object is closest to the black plank, centre to centre, on the floor?"<br><i>Free-form object name, with a margin so it is never a tie.</i></sub></td>
</tr>
<tr>
<td valign="top"><img src="docs/assets/family_count.png" width="100%" alt="counting task scene"><br><b>🔢 Counting under occlusion</b><br><sub>"How many spheres and how many cubes are there in the whole scene? Some may be hidden from the first view."<br><i>Both counts exact. Look-alikes from level 2.</i></sub></td>
<td valign="top"><img src="docs/assets/family_rotation.png" width="100%" alt="rotation task: two views"><br><b>🔄 Camera rotation</b><br><sub>"The camera orbited the scene between view 0 and view 1. By how many degrees, and clockwise or counterclockwise?"<br><i>Direction × relative accuracy. The pose of view 1 is hidden.</i></sub></td>
<td valign="top"><img src="docs/assets/family_taller_pair.png" width="100%" alt="height comparison task scene"><br><b>📐 Real heights</b><br><sub>"Which is taller in the real world, not in the image: the blue cube or the yellow plank? (plus two more pairs)"<br><i>All three must be right (guessing: 1/8).</i></sub></td>
</tr>
</table>

Every question passes margin checks when it is generated (distance ratios, angle margins, a 1.2× height gap), so no
answer sits on a decision boundary.

### A curriculum that gets genuinely hard

| <img src="docs/assets/level_0.png" width="190" alt="level 0"> | <img src="docs/assets/level_1.png" width="190" alt="level 1"> | <img src="docs/assets/level_2.png" width="190" alt="level 2"> | <img src="docs/assets/level_3.png" width="190" alt="level 3"> |
|:-:|:-:|:-:|:-:|
| **Level 0**: 4 objects, exact tools | **Level 1**: 5 objects, 1 wall, noisy tools | **Level 2**: 7 objects, 2 walls, look-alikes¹ | **Level 3**: 8 objects, 3 walls, smaller gaps |

Shapes come in cubes, spheres, cylinders and planks, in 11 colours. Grey walls are obstacles, never objects. Noisy
tools add a per-view depth scale error, per-pixel depth noise and thinned masks. ¹ In counting tasks from level 2, two
objects of the counted shape often share a colour, so they can only be told apart by position.

### Self-play: an LLM designs scenes, a verifier keeps it honest

A designer model writes new scenes as JSON. A **verifier** accepts a scene only if it is physically valid *and* the
scripted expert can solve it through the agent's own tools. The designer is rewarded when the solver fails on scenes
that pass, so it pushes for hard-but-fair scenes instead of impossible ones
([`designer.py`](env/spatialgym/designer.py), [`selfplay.py`](env/spatialgym/selfplay.py)).

---

## 💡 Why it's useful

- **It targets a real weakness.** Frontier VLMs are still poor at 3D spatial reasoning. Gemma-4-31B, answering
  directly, gets 59% on MindCube and 36% on MMSI-Bench in our runs. SpatialClaw shows that code plus tools helps,
  but trains nothing. SpatialGym is the missing training ground.
- **The rewards are verifiable.** The generator knows every object's exact position, size and colour, so every
  answer is checked exactly. That makes it a clean fit for RL with verifiable rewards (RLVR), with no reward model
  to hack.
- **Data is unlimited and can't leak.** Every seed is a new scene and question, so nothing can be memorised from
  pretraining. Eval seeds (50,000+) and training seeds (1,000,000+) never overlap.
- **It tests skills static benchmarks can't:** active perception (where and when to look), multi-step tool use,
  error recovery inside a persistent kernel, and spending a budget wisely.
- **It's cheap and runs anywhere.** The renderer is pure numpy, about half a second per view on a laptop CPU, with
  no GPU, simulator or dataset download needed. Only the policy needs a GPU.
- **It's diagnostic.** Scores split by family and level show *which* skill fails. Gemma-4-31B is fine at closest
  object and collapses on level-3 direction pairs (0.00).
- **It won't saturate.** Difficulty knobs, tool noise and self-play scene design keep the ceiling well above
  today's models: 0.35 for the trained 4B, 0.64 for Gemma-31B, 0.94 for the expert.

<details>
<summary><b>SpatialGym next to the static benchmarks it complements</b></summary>

| | MindCube / MMSI-Bench | SpatialGym |
|---|---|---|
| Data | fixed sets of real images | unlimited procedural scenes |
| Ground truth | human annotation | exact, from the generator |
| Agent can move the camera | no | yes, `look()` |
| Built for RL training | no | yes: OpenEnv server, TRL `environment_factory` |
| Reward | accuracy | score minus step and look costs |
| Real-world photos | **yes** | **no** (synthetic, flat-shaded) |
| Cost to run | dataset download | CPU only |

The honest trade-off: SpatialGym's scenes are synthetic. It is a training and diagnostic ground for the *reasoning
and tool-use loop*, and the static benchmarks remain the test of real-image transfer.
</details>

---

## 🧭 Use cases

| | Use case | How | Status |
|---|---|---|---|
| 🏋️ | **RL post-training of VLM agents** (GRPO, PPO) | TRL `environment_factory`, one environment per rollout | ✅ done here: 0.12 → 0.35 |
| 📊 | **Benchmarking a VLM's spatial tool use** | `python -m spatialgym.agent --model …` on fixed eval seeds | ✅ 5 agents compared |
| 👀 | **Studying active perception** | tune look cost and budget, then measure looks against accuracy | ✅ measured for Gemma and Qwen |
| 🪜 | **Curriculum and difficulty research** | levels 0-3, oracle or noisy tools | ✅ trained on mixed levels |
| 🧪 | **Robustness to imperfect perception** | `tools="noisy"` (depth bias and noise, thinned masks) or `"none"` | ✅ built in |
| 🎨 | **Self-play scene generation** | a designer LLM plus an expert verifier | 🧪 implemented, small pilot (4 rounds) |
| 📝 | **Demonstrations for SFT** | the scripted expert scores 0.94 using only agent tools; its cells can seed imitation | 🧪 supported, not run |
| 🔬 | **Reproducing code-as-action agents** | the same interface as SpatialClaw, in a controlled world | ✅ paper reproduced |
| 🎓 | **Teaching and demos** | a Gradio playground: play an episode by hand, or watch the expert | ✅ `env/server/playground.py` |

---

## 📈 Results

### Agents on SpatialGym

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart_agents_dark.png">
  <img src="docs/assets/chart_agents_light.png" width="92%" alt="Mean score of five agents on 192 held-out episodes">
</picture>
</p>

<details>
<summary><b>Per-level scores</b></summary>

| Agent | L0 | L1 | L2 | L3 | Notes |
|---|---|---|---|---|---|
| Guessing from the question text | 0.11 | 0.07 | 0.05 | 0.10 | format-aware guessing |
| Qwen3.5-4B, untrained (8 cells) | 0.12 | 0.12 | 0.12 | 0.11 | answers in only 34 of 192 episodes |
| **Qwen3.5-4B + GRPO, 75 steps (8 cells)** | **0.46** | **0.32** | **0.27** | **0.34** | answers in 132 of 192 |
| Gemma-4-31B, thinking (12 cells) | 0.72 | 0.63 | 0.67 | 0.54 | 2.8 cells and 0.7 looks on average |
| Scripted expert, agent tools only | 0.99 | 0.90 | 0.95 | 0.90 | the tasks are solvable |

Per-family tables: [`results/summary.md`](results/summary.md).
</details>

### Training with GRPO

```mermaid
flowchart LR
    P["prompt row<br/>seed · level · family<br/>question + view 0"] --> R["8 rollouts<br/>Qwen3.5-4B + LoRA<br/>(vLLM, colocated)"]
    R -- "run_python tool calls" --> E["SpatialGym<br/>one env per rollout"]
    E -- "reward" --> G["group-relative<br/>advantages"]
    G --> U["LoRA r32 update<br/>TRL GRPOTrainer"]
    U -.->|next batch| R
```

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart_training_dark.png">
  <img src="docs/assets/chart_training_light.png" width="92%" alt="Eval score of every checkpoint against total GRPO steps">
</picture>
</p>

**What we learned**, including the parts that didn't work:

1. **75 steps take the score from 0.12 to 0.35**, and all six families improve. Most of the gain is *learning to
   finish*: the untrained model runs out of cells without answering in 82% of episodes.
2. **Without a KL penalty, training starts to collapse.** Rollouts grew longer (15% → 45% truncated) and policy
   entropy fell from 0.57 to 0.31. A KL penalty of 0.02-0.04 holds entropy roughly flat.
3. **Then it plateaus.** No continued run beats step 75 beyond noise, in a paired comparison on the same seeds
   (best: +0.024 ± 0.046). The expert's 0.94 with the same tools says the headroom is in perception and geometry
   skill, not in the environment.
4. **Masking truncated rollouts blocks learning from scratch.** The truncation penalty *is* the signal that teaches
   the base model to answer in time.

<details>
<summary><b>Every run, checkpoint by checkpoint</b></summary>

| Run | Change | +25 / +50 / +75 / +100 steps after step 75 | Best vs step 75, paired |
|---|---|---|---|
| Round 2 | no KL penalty | 0.356 / 0.294 / stopped | −0.052 ± 0.043 |
| v5a | KL 0.04, truncated rollouts masked, lr 5e-6 | 0.340 / 0.318 / 0.332 / 0.351 | +0.005 ± 0.041 |
| v5b | KL 0.02, masked, lr 1e-5 | 0.370 / 0.369 / 0.321 / 0.322 | +0.024 ± 0.046 |
| v5c | masked only, lr 5e-6 | 0.303 / 0.357 / 0.311 / 0.310 | +0.011 ± 0.042 |
| v5d | from the base model, KL 0.02 + masked | stopped near step 45: never learned to finish | – |

Adapters: [`anugrah55/spatialgym-qwen3.5-4b-grpo`](https://huggingface.co/anugrah55/spatialgym-qwen3.5-4b-grpo) (step 75)
and `-v4`, `-v5a` … `-v5d`. Evals and training logs: [`anugrah55/spatialgym-runs`](https://huggingface.co/datasets/anugrah55/spatialgym-runs).
</details>

### Reproduction: SpatialClaw, Table 2

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/chart_repro_dark.png">
  <img src="docs/assets/chart_repro_light.png" width="92%" alt="Paper vs reproduction on MindCube and MMSI-Bench">
</picture>
</p>

> [!IMPORTANT]
> **Verdict: verified.** We self-hosted Gemma-4-31B in FP8 with the paper's own vLLM launcher settings and its unchanged
> model config, on 200-sample subsets. Multi-step code beats the no-tool baseline by **+14.5** points on MindCube
> (paper +15.3) and **+17.7** on MMSI-Bench (paper +13.4). Every number is within about one standard error of the paper.
> The single-pass and structured tool-call columns were not run. MMSI with SpatialClaw covers 188 of 200 samples.
> Details, deviations and every run's logs, failed ones included: [`REPRO.md`](REPRO.md).

---

## 🏗️ Architecture

```mermaid
flowchart LR
    subgraph GEN["🎲 generator"]
        direction TB
        SC["procedural scene<br/>4 shapes × 11 colours<br/>walls · look-alikes"] --> TK["task + question<br/>margin-checked answer"]
    end
    subgraph ENV["🧊 SpatialGym server · OpenEnv · FastAPI + WebSocket"]
        direction TB
        RT["numpy ray tracer<br/>RGB · exact depth · instance ids"] --> KN["sandboxed Python kernel<br/>depth · points · to_world · segment · look"] --> SCR["scorer<br/>score − look and cell costs"]
    end
    GEN --> ENV
    TRL["TRL GRPOTrainer<br/>environment_factory"] <--> ENV
    VLM["any VLM agent<br/>vLLM · HF router · OpenAI API"] <--> ENV
    UI["Gradio playground<br/>for humans"] <--> ENV
    DES["designer LLM<br/>self-play"] -- "scene JSON" --> VER{"verifier: valid<br/>and expert-solvable?"}
    VER -- "accepted" --> ENV
```

<details>
<summary><b>Repository layout</b></summary>

```text
env/                      the OpenEnv environment (pip install -e env)
  spatialgym/
    render.py             dependency-free numpy ray tracer: RGB, exact depth, instance ids
    scenes.py             procedural scene generator
    tasks.py              six task families, margin checks, guess-resistant scorers
    kernel.py             sandboxed persistent kernel and the agent's tools
    core.py               episodes, curriculum levels, budget, reward
    expert.py             scripted expert that uses only the agent's tools
    agent.py              run any OpenAI-compatible VLM on the eval seeds
    designer.py           self-play: scene designer, verifier
  server/                 FastAPI app (OpenEnv) + Gradio playground
  client.py, models.py    OpenEnv client and typed actions/observations
  tests/                  end-to-end client test, expert scoring smoke test
  Dockerfile, uv.lock     pinned, `openenv validate` passes
train/grpo_spatialgym.py  GRPO with TRL environment_factory (LoRA)
repro/                    SpatialClaw reproduction scripts and pinned environments
explainer/                the static explainer Space
scripts/                  results tables, README assets, trace export
docs/assets/              everything you see in this README
```
</details>

---

## 🚀 Quick start

**Run the environment** (OpenEnv API plus playground at <http://localhost:8000/>):

```bash
git clone https://github.com/anugrah55/spatialgym && cd spatialgym/env
uv venv && uv pip install -e .
PYTHONPATH=. uvicorn server.app:app --port 8000
```

**Or with Docker** (pinned versions from `env/uv.lock`; `openenv validate env` passes):

```bash
docker build -t spatialgym env && docker run -p 8000:8000 spatialgym
```

**Talk to it from Python**, here letting OpenEnv start and stop the container for you (run from the repo root):

```python
import asyncio
from env.client import SpatialGymEnv
from env.models import SpatialGymAction

async def main():
    env = await SpatialGymEnv.from_docker_image("spatialgym")
    r = await env.reset(seed=7, level=2, family="rotation")
    print(r.observation.text)                     # tools, budget and the question
    r = await env.step(SpatialGymAction(code="answer({'degrees': 30, 'direction': 'clockwise'})"))
    print(r.reward, r.done)
    await env.close()

asyncio.run(main())
```

**Evaluate any VLM** behind an OpenAI-compatible endpoint (vLLM, the HF router, …) on the fixed eval seeds:

```bash
cd env && python -m spatialgym.agent --model <model> --base-url <url> --api-key <key> \
    --tool-calling --levels 0,1,2,3 --per-family 8 --out ../runs/my_model.jsonl
```

**Train with GRPO**, simplified from [`train/grpo_spatialgym.py`](train/grpo_spatialgym.py), which defines
`build_dataset` and `SpatialGymToolEnv` (the full script handles images, LoRA and checkpoints):

```python
from peft import LoraConfig
from trl import GRPOConfig, GRPOTrainer

trainer = GRPOTrainer(
    model="Qwen/Qwen3.5-4B",
    args=GRPOConfig(use_vllm=True, vllm_mode="colocate", num_generations=8,
                    max_tool_calling_iterations=8, beta=0.02, learning_rate=1e-5),
    train_dataset=build_dataset(1600, levels=[0, 1, 1, 2]),  # question + first view(s), one row per seed
    environment_factory=SpatialGymToolEnv,                   # reset() / run_python() tool / get_reward()
    peft_config=LoraConfig(r=32, lora_alpha=64, target_modules="all-linear", task_type="CAUSAL_LM"),
)
trainer.train()
```

**Check it works**: `python env/tests/test_client_e2e.py` (add `SPATIALGYM_URL=http://127.0.0.1:8000` to test a
running container) and `python env/tests/test_expert_smoke.py`.

---

## 🧰 Tool API

| Call | Returns |
|---|---|
| `views` | list of RGB images (numpy uint8, H×W×3) the agent has so far |
| `look(turn, elevation=25, distance=6.5)` | renders a **new** view orbiting the scene centre (elevation 5-60°, distance 3-12 m) and returns its index. Costs 0.02 reward. |
| `pose(i)` | `{"turn", "elevation", "distance"}` of view *i*, or `None` if hidden |
| `depth(i)` | H×W metric depth along the view axis, `inf` for sky |
| `points(i)` | H×W×3 camera-frame 3D points (x right, y up, z forward) |
| `to_world(i, pts)` | camera-frame points of a known-pose view mapped to the world frame (y up, floor at y = 0) |
| `segment(i, text)` | one `{"label", "mask", "pixels"}` per visible object matching colour and/or shape words, with no identity across views |
| `show(*items)` | attach up to 4 images to the next observation |
| `answer(value)` | submit and end the episode |

The kernel is sandboxed: an AST check, restricted builtins, a per-cell timeout and process isolation. Only `numpy`,
`math`, `itertools`, `collections`, `heapq`, `statistics`, `functools` and `json` can be imported.

---

## ⚠️ Known limitations

- **Synthetic scenes.** Flat-shaded primitives on a tiled floor. Transfer to real images is not shown here.
- **Counting can be partly shortcut.** "Take the largest per-view count over several looks" works whenever one
  viewpoint sees every counted object, which is common at these scene sizes. Requiring that no viewpoint sees them all
  made the generator fail on level 3, so the shortcut is documented rather than removed.
- **Small-scale RL.** One 4B model, about 175 GRPO steps at most. The plateau near 0.35 could move with larger
  models, longer training or SFT warm-starts, none of which were tested.
- **Self-play is a pilot**, run for 4 rounds.

---

<div align="center">

**Built on** [SpatialClaw](https://github.com/NVlabs/SpatialClaw) ·
[OpenEnv](https://pypi.org/project/openenv-core/) · [TRL](https://github.com/huggingface/trl) ·
[vLLM](https://github.com/vllm-project/vllm) · GPU time from Hugging Face and [Lor](https://mirendil.com/news/meet-lor/) hackathon credits

Made for the [NeurIPS 2026 ML Intern Reproductions](https://huggingface.co/Neurips-2026-MLIntern-Repro) hackathon.

<sub>AI disclosure: built with Claude Code.</sub>

</div>
