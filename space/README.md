---
title: SpatialGym
emoji: 🧊
colorFrom: indigo
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
license: other
license_name: all-rights-reserved
license_link: https://github.com/anugrah55/spatialgym/blob/main/LICENSE
tags:
  - openenv
  - reinforcement-learning
  - spatial-reasoning
  - vision-language-model
---

# SpatialGym

An [OpenEnv](https://github.com/huggingface/openenv) RL environment for **agentic spatial reasoning** in
procedurally generated 3D scenes, built on a reproduction of
*SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning* (NeurIPS 2026).

- **Code as action** (SpatialClaw's interface): every step is one Python cell in a persistent, sandboxed kernel.
- **Perception tools** like the paper's: `depth`, `points`, `to_world`, `segment` (oracle / noisy / off).
- **Active perception**: `look(turn, elevation, distance)` renders a new camera view at a reward cost.
- **Exact rewards**: a numpy ray tracer gives exact ground truth; every question passes margin checks.
- **Guess-resistant scoring**: paired questions, products of relative accuracies, free-form names.
- **Curriculum**: levels 0-3 add objects, occluding walls, look-alike objects and tool noise.
- **Self-play**: a designer policy can write scenes; a verifier accepts them only if a scripted expert can solve them.

The page at `/` is a playground. The OpenEnv API is served at `/reset`, `/step`, `/state`, `/schema`, `/ws`.

```python
from spatialgym_env import SpatialGymEnv, SpatialGymAction  # this repo's client.py / models.py

with SpatialGymEnv(base_url="https://<this-space>.hf.space").sync() as env:
    r = env.reset(seed=0, level=2, family="count")
    r = env.step(SpatialGymAction(code="i = look(120, 40, 8); show(i)"))
    r = env.step(SpatialGymAction(code='answer({"cubes": 2, "planks": 1})'))
    print(r.reward, r.observation.info["ground_truth"])
```
