"""Gradio playground for SpatialGym: play an episode by hand or watch the scripted expert."""

from __future__ import annotations

import base64
import io

import gradio as gr
from PIL import Image

try:
    from ..spatialgym import SpatialGymCore
    from ..spatialgym.expert import expert_cells
    from ..spatialgym.tasks import FAMILIES
except ImportError:
    from spatialgym import SpatialGymCore
    from spatialgym.expert import expert_cells
    from spatialgym.tasks import FAMILIES

EXAMPLE = '''# Variables persist between cells. Try:
masks = segment(0, "cube")
print([m["pixels"] for m in masks])
i = look(120, 35, 8)        # orbit the camera 120 degrees, costs 0.02 reward
show(i)
'''

INTRO = """\
# SpatialGym
**Agentic spatial reasoning in procedurally generated 3D scenes**: an OpenEnv RL environment built on a reproduction
of *SpatialClaw* (NeurIPS 2026). The agent acts by writing Python into a persistent kernel (SpatialClaw's
code-as-action interface) with depth, point-map and segmentation tools, and can **move the camera** with
`look()`. Every answer is graded against exact ground truth from the renderer; scoring is built so that
guessing earns almost nothing.

Start an episode, write a cell, press **Run cell**. Or press **Run scripted expert** to watch the reference solver.
The OpenEnv API (`/reset`, `/step`, `/ws`, `/schema`) is served by this same Space.
"""


def _imgs(b64s):
    return [Image.open(io.BytesIO(base64.b64decode(b))) for b in b64s]


def new_episode(level, family, seed, tools, state):
    if state is not None:
        state.close()
    env = SpatialGymCore()
    fam = None if family == "random" else family
    s = None if seed in (None, "", -1) else int(seed)
    obs = env.reset(seed=s, level=int(level), family=fam, tools=None if tools == "default" else tools)
    task = env.task
    head = (f"**Task ({task.family}, level {level}, seed {obs['info']['seed']}, tools {obs['info']['tools']})**\n\n"
            f"{task.question}\n\n*Answer format:* `{task.answer_format}`")
    return env, head, _imgs(obs["images"]), "Episode started. Views are on the left.", 0.0, "running"


def run_cell(code, state, gallery):
    if state is None or state.kernel is None:
        return state, gallery, "Start a new episode first.", None, "no episode"
    o = state.step(code)
    gallery = list(gallery or []) + _imgs(o["images"])
    status = "done" if o["done"] else "running"
    text = o["text"]
    if o["done"]:
        i = o["info"]
        text += f"\n\nscore={i.get('score')}  answer={i.get('answer')}  ground truth={i.get('ground_truth')}"
    return state, gallery, text, round(o["reward"], 3), status


def run_expert(state, gallery):
    if state is None or state.kernel is None:
        return state, gallery, "Start a new episode first.", None, "no episode", ""
    t = state.task
    cells = expert_cells(t.family, t.meta, t.question)
    out, code_shown = [], ""
    for c in cells:
        code_shown = c.split("'''\n", 1)[-1] if "def all_objects" in c else c
        state, gallery, text, reward, status = run_cell(c, state, gallery)
        out.append(text)
        if status == "done":
            break
    body = code_shown.split("return found\n", 1)[-1].strip()
    return state, gallery, "\n\n".join(out), reward, status, body


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="SpatialGym") as demo:
        gr.Markdown(INTRO)
        state = gr.State(None)
        with gr.Row():
            level = gr.Dropdown([0, 1, 2, 3], value=2, label="Level")
            family = gr.Dropdown(["random"] + list(FAMILIES), value="count", label="Task family")
            seed = gr.Number(value=7, precision=0, label="Seed (-1 = random)")
            tools = gr.Dropdown(["default", "oracle", "noisy", "none"], value="default", label="Tools")
            start = gr.Button("New episode", variant="primary")
        task_md = gr.Markdown()
        with gr.Row():
            with gr.Column(scale=5):
                gallery = gr.Gallery(label="Views and shown images", columns=2, height=520)
            with gr.Column(scale=5):
                code = gr.Code(EXAMPLE, language="python", label="Python cell", lines=14)
                with gr.Row():
                    run = gr.Button("Run cell", variant="primary")
                    expert = gr.Button("Run scripted expert")
                feedback = gr.Textbox(label="Kernel feedback", lines=10)
                with gr.Row():
                    reward = gr.Number(label="Reward")
                    status = gr.Textbox(label="Status")
        expert_code = gr.Code(label="Expert program (last cell)", language="python", lines=8)
        start.click(new_episode, [level, family, seed, tools, state], [state, task_md, gallery, feedback, reward, status])
        run.click(run_cell, [code, state, gallery], [state, gallery, feedback, reward, status])
        expert.click(run_expert, [state, gallery], [state, gallery, feedback, reward, status, expert_code])
    return demo
