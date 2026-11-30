"""SpatialGym episode logic, independent of any serving framework.

    env = SpatialGymCore()
    obs = env.reset(seed=0, level=1)            # obs["text"], obs["images"] (base64 PNG)
    obs = env.step("print(len(views))")         # one Python cell per step
    obs = env.step("answer(2.5)")               # obs["done"], obs["reward"], obs["info"]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from .kernel import TOOLS_DOC, EpisodeSpec, Kernel, encode_png
from .render import render
from .scenes import SceneSpec, sample_scene
from .tasks import FAMILIES, Task

LEVELS = {
    0: dict(scene=SceneSpec(n_objects=4, n_walls=0), tools="oracle"),
    1: dict(scene=SceneSpec(n_objects=5, n_walls=1), tools="noisy"),
    2: dict(scene=SceneSpec(n_objects=7, n_walls=2, min_gap=0.3), tools="noisy"),
    3: dict(scene=SceneSpec(n_objects=8, n_walls=3, min_gap=0.25, radius=3.2), tools="noisy"),
}


import os as _os


@dataclass
class Budget:
    max_steps: int = int(_os.environ.get("SPATIALGYM_MAX_STEPS", "12"))
    max_looks: int = 6
    look_cost: float = 0.02
    step_cost: float = 0.01


def sample_task(seed: int, level: int, family: Optional[str] = None, max_tries: int = 200):
    rng = np.random.default_rng(seed)
    cfg = LEVELS[level]
    # The family is fixed on the first draw: re-drawing it on every retry would over-weight families that
    # never reject. One draw per retry is kept so that seeds map to the same scenes as earlier runs.
    fams = [family] if family else list(FAMILIES)
    fam = None
    for _ in range(max_tries):
        k = int(rng.integers(len(fams)))
        fam = fam or fams[k]
        try:
            scene = sample_scene(rng, cfg["scene"])
        except RuntimeError:
            continue
        task = FAMILIES[fam](rng, scene, level)
        if task is not None:
            return scene, task
    raise RuntimeError(f"could not sample a valid task (family={family}, level={level})")


class SpatialGymCore:
    def __init__(self, budget: Budget = Budget(), cell_timeout: float = 20.0):
        self.budget = budget
        self.cell_timeout = cell_timeout
        self.kernel: Optional[Kernel] = None
        self.task: Optional[Task] = None
        self.done = True

    # ------------------------------------------------------------------
    def reset(self, seed: Optional[int] = None, level: int = 1, family: Optional[str] = None,
              tools: Optional[str] = None) -> Dict[str, Any]:
        self.close()
        seed = int(np.random.SeedSequence().entropy % (2**31)) if seed is None else int(seed)
        self.seed, self.level = seed, int(level)
        scene, task = getattr(self, "sample_fn", sample_task)(seed, self.level, family)
        self.scene, self.task = scene, task
        self.tools = tools or LEVELS[self.level]["tools"]
        known = [None if (task.hidden_pose and i > 0) else
                 {"turn": 0.0 if i == 0 else None, "elevation": None, "distance": None}
                 for i in range(len(task.initial_views))]
        # exact pose of view 0 (the reference frame for look())
        c0 = task.initial_views[0]
        rel = c0.eye - c0.target
        dist0 = float(np.linalg.norm(rel))
        el0 = float(np.degrees(np.arcsin(rel[1] / dist0)))
        known[0] = {"turn": 0.0, "elevation": round(el0, 2), "distance": round(dist0, 2)}
        for i in range(1, len(known)):
            if known[i] is not None:
                c = task.initial_views[i]
                r = c.eye - c.target
                known[i] = {"turn": round(float(np.degrees(np.arctan2(r[0], r[2]))), 2),
                            "elevation": round(float(np.degrees(np.arcsin(r[1] / np.linalg.norm(r)))), 2),
                            "distance": round(float(np.linalg.norm(r)), 2)}
        spec = EpisodeSpec(scene=scene, cameras=task.initial_views, known_pose=known, tools=self.tools,
                           max_looks=self.budget.max_looks, seed=seed, base_elevation=el0, base_distance=dist0)
        self.kernel = Kernel(spec, timeout=self.cell_timeout)
        self.steps = 0
        self.done = False
        self.history: List[Dict[str, Any]] = []
        imgs = [encode_png(render(scene, c).rgb) for c in task.initial_views]
        pose_note = ("The camera pose of view 1 is NOT given." if task.hidden_pose else
                     "View 0 is the reference for look(): turn=0.")
        text = (
            "You are a spatial-reasoning agent. Solve the task by writing ONE Python cell per step; "
            "the cell runs in a persistent kernel and you see its printed output, errors and any images "
            "you show(). Finish by calling answer(...).\n\n"
            f"{TOOLS_DOC}\n"
            f"Tools mode: {self.tools}. Budget: {self.budget.max_steps} steps, {self.budget.max_looks} look() calls. "
            f"Each look costs {self.budget.look_cost} reward and each step after the first costs "
            f"{self.budget.step_cost}.\n{pose_note}\n\n"
            f"You start with {len(imgs)} view(s) (attached).\n\nTASK: {task.question}\n"
            f"ANSWER FORMAT: {task.answer_format}"
        )
        return {"text": text, "images": imgs, "done": False, "reward": 0.0,
                "info": {"seed": seed, "level": self.level, "family": task.family, "tools": self.tools}}

    # ------------------------------------------------------------------
    def step(self, code: str) -> Dict[str, Any]:
        if self.done or self.kernel is None:
            raise RuntimeError("episode is over; call reset()")
        self.steps += 1
        res = self.kernel.run(code)
        n_looks = len(res.get("looks", []))
        parts = []
        if res.get("stdout"):
            parts.append(f"[stdout]\n{res['stdout']}")
        if res.get("error"):
            parts.append(f"[error]\n{res['error']}")
        new_imgs = res.get("new_view_images", [])
        if new_imgs:
            parts.append(f"[new views] {len(new_imgs)} new view(s) rendered and attached; you now have "
                         f"{res.get('n_views')} views.")
        images = new_imgs + res.get("images", [])
        if res.get("images"):
            parts.append(f"[shown] {len(res['images'])} image(s) attached.")
        reward, info = 0.0, {"step": self.steps, "looks": n_looks}
        if res.get("answered"):
            score = self.task.score(res["answer"])
            reward = score - self.budget.look_cost * n_looks - self.budget.step_cost * (self.steps - 1)
            self.done = True
            info.update(score=score, answer=res["answer"], ground_truth=self.task.gt, family=self.task.family)
            parts.append("[answer received] episode finished.")
        elif self.steps >= self.budget.max_steps:
            reward = -self.budget.look_cost * n_looks - self.budget.step_cost * (self.steps - 1)
            self.done = True
            info.update(score=0.0, answer=None, ground_truth=self.task.gt, family=self.task.family,
                        truncated=True)
            parts.append("[budget exhausted] no answer submitted; episode finished.")
        else:
            left = self.budget.max_steps - self.steps
            parts.append(f"[budget] {left} steps and {self.budget.max_looks - n_looks} looks left.")
            if left == 1:
                parts.append("[warning] Your NEXT cell is the LAST one: it must call answer(...) with your best "
                             "estimate, or the episode ends with no score.")
        self.history.append({"code": code, "stdout": res.get("stdout"), "error": res.get("error")})
        if self.done:
            self.close()
        return {"text": "\n".join(parts) or "(no output)", "images": images, "done": self.done,
                "reward": float(reward), "info": info}

    def close(self):
        if self.kernel is not None:
            self.kernel.close()
            self.kernel = None
