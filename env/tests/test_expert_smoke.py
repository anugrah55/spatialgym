"""Smoke test of scoring: the scripted expert (agent tools only) should solve level-1 tasks in every family.

    cd env && .venv/bin/python tests/test_expert_smoke.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main():
    from spatialgym import SpatialGymCore
    from spatialgym.core import sample_task
    from spatialgym.expert import expert_cells
    from spatialgym.tasks import FAMILIES

    scores = {}
    for fam in FAMILIES:
        seed = 777
        _, task = sample_task(seed, 1, fam)
        env = SpatialGymCore()
        env.reset(seed=seed, level=1, family=fam)
        out = None
        for cell in expert_cells(fam, task.meta, task.question):
            out = env.step(cell)
            if out["done"]:
                break
        env.close()
        scores[fam] = out["info"].get("score", 0.0) if out else 0.0
        print(f"{fam:15s} score={scores[fam]:.2f} answer={out['info'].get('answer')} truth={out['info'].get('ground_truth')}")
    mean = sum(scores.values()) / len(scores)
    print(f"mean {mean:.2f}")
    assert mean >= 0.75, "the expert should solve most level-1 tasks"
    print("EXPERT SMOKE OK")


if __name__ == "__main__":
    main()
