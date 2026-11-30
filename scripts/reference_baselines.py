"""Scripted expert and guessing baselines on the same eval seeds as spatialgym.agent (50_000 + 1000*level + i)."""
import json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "env"))
from spatialgym import SpatialGymCore
from spatialgym.core import sample_task
from spatialgym.expert import expert_cells
from spatialgym.guess import guess
from spatialgym.tasks import FAMILIES

if __name__ == "__main__":
    per = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "baselines")
    env, rng = SpatialGymCore(), random.Random(0)
    with open(f"{out}/scripted-expert.jsonl", "w") as fe, open(f"{out}/guessing.jsonl", "w") as fg:
        for lv in range(4):
            for fam in FAMILIES:
                for i in range(per):
                    seed = 50_000 + 1000 * lv + i
                    env.reset(seed=seed, level=lv, family=fam)
                    t = env.task
                    for c in expert_cells(fam, t.meta, t.question):
                        o = env.step(c)
                        if o["done"]:
                            break
                    info = o["info"]
                    fe.write(json.dumps({"seed": seed, "level": lv, "family": fam, "score": info.get("score", 0.0),
                                         "reward": o["reward"], "steps": info.get("step"), "looks": info.get("looks"),
                                         "answer": info.get("answer"), "ground_truth": info.get("ground_truth")},
                                        default=str) + "\n")
                    _, t2 = sample_task(seed, lv, fam)
                    fg.write(json.dumps({"seed": seed, "level": lv, "family": fam, "score": t2.score(guess(t2, rng)),
                                         "steps": 1, "looks": 0}) + "\n")
                print(lv, fam, flush=True)
