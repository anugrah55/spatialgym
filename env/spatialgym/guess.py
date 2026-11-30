"""Guessing baselines: how much reward does an agent get without looking at anything?

Each guesser answers from the question text alone (names it can read, a plausible number). This is
the floor the scoring has to keep near zero.
"""

import collections
import json
import random
import re
import sys

from .core import sample_task
from .tasks import FAMILIES


def guess(task, rng):
    q = task.question
    names = re.findall(r"the ((?:red|blue|green|yellow|purple|orange|cyan|pink|white|black|brown) "
                       r"(?:cube|sphere|cylinder|plank))", q)
    f = task.family
    if f == "distance":
        return [rng.uniform(0.5, 5.5), rng.uniform(0.5, 5.5)]  # format-aware guess
    if f == "count":
        return {k: rng.randint(1, 3) for k in task.gt}
    if f == "closest":
        cols = ["red", "blue", "green", "yellow", "purple", "orange", "cyan", "pink", "white", "black", "brown"]
        return f"{rng.choice(cols)} {rng.choice(['cube', 'sphere', 'cylinder', 'plank'])}"
    if f == "rotation":
        return {"degrees": rng.uniform(20, 170), "direction": rng.choice(["clockwise", "counterclockwise"])}
    if f == "direction_pair":
        return {n: rng.choice(["front-left", "front-right", "back-left", "back-right"]) for n in names[2:4]}
    if f == "taller_pair":
        keys = list(task.gt)
        return {k: rng.choice(k.split(" vs ")) for k in keys}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    rng = random.Random(0)
    out = collections.defaultdict(list)
    for fam in FAMILIES:
        for lv in (0, 2):
            for s in range(n):
                _, t = sample_task(70_000 + s, lv, fam)
                out[fam].append(t.score(guess(t, rng)))
    print(json.dumps({k: round(sum(v) / len(v), 3) for k, v in out.items()}, indent=1))
