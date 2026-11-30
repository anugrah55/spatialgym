"""In-context designer-vs-solver self-play.

Each round the designer model sees its previous scenes with their verdicts and the solver's scores, and writes
a new scene meant to beat the solver while staying fair (the scripted expert must solve it). The log records
how the solver's success on designed scenes moves compared with random level-3 scenes.

    python -m spatialgym.selfplay --designer google/gemma-4-31B-it:parasail \
        --solver Qwen/Qwen3.5-9B:deepinfra --rounds 30 --out runs/selfplay.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .agent import run_episode
from .core import SpatialGymCore
from .designer import DESIGNER_PROMPT, verify_and_score


def history_text(hist, k=12):
    lines = []
    for h in hist[-k:]:
        lines.append(f"- round {h['round']}: family={h.get('family')} verdict={h['verdict']} "
                     f"solver={h.get('solver_scores')} reason={h.get('reason', '')[:120]}\n  design={h['design'][:600]}")
    return "\n".join(lines) or "(no rounds yet)"


def main():
    from openai import OpenAI

    ap = argparse.ArgumentParser()
    ap.add_argument("--designer", required=True)
    ap.add_argument("--solver", required=True)
    ap.add_argument("--base-url", default="https://router.huggingface.co/v1")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--n-solver", type=int, default=2)
    ap.add_argument("--solver-reasoning", default=None)
    ap.add_argument("--designer-reasoning", default="high")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    client = OpenAI(base_url=a.base_url, api_key=os.environ["HF_TOKEN"], timeout=600)

    def solver(factory, seed):
        r = run_episode(factory, client, a.solver, seed, 3, None, None, 8192, 0.6, a.solver_reasoning)
        if "error" in r:  # an API failure must never count as the designer beating the solver
            raise RuntimeError(f"solver episode failed: {r['error'][:200]}")
        return r.get("score", 0.0)

    hist = []
    if os.path.exists(a.out):
        hist = [json.loads(line) for line in open(a.out)]
    with open(a.out, "a") as f:
        for rnd in range(len(hist), a.rounds):
            prompt = (DESIGNER_PROMPT + "\n\nYour previous rounds (learn from them: rejected = broke a rule, "
                      "unfair = the expert failed too, high solver scores = too easy):\n" + history_text(hist))
            kw = dict(model=a.designer, messages=[{"role": "user", "content": prompt}], max_tokens=8192,
                      temperature=0.9)
            if a.designer_reasoning:
                kw["reasoning_effort"] = a.designer_reasoning
            t0 = time.time()
            design = client.chat.completions.create(**kw).choices[0].message.content or ""
            try:
                res = verify_and_score(design, solver=solver, n_solver=a.n_solver, seed=900_000 + rnd)
            except RuntimeError as e:
                print(f"round {rnd}: solver error, round skipped: {e}", flush=True)
                continue
            rec = {"round": rnd, "design": design.strip()[-3000:], **res, "seconds": round(time.time() - t0, 1)}
            hist.append(rec)
            f.write(json.dumps(rec, default=str) + "\n")
            f.flush()
            print(f"round {rnd}: {res['verdict']:<9} family={res.get('family')} reward={res.get('reward')} "
                  f"solver={res.get('solver_scores')} {res.get('reason', '')[:80]}", flush=True)


if __name__ == "__main__":
    main()
