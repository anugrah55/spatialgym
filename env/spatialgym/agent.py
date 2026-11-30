"""Run an OpenAI-compatible VLM as a SpatialGym agent (baselines + trace collection).

    python -m spatialgym.agent --model google/gemma-4-31B-it:parasail --levels 0,2 --per-family 10 \
        --out runs/gemma31b.jsonl

Reads HF_TOKEN (Hugging Face Inference Providers router) unless --base-url/--api-key say otherwise.
Each line of --out is one episode: config, every model reply and cell, kernel feedback, reward.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import re
import time
from typing import Any, Dict, List

SYSTEM = (
    "You solve 3D spatial reasoning tasks by writing Python. Every reply must contain your reasoning and "
    "then exactly ONE fenced code block:\n```python\n# code\n```\nThe code runs in a persistent kernel; "
    "you will see its output. Build evidence step by step (segment, depth/points, look() for new views), "
    "check intermediate results, and call answer(...) only when confident. Never call answer() and look() "
    "in the same cell if you still need to inspect the new view."
)

CODE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    blocks = CODE_RE.findall(text or "")
    return blocks[-1].strip() if blocks else None


def _content(text: str, images: List[str]) -> List[Dict[str, Any]]:
    parts: List[Dict[str, Any]] = [{"type": "text", "text": text}]
    for b64 in images:
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    return parts


def run_episode(env_factory, client, model: str, seed: int, level: int, family: str, tools: str | None,
                max_tokens: int, temperature: float, reasoning_effort: str | None) -> Dict[str, Any]:
    env = env_factory()
    obs = env.reset(seed=seed, level=level, family=family, tools=tools)
    msgs: List[Dict[str, Any]] = [{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": _content(obs["text"], obs["images"])}]
    trace: List[Dict[str, Any]] = []
    usage = {"prompt": 0, "completion": 0, "reasoning": 0, "cost": 0.0}
    t0 = time.time()
    while True:
        kw = dict(model=model, messages=msgs, max_tokens=max_tokens, temperature=temperature)
        if reasoning_effort:
            kw["reasoning_effort"] = reasoning_effort
        for attempt in range(4):
            try:
                resp = client.chat.completions.create(**kw)
                break
            except Exception as e:  # transient provider errors
                if attempt == 3:
                    env.close()
                    return {"seed": seed, "level": level, "family": family, "error": repr(e), "trace": trace}
                time.sleep(2 * (attempt + 1))
        u = resp.usage
        if u is not None:
            usage["prompt"] += u.prompt_tokens or 0
            usage["completion"] += u.completion_tokens or 0
            det = getattr(u, "completion_tokens_details", None)
            usage["reasoning"] += (getattr(det, "reasoning_tokens", 0) or 0) if det else 0
            usage["cost"] += float(getattr(u, "cost", 0) or (u.model_extra or {}).get("cost", 0) or 0)
        reply = resp.choices[0].message.content or ""
        code = extract_code(reply)
        msgs.append({"role": "assistant", "content": reply})
        if code is None:
            code = "raise ValueError('your reply had no ```python code block; reply with exactly one')"
        obs = env.step(code)
        trace.append({"reply": reply, "code": code, "feedback": obs["text"], "n_images": len(obs["images"])})
        if obs["done"]:
            break
        msgs.append({"role": "user", "content": _content(obs["text"], obs["images"])})
    env.close()
    info = obs["info"]
    return {"seed": seed, "level": level, "family": family, "tools": tools, "model": model,
            "reward": obs["reward"], "score": info.get("score", 0.0), "answer": info.get("answer"),
            "ground_truth": info.get("ground_truth"), "steps": info.get("step"), "looks": info.get("looks"),
            "truncated": info.get("truncated", False), "usage": usage, "seconds": round(time.time() - t0, 1),
            "trace": trace}


def main():
    from openai import OpenAI

    from .core import SpatialGymCore
    from .tasks import FAMILIES

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", default="https://router.huggingface.co/v1")
    ap.add_argument("--api-key", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--levels", default="0,2")
    ap.add_argument("--families", default=",".join(FAMILIES))
    ap.add_argument("--per-family", type=int, default=10)
    ap.add_argument("--seed-base", type=int, default=50_000, help="eval seeds; training should use other seeds")
    ap.add_argument("--tools", default=None)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--reasoning-effort", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    client = OpenAI(base_url=a.base_url, api_key=a.api_key, timeout=600)
    jobs = [(a.seed_base + 1000 * lv + i, lv, fam)
            for lv in map(int, a.levels.split(",")) for fam in a.families.split(",") for i in range(a.per_family)]
    done = set()
    if os.path.exists(a.out):
        for line in open(a.out):
            r = json.loads(line)
            if "error" not in r:
                done.add((r["seed"], r["level"], r["family"]))
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} episodes to run ({len(done)} already done)")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with cf.ThreadPoolExecutor(a.concurrency) as ex, open(a.out, "a") as f:
        futs = [ex.submit(run_episode, SpatialGymCore, client, a.model, s, lv, fam, a.tools,
                          a.max_tokens, a.temperature, a.reasoning_effort) for s, lv, fam in jobs]
        for fut in cf.as_completed(futs):
            r = fut.result()
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            print(f"L{r['level']} {r['family']:<15} seed={r['seed']} score={r.get('score')} "
                  f"steps={r.get('steps')} looks={r.get('looks')} {r.get('error', '')[:80]}", flush=True)


if __name__ == "__main__":
    main()
