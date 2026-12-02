"""Export real eval episodes for the static explainer Space.

The environment is deterministic, so replaying an episode's recorded code cells on its seed reproduces the exact
views the model saw. For each task family we pick a held-out seed where the GRPO model succeeded and the base model
failed (plus a few failures of the trained model), replay both, check the replayed score equals the recorded one,
and write explainer/data/episodes.json with JPEG views.

    python scripts/export_explainer.py
"""

from __future__ import annotations

import base64
import io
import json
import os
import sys

os.environ.setdefault("SPATIALGYM_MAX_STEPS", "8")  # the eval budget
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "env"))

FAMILIES = ["distance", "direction_pair", "closest", "count", "rotation", "taller_pair"]
EVAL = os.path.join(ROOT, "runs", "eval-step75-8steps")


def jpeg(b64png: str, q: int = 80) -> str:
    from PIL import Image

    im = Image.open(io.BytesIO(base64.b64decode(b64png))).convert("RGB")
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return base64.b64encode(buf.getvalue()).decode()


def replay(rec: dict) -> dict:
    from spatialgym import SpatialGymCore

    env = SpatialGymCore()
    obs = env.reset(seed=rec["seed"], level=rec["level"], family=rec["family"])
    text = obs["text"]
    ep = {"question": text.split("TASK: ", 1)[1].split("\nANSWER FORMAT")[0],
          "answer_format": text.split("ANSWER FORMAT: ", 1)[1],
          "views": [jpeg(i) for i in obs["images"]], "steps": []}
    score, info = None, {}
    for cell in rec["trace"]:
        code = cell.get("code") or ""
        if not code.strip() or env.done:
            break
        out = env.step(code)
        ep["steps"].append({"reply": (cell.get("reply") or "")[:1500], "code": code[:6000],
                            "output": out["text"][:4000], "images": [jpeg(i) for i in out["images"]][:6]})
        info = out["info"]
        if out["done"]:
            score = info.get("score")
    env.close()
    ep.update(score=score, answer=info.get("answer"), ground_truth=info.get("ground_truth"),
              truncated=bool(info.get("truncated")) or score is None)
    return ep


def main():
    trained = {(r["seed"], r["level"], r["family"]): r for r in map(json.loads, open(f"{EVAL}/spatialgym.jsonl"))}
    base = {(r["seed"], r["level"], r["family"]): r for r in map(json.loads, open(f"{EVAL}/base.jsonl"))}
    picks = []
    for fam in FAMILIES:
        keys = sorted(k for k in trained if k[2] == fam)
        win = [k for k in keys if (trained[k]["score"] or 0) >= 0.8 and (base[k]["score"] or 0) < 0.3]
        win.sort(key=lambda k: (-k[1], k[0]))  # harder levels first
        if win:
            picks.append((win[0], "win"))
        lose = [k for k in keys if (trained[k]["score"] or 0) < 0.2 and trained[k].get("answer") is not None]
        if lose and fam in ("count", "direction_pair", "rotation"):
            picks.append((sorted(lose, key=lambda k: (-k[1], k[0]))[0], "loss"))
    episodes, mismatches = [], 0
    for key, kind in picks:
        item = {"seed": key[0], "level": key[1], "family": key[2], "kind": kind, "models": {}}
        for name, src in (("GRPO step 75", trained), ("Qwen3.5-4B base", base)):
            rec = src[key]
            ep = replay(rec)
            want = rec["score"] if rec.get("answer") is not None else None
            if (ep["score"] if not ep["truncated"] else None) != want and not (
                    ep["score"] is not None and want is not None and abs(ep["score"] - want) < 1e-6):
                mismatches += 1
                print(f"  replay mismatch {key} {name}: recorded {want} replayed {ep['score']}")
            ep["recorded_score"] = rec["score"] or 0.0
            item["models"][name] = ep
        episodes.append(item)
        print(key, kind, {m: e["recorded_score"] for m, e in item["models"].items()})
    out = os.path.join(ROOT, "explainer", "data")
    os.makedirs(out, exist_ok=True)
    json.dump({"episodes": episodes}, open(os.path.join(out, "episodes.json"), "w"))
    print(f"{len(episodes)} episodes, {mismatches} replay mismatches -> {out}/episodes.json "
          f"({os.path.getsize(os.path.join(out, 'episodes.json')) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
