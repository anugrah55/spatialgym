"""GRPO a small VLM inside SpatialGym with TRL's environment_factory.

The policy acts through one tool, ``run_python(code)``, which runs a cell in the
episode's persistent kernel and returns kernel feedback plus any new images
(look() views, show() images) as multimodal tool content. Reward is the
environment's own episode reward (task score minus look/step costs).

    accelerate launch train/grpo_spatialgym.py --model Qwen/Qwen3.5-4B --max-steps 200
"""

from __future__ import annotations

import argparse
import base64
import io
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "env"))

from spatialgym import Budget, SpatialGymCore  # noqa: E402
from spatialgym.render import render  # noqa: E402
from spatialgym.core import sample_task, LEVELS  # noqa: E402
from spatialgym.kernel import TOOLS_DOC  # noqa: E402
from spatialgym.tasks import FAMILIES  # noqa: E402

TRAIN_SEED_BASE = 1_000_000  # eval uses 50_000+ (agent.py); keep them disjoint


def _img(b64: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


class SpatialGymToolEnv:
    """One instance per rollout. Public methods (except reset/get_reward) become tools."""

    def __init__(self):
        self.core = SpatialGymCore()
        self.reward = 0.0
        self.done = False
        self.n_calls = 0

    def reset(self, seed: int = 0, level: int = 1, family: str | None = None, **kwargs) -> None:
        self.core.reset(seed=int(seed), level=int(level), family=family)
        self.reward, self.done, self.n_calls = 0.0, False, 0
        return None  # the prompt (text + first view images) already lives in the dataset row

    def run_python(self, code: str) -> list:
        """
        Run one Python cell in the persistent spatial-reasoning kernel and return its output.

        Args:
            code: Python source to execute. Variables persist between calls. Call answer(...) to finish.

        Returns:
            Printed output, errors, remaining budget, and any new or shown images.
        """
        if self.done:
            return [{"type": "text", "text": "The episode is over. Do not call any more tools."}]
        self.n_calls += 1
        o = self.core.step(code)
        self.reward, self.done = float(o["reward"]), bool(o["done"])
        blocks = [{"type": "image", "image": _img(b)} for b in o["images"][:4]]
        blocks.append({"type": "text", "text": o["text"]})
        return blocks

    def get_reward(self) -> float:
        if not self.done:  # never answered: no score, small penalty for wasting the episode
            self.core.close()
            return -0.05
        return self.reward


SYSTEM = ("You solve 3D spatial reasoning tasks by calling the run_python tool. Each call runs one Python cell "
          "in a persistent kernel and returns its output and images. Gather evidence step by step and finish "
          "by calling answer(...) inside run_python.")


def build_dataset(n: int, levels, families=None, seed_base=TRAIN_SEED_BASE):
    from datasets import Dataset

    rows = []
    for i in range(n):
        level = levels[i % len(levels)]
        seed = seed_base + i
        fams = families or list(FAMILIES)  # cycle explicitly: sampling family=None over-weights rotation
        scene, task = sample_task(seed, level, fams[(i // len(levels)) % len(fams)])
        imgs = [Image.fromarray(render(scene, c).rgb) for c in task.initial_views]
        tools = LEVELS[level]["tools"]
        note = ("The camera pose of view 1 is NOT given." if task.hidden_pose else
                "View 0 is the reference for look(): turn=0.")
        max_steps = Budget().max_steps
        text = (f"{TOOLS_DOC}\nTools mode: {tools}. Budget: {max_steps} tool calls, 6 look() calls (each look costs 0.02 "
                f"reward, each call after the first costs 0.01).\n{note}\nYou start with {len(imgs)} view(s) "
                f"(attached, in order).\n\nTASK: {task.question}\nANSWER FORMAT: {task.answer_format}")
        rows.append({"prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                     "images": imgs, "seed": seed, "level": level, "family": task.family})
    return Dataset.from_list(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--n-prompts", type=int, default=2000)
    ap.add_argument("--levels", default="0,1,1,2")
    ap.add_argument("--max-steps", type=int, default=200)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--max-completion-length", type=int, default=6144)
    ap.add_argument("--max-tool-iters", type=int, default=10)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--output-dir", default="outputs/grpo-spatialgym")
    ap.add_argument("--push-to", default=None, help="HF model repo to push checkpoints to")
    ap.add_argument("--vllm-gpu-mem", type=float, default=0.35)
    ap.add_argument("--save-steps", type=int, default=50)
    ap.add_argument("--lora-r", type=int, default=64, help="0 = full fine-tune")
    ap.add_argument("--seed-offset", type=int, default=0, help="shift training seeds (fresh prompts on resume)")
    ap.add_argument("--init-adapter", default=None, help="HF repo of a LoRA adapter to continue training from")
    ap.add_argument("--beta", type=float, default=0.0, help="KL penalty to the reference policy")
    ap.add_argument("--mask-truncated", action="store_true",
                    help="no gradient from completions cut off at max length (they never answer)")
    a = ap.parse_args()

    from trl import GRPOConfig, GRPOTrainer

    ds = build_dataset(a.n_prompts, [int(x) for x in a.levels.split(",")], seed_base=TRAIN_SEED_BASE + a.seed_offset)
    cfg = GRPOConfig(
        output_dir=a.output_dir,
        use_vllm=True,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=a.vllm_gpu_mem,
        chat_template_kwargs={"enable_thinking": a.thinking},
        max_completion_length=a.max_completion_length,
        max_tool_calling_iterations=a.max_tool_iters,
        num_generations=a.num_generations,
        per_device_train_batch_size=a.batch,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type="constant",
        max_steps=a.max_steps,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        log_completions=True,
        save_steps=a.save_steps,
        report_to=["trackio"] if os.environ.get("TRACKIO") else [],
        push_to_hub=bool(a.push_to),
        hub_model_id=a.push_to,
        hub_strategy="every_save",
        temperature=1.0,
        beta=a.beta,
        mask_truncated_completions=a.mask_truncated,
    )
    peft_config = None
    model = a.model
    if a.init_adapter:
        import torch
        from huggingface_hub import snapshot_download
        from peft import PeftModel
        from transformers import AutoModelForImageTextToText

        base = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16)
        path = snapshot_download(a.init_adapter, ignore_patterns=["completions/*"])
        model = PeftModel.from_pretrained(base, path, is_trainable=True)
        print(f"[train] continuing from adapter {a.init_adapter}", flush=True)
    elif a.lora_r > 0:
        from peft import LoraConfig

        peft_config = LoraConfig(r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0,
                                 target_modules="all-linear", task_type="CAUSAL_LM")
    if a.init_adapter:  # the processor still comes from the base model
        from transformers import AutoProcessor

        cfg_proc = AutoProcessor.from_pretrained(a.model)
    else:
        cfg_proc = None
    trainer = GRPOTrainer(model=model, processing_class=cfg_proc, train_dataset=ds, args=cfg, environment_factory=SpatialGymToolEnv,
                          peft_config=peft_config)
    trainer.train()
    trainer.save_model(a.output_dir)
    if a.push_to:
        trainer.push_to_hub()


if __name__ == "__main__":
    main()
