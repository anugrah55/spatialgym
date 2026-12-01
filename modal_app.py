"""SpatialGym GPU jobs on Modal (training + evaluation).

    modal run modal_app.py::train --run-id grpo-v4 --train-args "--model Qwen/Qwen3.5-4B ..."
    modal run modal_app.py::evaluate --run-id eval-v4 --adapter anugrah55/spatialgym-qwen3.5-4b-grpo

Needs a Modal secret named "huggingface" with HF_TOKEN (private repos, pushing checkpoints).
Outputs (logs, eval jsonl) go to the Modal volume "spatialgym-runs" and to the HF dataset anugrah55/spatialgym-runs.
"""

import os
import subprocess

import modal

ROOT = os.path.dirname(os.path.abspath(__file__))
ART_REPO = "anugrah55/spatialgym-runs"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl")
    .pip_install("trl[vllm]", "peft", "datasets", "pillow", "numpy", "openai", "huggingface_hub>=1.0",
                 "openenv-core[core]>=0.3.0")
    .pip_install("flash-linear-attention")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(os.path.join(ROOT, "env"), "/work/env", ignore=[".venv", "**/__pycache__"])
    .add_local_dir(os.path.join(ROOT, "train"), "/work/train")
)
vol = modal.Volume.from_name("spatialgym-runs", create_if_missing=True)
app = modal.App("spatialgym", image=image)
SECRETS = [modal.Secret.from_name("huggingface")]


def _sh(cmd: str, log: str) -> int:
    print(f"$ {cmd}", flush=True)
    with open(log, "a") as f:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/work")
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
        return p.wait()


def _upload(out: str, run_id: str):
    # never upload a token: redact first, refuse if anything is left
    subprocess.run(f"grep -rlE 'hf_[A-Za-z0-9]{{20,}}' {out} | xargs -r sed -i -E "
                   f"'s/hf_[A-Za-z0-9]{{20,}}/<REDACTED_HF_TOKEN>/g'", shell=True)
    if subprocess.run(f"grep -rqE 'hf_[A-Za-z0-9]{{20,}}' {out}", shell=True).returncode == 0:
        print("token still present; not uploading")
        return
    subprocess.run(f"find {out} -name '*.safetensors' -delete; rm -rf {out}/checkpoint-*", shell=True)
    subprocess.run(f"hf upload {ART_REPO} {out} runs/{run_id} --repo-type dataset --commit-message 'modal {run_id}'",
                   shell=True)


@app.function(gpu="A100-80GB", timeout=24 * 3600, secrets=SECRETS, volumes={"/runs": vol})
def train(run_id: str, train_args: str, max_steps_env: int = 8):
    out = f"/runs/{run_id}"
    os.makedirs(out, exist_ok=True)
    os.environ["SPATIALGYM_MAX_STEPS"] = str(max_steps_env)
    rc = _sh(f"python train/grpo_spatialgym.py --output-dir {out} {train_args}", f"{out}/train.log")
    vol.commit()
    _upload(out, run_id)
    return rc


@app.function(gpu="A100-80GB", timeout=6 * 3600, secrets=SECRETS, volumes={"/runs": vol})
def evaluate(run_id: str, base_model: str = "Qwen/Qwen3.5-4B", adapter: str = "", adapter_revision: str = "",
             levels: str = "0,1,2,3", per_family: int = 8, max_steps_env: int = 8, conc: int = 24):
    out = f"/runs/{run_id}"
    os.makedirs(out, exist_ok=True)
    os.environ["SPATIALGYM_MAX_STEPS"] = str(max_steps_env)
    lora = ""
    if adapter:
        rev = f"--revision {adapter_revision}" if adapter_revision else ""
        _sh(f"hf download {adapter} {rev} --local-dir /work/adapter --exclude 'completions/*'", f"{out}/eval.log")
        lora = "--enable-lora --max-lora-rank 64 --lora-modules spatialgym=/work/adapter"
    server = subprocess.Popen(
        f"vllm serve {base_model} --served-model-name base --max-model-len 65536 --gpu-memory-utilization 0.85 "
        f"--enable-auto-tool-choice --tool-call-parser qwen3_coder --limit-mm-per-prompt '{{\"image\": 40}}' {lora} "
        f"> {out}/vllm.log 2>&1", shell=True)
    import time
    import urllib.request

    for _ in range(180):
        try:
            urllib.request.urlopen("http://localhost:8000/v1/models", timeout=5)
            break
        except Exception:
            time.sleep(10)
    else:
        server.kill()
        raise RuntimeError("vLLM did not start; see vllm.log")
    for model in ["base"] + (["spatialgym"] if adapter else []):
        _sh(f"cd /work/env && python -m spatialgym.agent --model {model} --base-url http://localhost:8000/v1 "
            f"--api-key none --tool-calling --no-thinking --levels {levels} --per-family {per_family} "
            f"--concurrency {conc} --max-tokens 4096 --temperature 0.6 --out {out}/{model}.jsonl", f"{out}/eval.log")
    server.kill()
    vol.commit()
    _upload(out, run_id)
