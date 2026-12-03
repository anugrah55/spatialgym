# Running SpatialGym GPU work on Lor VMs

How the GRPO training, checkpoint evaluations and the SpatialClaw reproduction were run on Lor (Mirendil) GPU VMs,
driven from a laptop with the `lor` CLI (`lor vm create / exec / cp / delete`). Each VM gets `/root/hf.env`
(`export HF_TOKEN=...`) copied in with `lor vm cp`, never on a command line.

| Script | Runs on | What it does |
|---|---|---|
| [`../../repro/vm_setup.sh`](../../repro/vm_setup.sh) | VM | one-time setup: a uv venv with vLLM, TRL and the fla kernels |
| [`vm_run.sh`](vm_run.sh) | VM | `vm_run.sh train` or `eval`: pulls the code from the runs dataset and runs `train/job_*.sh` |
| [`eval_ckpts.sh`](eval_ckpts.sh) | VM | serves every pushed checkpoint of an adapter repo with vLLM and evaluates each on the 192 eval episodes |
| [`stop_at.sh`](stop_at.sh) | VM | stops training once a given checkpoint step is on the Hub (a spend cap) |
| [`follow.sh`](follow.sh) | VM | after training ends: evaluate all checkpoints, then mark the VM done |
| [`metrics.py`](metrics.py) | VM | per-10-step means of reward, truncation, length, entropy and KL from a training log |
| [`lor_watchdog.py`](lor_watchdog.py) | laptop | totals spend across all VMs every 3 min, deletes finished VMs, deletes everything at a cap |

The reproduction itself uses [`../../repro/lor_repro.sh`](../../repro/lor_repro.sh), which uploads partial predictions
every 5 minutes and resumes from them, because Lor VMs occasionally dropped mid-run.
