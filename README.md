# RLVR Rollout Lab

Does prioritizing mixed-reward prompts change the diversity of correct solutions in Countdown? This project compares uniform sampling, reward filtering and adaptive allocation at a fixed rollout budget.

The verifier enumerates valid expression trees for each prompt. Paired evaluation measures pass@k and the fraction of distinct solutions recovered by each checkpoint. See the [research protocol](RESEARCH.md) for the allocation rules and controls.

## Setup

Use Python 3.10–3.12 and a CUDA-compatible PyTorch installation for training.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
```

## Training and evaluation

The default model is Qwen2.5-0.5B-Instruct. Each batch produces one on-policy LoRA update. The sweep varies group size across three seeds. Pass `--revision` to pin a model checkpoint.

```bash
python -m run --eval-only --eval-count 32 --eval-draws 32 --out runs/base
python -m run --steps 50 --group 4 --budget 16 --save-rollouts --out runs/train
python -m run --eval-only --adapter runs/train/adapter --eval-split test --eval-count 128 --eval-draws 64 --out runs/test
```

## Allocation and loss ablations

```bash
python sweep.py --dry-run --include-components
python sweep.py --steps 50 --root runs/components --include-components
python -m analyze runs/components --out summary.csv
```

The group size sets the number of completions per prompt. Pilot allocation requires an even group size of at least four and a response budget divisible by twice the group size. The run logs track generated tokens separately from response counts.
