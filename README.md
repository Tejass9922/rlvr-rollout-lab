# RLVR Rollout Lab

Does prioritizing mixed-reward prompts change the diversity of correct solutions in Countdown? See [research protocol](RESEARCH.md). No training results yet.

## Setup (Linux or WSL2, Python 3.10–3.12)

```bash
nvidia-smi
python -m venv .venv
source .venv/bin/activate
# Choose CUDA-compatible PyTorch wheel appropriate for your driver, then:
python -m pip install -r requirements.txt
python -m pytest -q
```

GPU path uses Transformers generation and LoRA, one completion backward at a time, no vLLM or second policy copy. Default is Qwen2.5-0.5B-Instruct, bf16 if supported. 12 GB RTX 4070 is the intended pilot target; 8 GB laptop may require --generation-batch 1 and smaller max-new. Fit and runtime not measured. Use a resolved model commit via --revision for confirmatory runs. Python/torch/CUDA driver and package freeze saved automatically (driver via nvidia-smi separately).

## First commands

```bash
# Frozen-policy capability probe (no training)
python -m run --eval-only --eval-count 32 --eval-draws 32 --out runs/probe
# Tiny training smoke test
python -m run --steps 3 --group 4 --budget 8 --eval-count 8 --eval-draws 4 --save-rollouts --out runs/smoke
# Preview 3 group sizes x 3 seeds, fixed response budgets
python sweep.py --dry-run
# Run the screening sweep after capability probe passes
python sweep.py --steps 50 --root runs/pilot
# Add objective and allocator component ablations
python sweep.py --steps 50 --root runs/components --include-components
python -m analyze runs/components --out summary.csv
```

Do not blindly launch every job. Benchmark 10 updates first. If all rewards zero, inspect eval-rollouts.jsonl and fix task/model/format before running the matrix. If GPU OOM, lower generation batch to 1 and response cap (keep same across arms). `--group` is independent samples per prompt, not branching within a single trajectory. For G=16 set `--budget 32` for all arms. Pilot policy requires even G>=4 and budget divisible by 2G.

## What is implemented
- Exact-arithmetic synthetic Countdown tasks, fixed non-overlapping train/dev/test/OOD, exact enumeration of canonical expression trees.
- Uniform fixed G, filtering zero-variance groups, simplified pilot-commit proxy with discarded samples accounted for.
- Controlled GRPO-style, Dr-GRPO-style and active-token objective components. Single on-policy gradient update, no clipping/KL; not faithful full paper reproduction.
- Per-step response/token budgets, active groups, reward, gradient norm, GPU memory, seconds, optional all-sampled logs, model adapters and paired evaluation (pass@k and expression-tree coverage).
- Sequential multi-seed sweep, analysis CSV at run and prompt levels, unit tests.

## Frozen evaluation of saved adapters
```bash
python -m run --eval-only --adapter runs/smoke/adapter --eval-split test --eval-count 128 --eval-draws 64 --out runs/smoke-test
```
Run the same command without `--adapter` for the frozen initial model. Match model and revision, sampling parameters and evaluation seed. Do not use test for tuning; use dev until protocol is frozen. Use separate OOD run with --eval-split ood.

