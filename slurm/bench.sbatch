#!/bin/bash
# Serve one configuration with SGLang and run benchmarks against it, in one job.
#   sbatch -p background --time=00:20:00 slurm/bench.sbatch dense gsm8k:1000 mmlu:500
#   sbatch -p background --time=00:20:00 slurm/bench.sbatch state_pca-r16 gsm8k:1000
# The first argument is `dense` or the name of a basis in artifacts/bases/; the rest goes to
# scripts/bench.py. Set LABEL to save the results under another name.
#SBATCH --job-name=lrq-bench
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

start_server "$1"
python scripts/bench.py --port "$PORT" --label "${LABEL:-$1}" "${@:2}"
