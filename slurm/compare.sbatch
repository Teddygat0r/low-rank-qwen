#!/bin/bash
# One state format on one model: decode speed, then accuracy on 1,000 GSM8K problems.
#   sbatch -p background --time=00:15:00 slurm/compare.sbatch Qwen/Qwen3.5-4B sinkstate
#   MEM_FRACTION=0.78 sbatch -p background --time=00:20:00 slurm/compare.sbatch Qwen/Qwen3.5-27B dense
# Results land in results/compare/<model>/; `fastrebase` needs artifacts/spectra/<model>.pt
# (slurm/spectra.sbatch), `leapquant` the environment built by scripts/setup_leapquant.sh.
#SBATCH --job-name=lrq-compare
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

export MODEL=$1
out="results/compare/${MODEL##*/}"
start_server "$2"
python scripts/throughput.py --port "$PORT" --label "$2" --out-dir "$out"
python scripts/bench.py --port "$PORT" --label "$2" --out-dir "$out" "gsm8k:${PROBLEMS:-1000}"
