#!/bin/bash
# Record how many directions a model's recurrent states need: artifacts/spectra/<model>.pt.
#   sbatch -p background --time=00:15:00 slurm/spectra.sbatch Qwen/Qwen3.5-27B
#SBATCH --job-name=lrq-spectra
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

export MODEL=${1:-Qwen/Qwen3.5-4B}
start_server record-spectra
python scripts/record_spectra.py --port "$PORT" --model "$MODEL"
