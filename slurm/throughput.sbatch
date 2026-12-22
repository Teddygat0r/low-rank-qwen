#!/bin/bash
# Serve one configuration with SGLang and measure its decode throughput.
#   sbatch -p background --time=00:10:00 slurm/throughput.sbatch dense
#   sbatch -p background --time=00:10:00 slurm/throughput.sbatch state_pca-r16
#SBATCH --job-name=lrq-throughput
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

start_server "$1"
python scripts/throughput.py --port "$PORT" --label "$1" "${@:2}"
