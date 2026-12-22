#!/bin/bash
# Serve one configuration with SGLang and check it against the PyTorch reference.
#   sbatch -p background --time=00:15:00 slurm/check.sbatch state_pca-r16
#   sbatch -p background --time=00:15:00 slurm/check.sbatch adaptive-r16-greedy
#   sbatch -p background --time=00:15:00 slurm/check.sbatch dense --other artifacts/bases/state_pca-r16.safetensors
#SBATCH --job-name=lrq-check
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

start_server "$1"
# The reference names a fixed basis by its file.
python scripts/check_against_reference.py --port "$PORT" --served "${LOWRANK_QWEN_BASIS:-$1}" "${@:2}"
