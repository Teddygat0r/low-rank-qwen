#!/bin/bash
# Run a Python command of this repository on one GPU, without a server.
#   sbatch -p background --time=00:20:00 slurm/python.sbatch scripts/fidelity.py adaptive-r16-greedy
#   sbatch -p background --time=00:05:00 slurm/python.sbatch -m pytest tests/test_sglang_kernels.py
#SBATCH --job-name=lrq-python
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python "$@"
