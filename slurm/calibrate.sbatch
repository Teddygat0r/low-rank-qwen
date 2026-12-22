#!/bin/bash
# Record calibration statistics of the dense model. Arguments go to scripts/calibrate.py.
#   sbatch -p background --time=00:20:00 slurm/calibrate.sbatch --sources wiki+chat --out artifacts/stats/general.pt
#SBATCH --job-name=lrq-calibrate
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
python scripts/calibrate.py "$@"
