#!/bin/bash
# Let one state format finish answers that others have begun (scripts/continue_answers.py).
#   MODEL=Qwen/Qwen3.5-9B sbatch -p background --time=00:40:00 slurm/continue.sbatch dense OUT.json --problems 8 9 dense=RESULT.json
#SBATCH --job-name=lrq-continue
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
config=$1 out=$2
shift 2
start_server "$config"
python scripts/continue_answers.py --model "$MODEL" --port "$PORT" --out "$out" "$@"
