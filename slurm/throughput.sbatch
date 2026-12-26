#!/bin/bash
# Serve one configuration and measure its decode throughput; extra arguments go to scripts/throughput.py.
#   sbatch -p background --time=00:10:00 slurm/throughput.sbatch dense
#   sbatch -p background --time=00:10:00 slurm/throughput.sbatch state_pca-r16
#   GRID=1 MAX_BATCH=512 MEM_FRACTION=0.85 GSM8K=200 sbatch -p background --time=00:15:00 slurm/throughput.sbatch vllm-bf16 \
#       --batch-sizes 1 8 32 128 256 512 --contexts 128 4096
# With $GRID set, every job keeps its results in a folder of its own, results/speed/<job>/ (scripts/speed_table.py), or in
# results/$GRID_FOLDER/<job>/: use one folder per model.
# Set $LABEL to save the results under another name, for example when $SGLANG_ARGS changes something.
# With $GSM8K set, it also answers that many GSM8K problems, to see whether the server computes the right thing.
#SBATCH --job-name=lrq-throughput
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

out=results${GRID:+/${GRID_FOLDER:-speed}/$SLURM_JOB_ID}
start_server "$1"
python scripts/throughput.py --port "$PORT" --engine "$ENGINE" --label "${LABEL:-$1}" --out-dir "$out" "${@:2}"
if [ -n "${GSM8K:-}" ]; then
    python scripts/bench.py --port "$PORT" --label "${LABEL:-$1}" --out-dir "$out" "gsm8k:$GSM8K"
fi
