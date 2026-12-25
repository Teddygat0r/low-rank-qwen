#!/bin/bash
# Profile the state kernels of one method with Nsight Compute: results/ncu/<LABEL>.csv.
#   LABEL=ours-w8 sbatch -p background --time=00:08:00 slurm/ncu.sbatch --method ours --variant 1 --period 8
#SBATCH --job-name=lrq-ncu
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh
mkdir -p results/ncu
flops=$(printf 'smsp__sass_thread_inst_executed_op_%s_pred_on.sum,' fadd fmul ffma fadd2 fmul2 ffma2)
"${NCU:-/opt/nvidia/nsight-compute/2026.4.1/ncu}" --profile-from-start off --csv --page raw --print-units base \
    --section SpeedOfLight --section SpeedOfLight_RooflineChart --section Occupancy --section WarpStateStats \
    --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
    --metrics "${flops}dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum" \
    --log-file "results/ncu/$LABEL.csv" \
    python scripts/kernel_profile.py "$@"
wc "results/ncu/$LABEL.csv"
/usr/bin/grep -v '^"' "results/ncu/$LABEL.csv" | head -20
