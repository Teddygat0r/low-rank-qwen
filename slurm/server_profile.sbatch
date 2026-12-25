#!/bin/bash
# Record the GPU kernels of a decode step inside the server.
#   sbatch -p background --time=00:07:00 slurm/server_profile.sbatch adaptive-u12-rebasis-bf16-w8
#SBATCH --job-name=lrq-profile
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

# SGLang only lets an admin start a recording: a one-time key for this server, which listens on 127.0.0.1 only.
export SGLANG_ADMIN_API_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
SGLANG_ARGS="${SGLANG_ARGS:-} --admin-api-key $SGLANG_ADMIN_API_KEY"
start_server "$1"
python scripts/server_profile.py --port "$PORT" --label "$1" "${@:2}"
