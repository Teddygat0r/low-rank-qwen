#!/bin/bash
# Ask one configuration the same questions as the others, greedily, to compare with `scripts/same_answers.py compare`.
#   sbatch -p background --time=00:07:00 slurm/same_answers.sbatch dense-mtp3 gsm8k:1000 aime:64x4096 long:16x1000
# Set AGAIN=1 to ask everything a second time (saved as <label>-again), PROFILE="32x1024 256x1024" to record the kernels
# at these points (scripts/server_profile.py; with PROFILE_ARGS=--cpu also what the CPU does), and SPEED="32 256" to
# time these numbers of requests with 1024-token prompts (scripts/throughput.py). Without texts it does only the last
# two.
#SBATCH --job-name=lrq-same
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

# SGLang only lets an admin start a recording: a one-time key for this server, which listens on 127.0.0.1 only.
export SGLANG_ADMIN_API_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
SGLANG_ARGS="${SGLANG_ARGS:-} --admin-api-key $SGLANG_ADMIN_API_KEY"
start_server "$1"
if [ $# -gt 1 ]; then
    python scripts/same_answers.py --out-dir "${OUT_DIR:-results}" ask --port "$PORT" --label "$1" "${@:2}"
fi
if [ $# -gt 1 ] && [ -n "${AGAIN:-}" ]; then
    python scripts/same_answers.py --out-dir "${OUT_DIR:-results}" ask --port "$PORT" --label "$1-again" "${@:2}"
fi
if [ -n "${PROFILE:-}" ]; then
    python scripts/server_profile.py --port "$PORT" --label "$1" --text aime --points $PROFILE ${PROFILE_ARGS:-} \
        --out-dir "${OUT_DIR:-results}"
fi
if [ -n "${SPEED:-}" ]; then
    python scripts/throughput.py --port "$PORT" --label "$1" --text aime --batch-sizes $SPEED --contexts 1024 \
        --out-dir "${OUT_DIR:-results}"
fi
