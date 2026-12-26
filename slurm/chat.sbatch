#!/bin/bash
# Serve one configuration with SGLang and hold long multi-turn chats with it.
#   sbatch -p background --time=00:30:00 slurm/chat.sbatch adaptive-r8-rotate --facts 32
# The first argument is a configuration as for bench.sbatch; the rest goes to scripts/chat.py.
#SBATCH --job-name=lrq-chat
#SBATCH --gres=gpu:1
#SBATCH -o slurm-%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

# Streaming sessions keep a request's recurrent state between turns. From reading its code, two
# things in SGLang 0.5.10 can silently corrupt that state (avoided here, not reproduced):
#  * The overlap scheduler feeds a finished reply's last token once more, which a recurrent
#    state cannot undo.
#  * A session request that does not fit into the current prefill batch gets its state slot
#    freed while the session still uses it. The large prefill budget makes every batch fit.
SGLANG_ARGS="--enable-streaming-session --disable-overlap-schedule"
SGLANG_ARGS+=" --chunked-prefill-size 65536 --max-prefill-tokens 65536"
SGLANG_ARGS+=" --linear-attn-prefill-backend triton"  # SGLang trusts FlashInfer's kernel only up to 32768 tokens
start_server "$1"
python scripts/chat.py --port "$PORT" --label "$1" "${@:2}"
