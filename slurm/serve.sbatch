#!/bin/bash
# Serve one configuration and run several measurements against it, for models that take minutes to load.
#   MODEL=moonshotai/Kimi-Linear-48B-A3B-Instruct MEM_FRACTION=0.85 sbatch -p background --time=00:20:00 slurm/serve.sbatch dense \
#       'scripts/throughput.py --label kimi-dense' 'scripts/bench.py --label kimi-dense gsm8k:200'
# Every argument after the configuration is one command line for Python; `--port` is added to it. One that fails does not
# keep the others from running, but the job fails in the end.
#SBATCH --job-name=lrq-serve
#SBATCH --gres=gpu:1
#SBATCH -o /m-coriander/coriander/%u/logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env.sh

# For scripts/server_profile.py, as in slurm/server_profile.sbatch.
export SGLANG_ADMIN_API_KEY=$(python -c "import secrets; print(secrets.token_hex(16))")
SGLANG_ARGS="${SGLANG_ARGS:-} --admin-api-key $SGLANG_ADMIN_API_KEY"
start_server "$1"
export MODEL
failed=0
for command in "${@:2}"; do
    echo "=== $command"
    read -ra words <<<"$command"
    python "${words[0]}" --port "$PORT" "${words[@]:1}" || { echo "FAILED: $command" >&2; failed=1; }
done
exit $failed
