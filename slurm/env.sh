# Common setup for the batch jobs; source it from the repository root.

# Cluster conventions: caches, temp files and HF_HOME on the shared disk.
CLUSTER_ENV="$HOME/.claude/skills/coriander-slurm/scripts/env.sh"
if [ -f "$CLUSTER_ENV" ]; then source "$CLUSTER_ENV"; fi

# The code next to this script, also in a git worktree that shares its .venv with another one.
export PYTHONPATH="$PWD/src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1             # the model and datasets are already in the shared cache
export PATH="$PWD/${VENV:-.venv}/bin:$PATH"  # SGLang compiles a few kernels at startup with the venv's ninja

# start_server CONFIG: serve $MODEL (default Qwen3.5-4B) with SGLang on this job's GPU and wait
# until it answers. CONFIG is `dense` (stock SGLang; `dense-bf16` with states
# in bfloat16 instead of float32; `dense-replay[-bf16]` with SGLang's ReplaySSM, which writes the
# states back only every few tokens), `adaptive-r<rank>-<rule>[-bf16]` (per-request
# low-rank factors; `adaptive-u16-rebasis[-bf16]` with uneven ranks that average 16), a published method (`record-spectra` only records dense states; see
# sglang_baselines/plugin.py), or the name of a basis in artifacts/bases/ (one fixed basis).
# Extra server flags go in $SGLANG_ARGS. Sets $PORT and stops the server when the job script exits. Fails if a
# low-rank state was requested but not loaded.
start_server() {
    local config=$1
    case "$config" in
    dense) ;;
    dense-bf16) SGLANG_ARGS="${SGLANG_ARGS:-} --mamba-ssm-dtype bfloat16" ;;
    dense-replay) SGLANG_ARGS="${SGLANG_ARGS:-} --enable-linear-replayssm" ;;
    dense-replay-bf16) SGLANG_ARGS="${SGLANG_ARGS:-} --enable-linear-replayssm --mamba-ssm-dtype bfloat16" ;;
    adaptive-*)
        export SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_adaptive
        export LOWRANK_QWEN_ADAPTIVE="$config"
        # Read for uneven ranks (adaptive-u...); written by scripts/calibrate_ranks.py.
        export LOWRANK_QWEN_RANKS="$PWD/artifacts/ranks/$(basename "${MODEL:-Qwen3.5-4B}").pt"
        # SGLang picks its kernels by the number format of the states and checks that it is the one in use.
        if [[ "$config" == *-bf16* || "$config" == *-int8* ]]; then SGLANG_ARGS="${SGLANG_ARGS:-} --mamba-ssm-dtype bfloat16"; fi
        # The svd rule calls a solver, which cannot be recorded into a CUDA graph.
        if [[ "$config" == *-svd ]]; then SGLANG_ARGS="${SGLANG_ARGS:-} --disable-decode-cuda-graph --disable-prefill-cuda-graph"; fi
        ;;
    record-spectra | sinkstate | fastrebase | leapquant)
        export SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_baselines
        export LOWRANK_QWEN_BASELINE="$config"
        # Written by record-spectra, read by fastrebase.
        export LOWRANK_QWEN_SPECTRA="$PWD/artifacts/spectra/$(basename "${MODEL:-Qwen3.5-4B}").pt"
        if [ "$config" = leapquant ]; then export PATH="$PWD/.venv-leapquant/bin:$PATH"; fi
        ;;
    *)
        export SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_ext
        export LOWRANK_QWEN_BASIS="$PWD/artifacts/bases/$config.safetensors"
        [ -f "$LOWRANK_QWEN_BASIS" ] || { echo "no basis file $LOWRANK_QWEN_BASIS" >&2; exit 1; }
        ;;
    esac

    PORT=$((20000 + SLURM_JOB_ID % 10000))
    local log="$TMPDIR/sglang-$SLURM_JOB_ID.log"
    python -m sglang.launch_server --model-path "${MODEL:=Qwen/Qwen3.5-4B}" --host 127.0.0.1 --port "$PORT" \
        --disable-radix-cache --max-running-requests 256 --cuda-graph-max-bs-decode 256 --mem-fraction-static "${MEM_FRACTION:-0.5}" \
        ${SGLANG_ARGS:-} \
        > >(tee "$log") 2>&1 &
    local server=$!
    trap "kill $server 2>/dev/null; wait $server 2>/dev/null || true" EXIT

    until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
        kill -0 "$server" 2>/dev/null || { echo "server exited during startup" >&2; exit 1; }
        sleep 5
    done

    if [[ "$config" != dense* ]] && ! grep -q "Gated DeltaNet .* active" "$log"; then
        echo "the server came up without the low-rank state; see the import warning in its log" >&2
        exit 1
    fi
}
