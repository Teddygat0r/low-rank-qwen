# Common setup for the batch jobs; source it from the repository root.

# What only your cluster needs goes into slurm/local.sh, which git ignores: HF_HOME, TMPDIR, SBATCH_PARTITION, or
# HF_HUB_OFFLINE=1 if the models and datasets are already there.
if [ -f slurm/local.sh ]; then source slurm/local.sh; fi
export TMPDIR="${TMPDIR:-/tmp}"

export DO_NOT_TRACK=1 VLLM_NO_USAGE_STATS=1 MODULAR_TELEMETRY_ENABLED=false MAX_SERVE_DISABLE_TELEMETRY=1  # send nothing out
# The code next to this script, also in a git worktree that shares its .venv with another one.
export PYTHONPATH="$PWD/src:$PWD/scripts${PYTHONPATH:+:$PYTHONPATH}"
export PATH="$PWD/${VENV:-.venv}/bin:$PATH"  # SGLang compiles a few kernels at startup with the venv's ninja

# Each replaces the shell it runs in by a server for the configuration $1.
serve_sglang() {
    exec python -m sglang.launch_server --model-path "$MODEL" --host 127.0.0.1 --port "$PORT" \
        --disable-radix-cache --max-running-requests "$MAX_BATCH" --cuda-graph-max-bs-decode "$MAX_BATCH" \
        --mem-fraction-static "${MEM_FRACTION:-0.5}" --chunked-prefill-size 8192 --stream-interval 16 ${SGLANG_ARGS:-}
}

serve_vllm() {
    local flags=()
    if [[ "$1" == *-bf16 ]]; then flags+=(--mamba-ssm-cache-dtype bfloat16); fi
    if [[ "$1" == *-replay* ]]; then flags+=(--use-replayssm); fi
    export PATH="$PWD/.venv-vllm/bin:$PATH"
    exec vllm serve "$MODEL" --served-model-name default --host 127.0.0.1 --port "$PORT" \
        --no-enable-prefix-caching --max-num-seqs "$MAX_BATCH" --max-cudagraph-capture-size "$MAX_BATCH" \
        --gpu-memory-utilization "${MEM_FRACTION:-0.5}" --max-num-batched-tokens 8192 --stream-interval 16 \
        --language-model-only "${flags[@]}" ${ENGINE_ARGS:-}
}

serve_trtllm() {
    local states=float32 settings="$TMPDIR/trtllm-$SLURM_JOB_ID.yaml"
    if [[ "$1" == *-bf16 ]]; then states=bfloat16; fi
    cat >"$settings" <<EOF
stream_interval: 16
enable_chunked_prefill: true
cuda_graph_config: {enable_padding: true, max_batch_size: $MAX_BATCH}
kv_cache_config: {enable_block_reuse: false, mamba_ssm_cache_dtype: $states}
EOF
    export PATH="$PWD/.venv-trtllm/bin:$PATH" LD_LIBRARY_PATH="$PWD/.venv-trtllm/lib:${LD_LIBRARY_PATH:-}"
    export TLLM_WORKER_USE_SINGLE_PROCESS=1  # one GPU needs no MPI workers
    exec trtllm-serve serve "$MODEL" --served_model_name default --host 127.0.0.1 --port "$PORT" \
        --max_batch_size "$MAX_BATCH" --max_num_tokens 8192 --max_seq_len 70000 --no-telemetry \
        --free_gpu_memory_fraction "${MEM_FRACTION:-0.5}" --config "$settings" ${ENGINE_ARGS:-}
}

# start_server CONFIG: serve $MODEL (default Qwen3.5-4B) with SGLang on this job's GPU and wait
# until it answers. CONFIG is `dense` (stock SGLang; `dense-bf16` with states
# in bfloat16 instead of float32; `dense-replay[-bf16]` with SGLang's ReplaySSM, which writes the
# states back only every few tokens), `adaptive-r<rank>-<rule>[-bf16]` (per-request
# low-rank factors; `adaptive-u16[-bf16]` with uneven ranks that average 16), a published method (`record-spectra` only records dense states; see
# sglang_baselines/plugin.py), or the name of a basis in artifacts/bases/ (one fixed basis).
# `dense-flashinfer[-bf16]` and `dense-cutedsl[-bf16]` are stock SGLang with one of its other decode kernels.
# `-mtp<n>` guesses n tokens ahead with the model's extra head: `dense-mtp3[-bf16]`, `adaptive-u16-int8-w8-r16-mtp3`
# (only for states that are cut back every few tokens, n = 1 or 3; int8 needs LOWRANK_QWEN_CUDA=decode,fold). It needs more
# memory outside the cache, so use at most MAX_BATCH=256 MEM_FRACTION=0.65, or 512 and 0.6.
# Other engines, installed by scripts/setup_engines.sh: `vllm[-bf16]`, `vllm-replay[-bf16]` (with ReplaySSM) and
# `trtllm[-bf16]`. They speak the OpenAI protocol, so $ENGINE is `openai` for them and `sglang` otherwise.
# For Qwen4, $MODEL is a folder (it needs MEM_FRACTION=0.85): scripts and servers use the plain tokenizer inside it.
# $MAX_BATCH (default 256) is the most requests that run at once. Every server gets the same limits.
# Extra server flags go in $SGLANG_ARGS or $ENGINE_ARGS. Sets $PORT and stops the server when the job script exits. Fails if a
# low-rank state was requested but not loaded.
start_server() {
    local config=$1
    : "${MODEL:=Qwen/Qwen3.5-4B}" "${MAX_BATCH:=256}"
    if [[ "$config" =~ ^(.+)-mtp([1-9])(-bf16)?$ ]]; then
        local guesses=${BASH_REMATCH[2]}
        config=${BASH_REMATCH[1]}${BASH_REMATCH[3]}
        SGLANG_ARGS="${SGLANG_ARGS:-} --speculative-algorithm NEXTN --speculative-eagle-topk 1"
        SGLANG_ARGS+=" --speculative-num-steps $guesses --speculative-num-draft-tokens $((guesses + 1))"
    fi
    if [ -d "$MODEL/tokenizer-compat" ]; then
        # Qwen4: its own tokenizer and image processor are code in the model's folder, which we do not run. Loading its
        # 256 experts from memory-mapped files takes 7 minutes.
        SGLANG_ARGS="${SGLANG_ARGS:-} --disable-multimodal --tokenizer-path $MODEL/tokenizer-compat --weight-loader-disable-mmap"
    fi
    # Its tokenizer is code in the model's repository. The weights alone take 92 GiB: use MEM_FRACTION=0.85 or so.
    if [[ "$MODEL" == *Kimi-Linear* ]]; then SGLANG_ARGS="${SGLANG_ARGS:-} --trust-remote-code"; fi
    if [[ "$MODEL" == *GLM-5.3-Flash* ]]; then
        # On several GPUs SGLang 1.0.1 compiles a kernel that uses `assert` without including it; see lowrank_qwen/serve.py.
        export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-} -include cassert"
    fi
    case "$config" in
    dense) ;;
    dense-bf16) SGLANG_ARGS="${SGLANG_ARGS:-} --mamba-ssm-dtype bfloat16" ;;
    dense-flashinfer | dense-cutedsl) SGLANG_ARGS="${SGLANG_ARGS:-} --linear-attn-decode-backend ${config#dense-}" ;;
    dense-flashinfer-bf16 | dense-cutedsl-bf16)
        local kernel=${config#dense-}
        SGLANG_ARGS="${SGLANG_ARGS:-} --linear-attn-decode-backend ${kernel%-bf16} --mamba-ssm-dtype bfloat16"
        ;;
    vllm* | trtllm*) ;;
    dense-replay) SGLANG_ARGS="${SGLANG_ARGS:-} --enable-linear-replayssm" ;;
    dense-replay-bf16) SGLANG_ARGS="${SGLANG_ARGS:-} --enable-linear-replayssm --mamba-ssm-dtype bfloat16" ;;
    adaptive-*)
        export SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_adaptive
        if [[ "$MODEL" == *Kimi-Linear* || "$MODEL" == *GLM-5.3-Flash* ]]; then SGLANG_EXTERNAL_MODEL_PACKAGE=lowrank_qwen.sglang_kda; fi
        export LOWRANK_QWEN_ADAPTIVE="$config"
        # Read for uneven ranks (adaptive-u...); written by lowrank_qwen.calibrate.
        export LOWRANK_QWEN_RANKS="$PWD/artifacts/ranks/$(basename "${MODEL:-Qwen3.5-4B}").pt"
        # $RANKS names another file. Without either, the package ships some.
        if [ -n "${RANKS:-}" ]; then
            [ -f "$RANKS" ] || { echo "no ranks file $RANKS" >&2; exit 1; }
            LOWRANK_QWEN_RANKS=$(realpath "$RANKS")
        elif [ ! -f "$LOWRANK_QWEN_RANKS" ]; then LOWRANK_QWEN_RANKS="$PWD/src/lowrank_qwen/ranks/${LOWRANK_QWEN_RANKS##*/}"; fi
        # SGLang picks its kernels by the number format of the states and checks that it is the one in use.
        if [[ "$config" == *-bf16* || "$config" == *-int8* ]]; then SGLANG_ARGS="${SGLANG_ARGS:-} --mamba-ssm-dtype bfloat16"; fi
        # The faster kernel for prompts on an H100 or H200, where the kernels in plain CUDA run too; see lowrank_qwen/serve.py.
        if [[ -n "${LOWRANK_QWEN_CUDA:-}" && "$MODEL" != *Kimi-Linear* && "$MODEL" != *GLM-5.3-Flash* ]]; then
            SGLANG_ARGS="--linear-attn-prefill-backend flashinfer ${SGLANG_ARGS:-}"
        fi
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
    ENGINE=sglang
    local log="$TMPDIR/sglang-$SLURM_JOB_ID.log" serve=serve_sglang
    case "$config" in
    vllm*) ENGINE=openai serve=serve_vllm ;;
    trtllm*) ENGINE=openai serve=serve_trtllm ;;
    esac
    "$serve" "$config" > >(tee "$log") 2>&1 &
    local server=$!  # the server itself: these functions end in exec
    trap "kill $server 2>/dev/null; wait $server 2>/dev/null || true" EXIT

    until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; do
        kill -0 "$server" 2>/dev/null || { echo "server exited during startup" >&2; exit 1; }
        sleep 5
    done

    if [[ "$config" != @(dense|vllm|trtllm)* ]] && ! grep -q "Gated DeltaNet .* active" "$log"; then
        echo "the server came up without the low-rank state; see the import warning in its log" >&2
        exit 1
    fi
}
