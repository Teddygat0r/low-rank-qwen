#!/bin/bash
# Build every basis of the study and submit its benchmark jobs.
# Run from the repository root once artifacts/stats/{general,gsm8k}.pt exist (see README).
#
#   scripts/experiments.sh quick       # GSM8K (1000 problems) + MMLU (500 questions), every configuration
#   scripts/experiments.sh variants    # follow-ups at rank 16/32; also needs artifacts/stats/mixed.pt
#   scripts/experiments.sh long        # GSM8K with reasoning and AIME, a few configurations
#   scripts/experiments.sh throughput  # decode speed
#   scripts/experiments.sh speed [CONFIG...]  # decode speed at batch 1 to 512 and 128 to 65,536 prompt tokens, against
#                                      # the fastest other kernels; vllm-* needs scripts/setup_engines.sh
#   scripts/experiments.sh adaptive    # per-request low-rank factors; needs no statistics
#   scripts/experiments.sh chat        # long multi-turn chats, state kept between turns or not
#   scripts/experiments.sh spectra     # ranks the states of three model sizes need
#   scripts/experiments.sh compare     # published methods on three model sizes; needs `spectra` and
#                                      # scripts/setup_leapquant.sh
#   scripts/experiments.sh hmmt        # answers of up to 81,920 tokens, 40 to 60 minutes per job; needs the
#                                      # file named in `_hmmt` (src/lowrank_qwen/data.py)
#   scripts/experiments.sh code        # LiveCodeBench on the 9B; src/lowrank_qwen/livecodebench.py says how to fetch it
#   scripts/experiments.sh uneven      # calibrate uneven ranks; `uneven run` afterwards for speed and HMMT
#   scripts/experiments.sh 27b ranks|speed|profile|code|hmmt  # the same on Qwen3.5-27B, with the kernels in CUDA
#
# Every other job is a few minutes on one GPU; the time limits are kept short so that the jobs fit
# into gaps of a busy queue.
set -euo pipefail
source slurm/env.sh

basis() { # basis NAME STATS make_basis.py-arguments...
    python scripts/make_basis.py --out "artifacts/bases/$1.safetensors" --stats "artifacts/stats/$2.pt" "${@:3}"
}

bench() { # bench TIME CONFIG BENCHMARK:LIMIT...
    sbatch --parsable -p background --time="$1" slurm/bench.sbatch "${@:2}"
}

gpu() { # gpu TIME python-arguments...
    sbatch --parsable -p background --time="$1" slurm/python.sbatch "${@:2}"
}

build_bases() {
    # Full rank: only rotates the state, so it must behave like the dense model.
    basis state_pca-r128 general --method state_pca --rank 128
    # The plain recipe at every rank: state PCA, the same rank for every head ("SPARE-U").
    for rank in 64 32 24 16 12 8 4; do
        basis "state_pca-r$rank" general --method state_pca --rank "$rank"
    done
    # At the paper's 4x budget (rank 32) and at 8x (rank 16): the paper's extra machinery
    # and the simpler alternatives.
    for rank in 32 16; do
        # Heterogeneous ranks ("SPARE-H"); the bounds are ours, the paper does not give its own.
        basis "state_pca-r$rank-greedy" general --method state_pca --rank "$rank" --allocation greedy \
            --min-rank $((rank / 4)) --max-rank $((rank * 4))
        basis "input_pca-r$rank" general --method input_pca --rank "$rank"
        basis "prune-r$rank" general --method prune --rank "$rank"
        basis "random-r$rank" general --method random --rank "$rank"
    done
    # Calibrated on GSM8K training problems instead of general text.
    basis state_pca-r16-gsm8kcal gsm8k --method state_pca --rank 16
}

case "${1:-}" in
quick)
    build_bases
    for config in dense state_pca-r128 state_pca-r{64,32,24,16,12,8,4} \
        {state_pca-r32-greedy,input_pca-r32,prune-r32,random-r32} \
        {state_pca-r16-greedy,input_pca-r16,prune-r16,random-r16} state_pca-r16-gsm8kcal; do
        bench 00:10:00 "$config" gsm8k:1000 mmlu:500
    done
    LABEL=dense-rerun bench 00:10:00 dense gsm8k:1000 mmlu:500
    ;;
long)
    for config in dense state_pca-r64 state_pca-r32 state_pca-r16 state_pca-r16-gsm8kcal; do
        bench 00:10:00 "$config" gsm8k-think:1000
    done
    for config in dense state_pca-r16; do
        bench 00:10:00 "$config" aime:90
    done
    ;;
throughput)
    for config in dense state_pca-r32 state_pca-r16; do
        sbatch --parsable -p background --time=00:06:00 slurm/throughput.sbatch "$config"
    done
    ;;
speed)
    export GRID=1 MAX_BATCH=512 MEM_FRACTION=0.85 GSM8K=200
    # ATTENTION=flashinfer: another kernel for the attention layers, up to 1.15x as fast with long prompts.
    if [ -n "${ATTENTION:-}" ]; then export SGLANG_ARGS="${SGLANG_ARGS:-} --decode-attention-backend $ATTENTION"; fi
    configs=("${@:2}")
    [ $# -gt 1 ] || configs=(dense{,-bf16,-flashinfer-bf16,-replay-bf16} vllm-replay-bf16 leapquant adaptive-u16-rebasis-bf16-w8)
    for config in "${configs[@]}"; do
        LABEL="$config${ATTENTION:++attention-$ATTENTION}" \
            sbatch --parsable -p background --time=00:16:00 slurm/throughput.sbatch "$config" \
            --repeats 2 --batch-sizes 1 8 32 128 256 512 --contexts 128 4096 16384 65536
    done
    echo "afterwards: python scripts/speed_table.py results/speed"
    ;;
variants)
    # Unit-length keys and queries after the projection.
    basis state_pca-r16-renorm general --method state_pca --rank 16 --renormalize
    basis state_pca-r32-renorm general --method state_pca --rank 32 --renormalize
    # Calibrated on general text plus GSM8K training problems.
    basis state_pca-r16-mixedcal mixed --method state_pca --rank 16
    # Which depth is sensitive: compress one third of the 24 linear-attention layers only.
    basis state_pca-r16-early general --method state_pca --rank 16 --layers 0:8
    basis state_pca-r16-middle general --method state_pca --rank 16 --layers 8:16
    basis state_pca-r16-late general --method state_pca --rank 16 --layers 16:24
    # Heterogeneous ranks again, but spending the budget where a fixed basis loses the most.
    for rank in 32 16; do
        basis "state_pca-r$rank-pooled" general --method state_pca --rank "$rank" --allocation pooled-greedy \
            --min-rank $((rank / 4)) --max-rank $((rank * 4))
    done
    for config in state_pca-r{16,32}-renorm state_pca-r16-{mixedcal,early,middle,late} state_pca-r{16,32}-pooled; do
        bench 00:10:00 "$config" gsm8k:1000 mmlu:500
    done
    ;;
adaptive)
    # A basis that follows each request (src/lowrank_qwen/adaptive.py) instead of one fixed basis.
    # Token-level drift from the dense model, including a dense state truncated every n tokens.
    gpu 00:20:00 scripts/fidelity.py --count 32 --batch-size 16 artifacts/bases/state_pca-r{16,32}.safetensors \
        adaptive-r{16,8,4}-{rotate,greedy} periodic-r16-n{256,64,16} adaptive-r{16,8}-svd
    # What each kind of state update costs per decode step.
    gpu 00:05:00 scripts/step_speed.py --batch-sizes 1 32 256
    for config in adaptive-r{16,8,4}-{rotate,greedy}; do
        bench 00:10:00 "$config" gsm8k:1000 mmlu:500
    done
    # The exact rule, for reference; it decodes about ten times slower.
    bench 00:15:00 adaptive-r16-svd gsm8k:1000 mmlu:500
    # Reasoning mode samples its tokens, so everything runs twice to show the noise
    # (the first dense run is part of `long`).
    for config in adaptive-r{16,8}-{rotate,greedy}; do
        bench 00:10:00 "$config" gsm8k-think:1000
    done
    for config in dense adaptive-r{16,8}-{rotate,greedy}; do
        LABEL="$config-rerun" bench 00:10:00 "$config" gsm8k-think:1000
    done
    for config in dense state_pca-r{16,32} adaptive-r{16,8}-{rotate,greedy}; do
        sbatch --parsable -p background --time=00:06:00 slurm/throughput.sbatch "$config"
    done
    for config in adaptive-r16-{rotate,greedy}; do
        sbatch --parsable -p background --time=00:10:00 slurm/check.sbatch "$config" --prompts 16 --max-new-tokens 96
    done
    ;;
chat)
    # 64 chats of 49 turns; a longer list of codes asks more of the memory.
    for facts in 32 256; do
        for config in dense dense-bf16 adaptive-r{16,8,4}-rotate adaptive-r{16,8}-rotate-bf16 adaptive-r8-greedy state_pca-r16; do
            sbatch --parsable -p background --time=00:30:00 slurm/chat.sbatch "$config" --facts "$facts"
        done
    done
    # Do errors build up? Drift from the dense model along texts of 8192 tokens.
    drift=(scripts/fidelity.py --sources longchat --count 16 --batch-size 16 --length 8192 --parts 8)
    gpu 00:25:00 "${drift[@]}" artifacts/bases/state_pca-r16.safetensors adaptive-r{16,8}-rotate
    gpu 00:25:00 "${drift[@]}" adaptive-r4-rotate adaptive-r{16,8}-greedy
    gpu 00:25:00 "${drift[@]}" adaptive-r{16,8}-rotate-bf16
    ;;
spectra)
    for model in Qwen3.5-4B Qwen3.5-27B Qwen3.5-35B-A3B; do
        MEM_FRACTION=0.8 sbatch --parsable -p background --time=00:20:00 slurm/spectra.sbatch "Qwen/$model"
    done
    ;;
compare)
    formats=(dense dense-bf16 sinkstate fastrebase leapquant adaptive-r{16,8}-rotate{,-bf16})
    for config in "${formats[@]}"; do
        sbatch --parsable -p background --time=00:12:00 slurm/compare.sbatch Qwen/Qwen3.5-4B "$config"
        bench 00:15:00 "$config" gsm8k-think:1000 --out-dir results/compare/Qwen3.5-4B
        for model in Qwen3.5-27B Qwen3.5-35B-A3B; do  # reading the weights takes most of the time
            MEM_FRACTION=0.78 sbatch --parsable -p background --time=00:25:00 slurm/compare.sbatch "Qwen/$model" "$config"
        done
    done
    # The state work alone, with the kernels of every method in one process.
    for model in Qwen3.5-4B Qwen3.5-27B Qwen3.5-35B-A3B; do
        VENV=.venv-leapquant gpu 00:08:00 scripts/format_speed.py "artifacts/spectra/$model.pt"
    done
    ;;
hmmt)
    # All 132 answers at once. Results are saved only at the end, so the limits are generous.
    for model in Qwen3.5-4B Qwen3.5-9B; do
        for config in dense adaptive-r{16,8}-rebasis{,-bf16} adaptive-r{15,7}-rebasis adaptive-r{16,8}-rotate{,-bf16}; do
            MODEL="Qwen/$model" MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132" \
                bench 01:45:00 "$config" hmmt:33 --out-dir "results/compare/$model"
        done
        for config in dense adaptive-r{16,8}-rebasis-bf16 adaptive-r{15,8}-rebasis; do  # once more, with other random seeds
            LABEL="$config-run2" MODEL="Qwen/$model" MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132" \
                bench 01:00:00 "$config" hmmt:33 --out-dir "results/compare/$model"
        done
        for config in dense adaptive-r16-rebasis-bf16 adaptive-r15-rebasis; do  # the problems of 2025
            MODEL="Qwen/$model" MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132" \
                bench 01:00:00 "$config" hmmt25:30 --out-dir "results/compare/$model"
        done
    done
    ;;
uneven)
    # Once `calibrate_ranks` has ended for both models, merge its parts and call this section again with `run`.
    if [ "${2:-}" != run ]; then
        for model in Qwen3.5-4B Qwen3.5-9B; do
            for part in 0 1 2 3; do gpu 00:12:00 scripts/calibrate_ranks.py --model "Qwen/$model" --part $part/4; done
            echo "then: python scripts/calibrate_ranks.py --model Qwen/$model --merge" >&2
        done
        exit
    fi
    for config in adaptive-u16-rebasis{,-bf16} adaptive-u{12,8}-rebasis-bf16; do
        sbatch --parsable -p background --time=00:12:00 slurm/compare.sbatch Qwen/Qwen3.5-4B "$config"
    done
    for model in Qwen3.5-4B Qwen3.5-9B; do
        gpu 00:20:00 scripts/direction_drift.py --model "Qwen/$model"
        for run in adaptive-u{16,12,8}-rebasis-bf16:hmmt:33: adaptive-u{16,12,8}-rebasis-bf16:hmmt:33:-run2 adaptive-u{16,12}-rebasis-bf16:hmmt25:30:; do
            IFS=: read -r config benchmark count suffix <<<"$run"
            LABEL="$config$suffix" MODEL="Qwen/$model" MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132" \
                bench 01:00:00 "$config" "$benchmark:$count" --out-dir "results/compare/$model"
        done
    done
    ;;
code)
    export MODEL=Qwen/Qwen3.5-9B MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132"
    for config in dense adaptive-u{16,12}-rebasis-bf16 adaptive-r15-rebasis adaptive-r16-rebasis-bf16; do
        bench 00:50:00 "$config" livecodebench:131 --out-dir results/compare/Qwen3.5-9B
    done
    for config in dense adaptive-u{16,12}-rebasis-bf16; do  # a second answer to every problem
        LABEL=$config-run2 bench 00:50:00 "$config" livecodebench:131 --out-dir results/compare/Qwen3.5-9B
    done
    ;;
27b)
    # The weights take 51 GB. Read them once before (`cat .../*.safetensors >/dev/null`), or every job waits for the disk.
    export MODEL=Qwen/Qwen3.5-27B MEM_FRACTION=0.84 LOWRANK_QWEN_CUDA=decode,fold
    export SGLANG_ARGS="--weight-loader-prefetch-checkpoints"
    ours=adaptive-u16-rebasis-int8-w8
    grid() { # grid CONFIG MAX_BATCH CACHE_TOKENS GSM8K-problems throughput.py-arguments...
        LABEL="$1${ATTENTION:++attention-$ATTENTION}" MAX_BATCH=$2 GSM8K=$4 GRID=1 GRID_FOLDER=speed-27B \
            SGLANG_ARGS="$SGLANG_ARGS${ATTENTION:+ --decode-attention-backend $ATTENTION}" \
            sbatch --parsable -p background --time=00:20:00 slurm/throughput.sbatch "$1" --repeats 2 --cache-tokens "$3" "${@:5}"
    }
    case "${2:-}" in
    ranks)
        gpu 00:08:00 scripts/calibrate_ranks.py --model "$MODEL" --part 0/1  # all 24 texts, 12 seconds each
        echo "then: python scripts/calibrate_ranks.py --model $MODEL --merge" >&2
        ;;
    speed)
        # What all formats have room for: 256 requests, or 570,000 tokens. States in fp32 and LeapQuant's, which reserves
        # as much, need two servers for that, one for many requests and one for long prompts.
        for config in $ours ${ours/int8/bf16} dense-bf16 dense-flashinfer-bf16; do
            problems=200; [ $config != $ours ] || problems=1000
            grid $config 256 570000 $problems --batch-sizes 1 8 32 128 256 --contexts 128 4096 16384
        done
        for config in dense leapquant; do
            grid $config 256 200000 1000 --batch-sizes 1 8 32 128 256 --contexts 128 4096 16384
            grid $config 128 570000 "" --batch-sizes 32 128 --contexts 4096 16384
        done
        export ATTENTION=flashinfer
        for config in $ours dense-flashinfer-bf16; do
            grid $config 256 570000 200 --batch-sizes 1 8 32 128 256 --contexts 128 4096 16384
        done
        grid leapquant 256 200000 200 --batch-sizes 1 8 32 128 256 --contexts 128 4096 16384
        grid leapquant 128 570000 "" --batch-sizes 32 128 --contexts 4096 16384
        echo "afterwards: python scripts/speed_table.py results/speed-27B" >&2
        ;;
    profile)
        for config in $ours dense-bf16; do
            sbatch --parsable -p background --time=00:06:00 slurm/server_profile.sbatch $config --wait 6 --out-dir results/27B
        done
        ;;
    code)
        : "${3:?which configurations? For example: dense}"
        # A third takes 24 minutes. With the benchmark's own limit of 81,920 tokens it would take about 35.
        for config in "${@:3}"; do
            for part in 1 2 3; do
                LABEL=$config-49k MAX_BATCH=44 bench 00:28:00 $config livecodebench:131 --part $part/3 --max-tokens 49152 \
                    --out-dir results/compare/Qwen3.5-27B
            done
            echo "then: python scripts/bench.py --merge --label $config-49k --max-tokens 49152 --out-dir results/compare/Qwen3.5-27B livecodebench:131" >&2
        done
        ;;
    hmmt)
        : "${3:?which configurations? For example: dense adaptive-u16-rebasis-int8-w8-r16}"
        # An answer of 45,000 tokens takes 2.7 GiB of cache, so only a third of the 132 fits at once: 44 hold up to about
        # 1.1 million tokens together. SGLang would drop what does not fit and read it again later, which also makes our
        # states anew. A third takes about 45 minutes. $RUN, for example `-run2`, names a repetition.
        for config in "${@:3}"; do
            for part in 1 2 3; do
                LABEL=$config${RUN:-} MAX_BATCH=44 MEM_FRACTION=0.90 bench 00:58:00 $config hmmt:33 --part $part/3 \
                    --out-dir results/compare/Qwen3.5-27B
            done
            echo "then: python scripts/bench.py --merge --label $config${RUN:-} --out-dir results/compare/Qwen3.5-27B hmmt:33" >&2
        done
        ;;
    *)
        echo "usage: $0 27b ranks|speed|profile|code CONFIG...|hmmt CONFIG..." >&2
        exit 1
        ;;
    esac
    ;;
*)
    echo "usage: $0 quick|variants|long|throughput|speed|adaptive|chat|spectra|compare|hmmt|code|uneven|27b" >&2
    exit 1
    ;;
esac
