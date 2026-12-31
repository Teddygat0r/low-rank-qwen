#!/bin/bash
# Accuracy on long answers with ranks from a calibration that has seen no GSM8K test problem. Run from the repository root.
#
#   scripts/long_answers.sh fetch            # the contests (no GPU)
#   scripts/long_answers.sh texts            # worked answers to GSM8K training problems, by the dense 4B
#   scripts/long_answers.sh ranks            # calibrate every model on them, and record what FastRebase needs for the 9B
#   scripts/long_answers.sh merge            # when those have ended: the rank files (no GPU)
#   scripts/long_answers.sh smoke            # 50 GSM8K problems with every format that is new here
#   scripts/long_answers.sh final            # our format with the new ranks: HMMT, GSM8K, LiveCodeBench
#   scripts/long_answers.sh baselines        # SinkState and FastRebase on HMMT
#   scripts/long_answers.sh ablations        # ranks by energy, and rank 16 everywhere, in the final format
#   scripts/long_answers.sh problems [MODEL...]  # 90 more contest problems, dense and ours: 4B, 9B, 27B, Qwen4
#   scripts/long_answers.sh extras           # bf16 states on the 27B once more, LiveCodeBench on the 4B
#   scripts/long_answers.sh report           # join the parts of the 27B, one line per run (no GPU)
#
# `DRY_RUN=1` only prints the jobs. `LOCAL=1` runs them one after the other on this machine, without Slurm, on the GPU in
# CUDA_VISIBLE_DEVICES. Jobs whose result exists are left out, so a stage can be started again after a failure. For Qwen4,
# QWEN4 names the folder with its weights; without it, its jobs are left out.
set -euo pipefail
OURS=adaptive-u16-int8-w8-r16
RANKS_DIR=artifacts/ranks/final ANSWERS=artifacts/calibration/gsm8k_train_reasoning.jsonl
CONTESTS="hmmt25:30 hmmt-nov25:30 aime26:30"
export LOWRANK_QWEN_CUDA=decode,fold
jobs=0

submit() { # submit TIME SCRIPT ARGUMENT...
    jobs=$((jobs + 1))
    if [ -n "${DRY_RUN:-}" ]; then
        echo "$1 MODEL=${MODEL:-} LABEL=${LABEL:-} RANKS=${RANKS:-} ${*:2}"
    elif [ -n "${LOCAL:-}" ]; then
        SLURM_SUBMIT_DIR=$PWD SLURM_JOB_ID=$(($$ * 100 % 1000000 + jobs)) bash "${@:2}" || echo "FAILED: ${LABEL:-} ${*:2}" >&2
    else
        sbatch --parsable --time="$1" "${@:2}"
    fi
}

setup() { # setup MODEL: what its server needs, and how its runs are split. Fails if the model is not here.
    unset SGLANG_ARGS MAX_BATCH
    PARTS=1 TIME=01:15:00
    case $1 in
    4B | 9B) export MODEL=Qwen/Qwen3.5-$1 MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132" ;;
    27B) # a third of the answers fits at once, see experiments.sh
        export MODEL=Qwen/Qwen3.5-27B MEM_FRACTION=0.90 MAX_BATCH=44 SGLANG_ARGS="--weight-loader-prefetch-checkpoints"
        PARTS=3
        ;;
    Qwen4)
        if [ -z "${QWEN4:-}" ]; then echo "QWEN4 is not set, leaving out Qwen4" >&2; return 1; fi
        export MODEL=$QWEN4 MEM_FRACTION=0.85
        export SGLANG_ARGS="--qsa-indexer-dtype fp8_e4m3 --max-running-requests 132"
        TIME=01:30:00
        ;;
    *) echo "unknown model $1" >&2; exit 1 ;;
    esac
    NAME=$(basename "$MODEL") OUT=results/long/$(basename "$MODEL")
}

bench() { # bench LABEL FORMAT RANKS-file-or-"" BENCHMARK:LIMIT, for the model of the last `setup`
    local part suffix
    export LABEL=$1 RANKS=$3
    for part in $(seq "$PARTS"); do
        suffix=
        [ "$PARTS" = 1 ] || suffix=.part${part}of$PARTS
        if [ -f "$OUT/${4%:*}/$1$suffix.json" ]; then continue; fi
        submit "${LIMIT:-$TIME}" slurm/bench.sbatch "$2" "$4" --part "$part/$PARTS" --out-dir "$OUT"
    done
}

final_ranks() { echo "$RANKS_DIR/$NAME${1:-}.pt"; }

case "${1:-}" in
fetch)
    for contest in hmmt_feb_2026 hmmt_feb_2025 hmmt_nov_2025 aime_2026; do
        file=artifacts/benchmarks/$contest.parquet
        [ -f "$file" ] || curl -fL --create-dirs -o "$file" \
            "https://huggingface.co/datasets/MathArena/$contest/resolve/main/data/train-00000-of-00001.parquet"
    done
    ;;
texts)
    setup 4B
    LIMIT=00:20:00 bench calibration dense "" gsm8k-train-think:64
    ;;
ranks)
    unset RANKS LABEL
    if [ -z "${DRY_RUN:-}" ] && [ ! -f $ANSWERS ]; then
        source slurm/env.sh
        python scripts/reasoning_texts.py results/long/Qwen3.5-4B/gsm8k-train-think/calibration.json $ANSWERS
    fi
    for model in 4B 9B 27B Qwen4; do
        setup $model || continue
        submit 00:25:00 slurm/python.sbatch scripts/calibrate_ranks.py --model "$MODEL" --answers $ANSWERS \
            --out "$(final_ranks)"
    done
    for model in 4B 9B; do
        setup $model
        [ -f "artifacts/spectra/$NAME.pt" ] || MEM_FRACTION=0.8 submit 00:20:00 slurm/spectra.sbatch "$MODEL"
    done
    ;;
merge)
    source slurm/env.sh
    for model in 4B 9B 27B Qwen4; do
        setup $model || continue
        python scripts/calibrate_ranks.py --model "$MODEL" --out "$(final_ranks)" --merge
        python scripts/ablation_ranks.py "$(final_ranks)"
    done
    ;;
smoke)
    LIMIT=00:15:00
    for model in 4B 9B; do
        setup $model
        for format in sinkstate fastrebase; do bench smoke-$format $format "" gsm8k:50; done
        for ranks in "" -energy -uniform; do bench "smoke-ours$ranks" $OURS "$(final_ranks $ranks)" gsm8k:50; done
    done
    ;;
final)
    for model in 4B 9B 27B Qwen4; do
        setup $model || continue
        for run in 1 2; do bench ours-run$run $OURS "$(final_ranks)" hmmt:33; done
        PARTS=1 LIMIT=00:25:00 bench ours-run1 $OURS "$(final_ranks)" gsm8k:1000
    done
    setup 9B
    for run in 1 2; do bench ours-run$run $OURS "$(final_ranks)" livecodebench:131; done
    ;;
baselines)
    for model in 4B 9B; do
        setup $model
        for format in sinkstate fastrebase; do
            for run in 1 2; do bench $format-run$run $format "" hmmt:33; done
        done
    done
    ;;
ablations)
    for model in 4B 9B; do
        setup $model
        for ranks in energy uniform; do
            for run in 1 2; do bench ours-$ranks-run$run $OURS "$(final_ranks -$ranks)" hmmt:33; done
        done
    done
    ;;
problems)
    models=("${@:2}")
    [ $# -gt 1 ] || models=(4B 9B 27B Qwen4)
    for model in "${models[@]}"; do
        setup "$model" || continue
        for contest in $CONTESTS; do
            for run in 1 2; do
                bench dense-run$run dense "" "$contest"
                bench ours-run$run $OURS "$(final_ranks)" "$contest"
            done
        done
    done
    ;;
extras)
    setup 27B
    bench dense-bf16-run2 dense-bf16 "" hmmt:33
    setup 4B
    for run in 1 2; do
        bench dense-run$run dense "" livecodebench:131
        bench ours-run$run $OURS "$(final_ranks)" livecodebench:131
    done
    ;;
report)
    source slurm/env.sh
    for first in results/long/*/*/*.part1of*.json; do
        [ -f "$first" ] || continue
        folder=$(dirname "$first") label=$(basename "${first%.part1of*}") benchmark=$(basename "$(dirname "$first")")
        count=33
        [ "$benchmark" = hmmt ] || count=30
        python scripts/bench.py --merge --label "$label" --out-dir "$(dirname "$folder")" "$benchmark:$count" ||
            echo "$first: some parts are missing" >&2
    done
    python - <<'EOF'
import json
from pathlib import Path

for path in sorted(Path("results/long").glob("*/*/*.json")):
    if ".part" not in path.name:
        run = json.loads(path.read_text())
        print(f"{path.parts[2]:16} {run['benchmark']:18} {run['label']:24} {run['num_correct']:g}/{run['num_problems']}, "
              f"{run['num_truncated']} cut off, {run['seconds'] / 3600:.2f} h")
EOF
    ;;
*)
    sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//' >&2
    exit 1
    ;;
esac
[ -z "${DRY_RUN:-}" ] || echo "$jobs jobs" >&2
