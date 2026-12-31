#!/bin/bash
# Accuracy with three seeds on the benchmarks of LeapQuant (arXiv 2609.38166): HMMT, AIME 2026, BeyondAIME, GPQA Diamond and
# LiveCodeBench, dense float32 states against ours in int8, on Qwen3.5-4B and 9B, Qwen4-35B-A3B and GLM-5.3-Flash.
# Run from the repository root.
#
#   scripts/seeded_runs.sh fetch             # the questions (no GPU); GPQA needs a Hugging Face login that accepted its terms
#   scripts/seeded_runs.sh smoke [MODEL...]  # two problems of each benchmark
#   scripts/seeded_runs.sh queue [MODEL...]  # all runs whose result is not in results/seeds yet
#   scripts/seeded_runs.sh report            # one line per model, benchmark and format (no GPU)
#
# First take over earlier runs with scripts/reuse_run.py, as `-run1` and `-run2`: `queue` then only fills the gaps.
# Run n draws every answer with a seed made from n and the problem's id (scripts/bench.py --seed). To repeat a run, move its
# result away and call `queue` again.
#
# One job puts all benchmarks of a run to one server at once: 681 answers, of which up to 132 are being written at a time.
# More would not fit into the cache when they are long. SGLang then drops some and reads them again, which also makes our
# states anew. The benchmarks with the longest answers come first, so that the job does not end with a few of them.
# Every answer is saved when it is there, so a job that is stopped and starts again loses only what was being written.
#
# Our states use the ranks that come with the package, because the earlier runs did. `DRY_RUN=1` only prints the jobs.
# QWEN4 and GLM name folders with the weights; without QWEN4 its jobs are left out. BENCHMARKS chooses some benchmarks.
set -euo pipefail
OURS=adaptive-u16-int8-w8-r16
: "${BENCHMARKS:=hmmt:33 beyond-aime:100 livecodebench:131 aime26:30 gpqa:198}"
ROOT=results/seeds
export LOWRANK_QWEN_CUDA=decode,fold
jobs=0

submit() { # submit TIME GPUS SBATCH-SCRIPT ARGUMENT...
    jobs=$((jobs + 1))
    if [ -n "${DRY_RUN:-}" ]; then
        echo "$1 gpus=$2 MODEL=$MODEL LABEL=$LABEL RANKS=${RANKS:-} ${*:3}"
    else
        sbatch --parsable --requeue --time="$1" --gres="gpu:$2" "${@:3}"
    fi
}

setup() { # setup MODEL: what its server needs. Fails if the model is not here.
    unset SGLANG_ARGS MAX_BATCH
    GPUS=1 TIME=03:00:00
    case $1 in
    4B | 9B) export MODEL=Qwen/Qwen3.5-$1 MEM_FRACTION=0.88 SGLANG_ARGS="--max-running-requests 132" NAME=Qwen3.5-$1 ;;
    Qwen4)
        if [ -z "${QWEN4:-}" ]; then echo "QWEN4 is not set, leaving out Qwen4" >&2; return 1; fi
        export MODEL=$QWEN4 MEM_FRACTION=0.85 NAME=Qwen4-35B-A3B
        export SGLANG_ARGS="--qsa-indexer-dtype fp8_e4m3 --max-running-requests 132"
        ;;
    GLM)
        export MODEL=${GLM:-zai-org/GLM-5.3-Flash} MEM_FRACTION=0.85 NAME=GLM-5.3-Flash MAX_BATCH=132
        export SGLANG_ARGS="--tp-size 4"
        GPUS=4 TIME=04:00:00
        ;;
    *) echo "unknown model $1" >&2; exit 1 ;;
    esac
}

bench() { # bench FORMAT-NAME RUN BENCHMARK:LIMIT...
    local format=dense missing=() benchmark
    export LABEL=$1-run$2 RANKS=
    if [ "$1" = ours ]; then format=$OURS RANKS=src/lowrank_qwen/ranks/$NAME.pt; fi
    for benchmark in "${@:3}"; do
        [ -f "$OUT/${benchmark%:*}/$LABEL.json" ] || missing+=("$benchmark")
    done
    [ ${#missing[@]} -gt 0 ] || return 0
    submit "$TIME" "$GPUS" slurm/bench.sbatch "$format" "${missing[@]}" --seed "$2" --together --resume --skip-existing \
        --out-dir "$OUT"
}

fetch() { # fetch FILE URL [curl arguments]
    [ -f "artifacts/benchmarks/$1" ] || curl -fL --create-dirs -o "artifacts/benchmarks/$1" "${@:3}" "https://huggingface.co/datasets/$2"
}

models=("${@:2}")
[ $# -gt 1 ] || models=(4B 9B Qwen4 GLM)
case "${1:-}" in
fetch)
    fetch hmmt_feb_2026.parquet MathArena/hmmt_feb_2026/resolve/main/data/train-00000-of-00001.parquet
    fetch aime_2026.parquet MathArena/aime_2026/resolve/d61f486805306e6e6b5913504c07763a99e1b112/data/train-00000-of-00001.parquet
    fetch beyond_aime.parquet ByteDance-Seed/BeyondAIME/resolve/c705198ae1043810b1e1693bd879250b51a7a523/data/test.parquet
    [ -f artifacts/benchmarks/livecodebench/test6.jsonl ] || echo "LiveCodeBench: see src/lowrank_qwen/livecodebench.py" >&2
    if [ ! -f artifacts/benchmarks/gpqa_diamond.csv ]; then
        source slurm/env.sh
        HF_HUB_OFFLINE=0 python - <<'EOF'
import shutil

from huggingface_hub import hf_hub_download

revision = "83022cefff930aea54f654c0b282e74b9eeda5c6"
file = hf_hub_download("Idavidrein/gpqa", "gpqa_diamond.csv", repo_type="dataset", revision=revision)
shutil.copy(file, "artifacts/benchmarks/gpqa_diamond.csv")
EOF
    fi
    ;;
smoke)
    ROOT=results/seeds-smoke
    for model in "${models[@]}"; do
        setup "$model" || continue
        OUT=$ROOT/$NAME TIME=01:00:00
        small=()
        for benchmark in $BENCHMARKS; do small+=("${benchmark%:*}:2"); done
        for format in dense ours; do bench $format 1 "${small[@]}"; done
    done
    ;;
queue)
    # All first runs come before the second ones, so that the table is complete early, with fewer seeds.
    for run in 1 2 3; do
        for model in "${models[@]}"; do
            setup "$model" || continue
            OUT=$ROOT/$NAME
            for format in dense ours; do bench $format $run $BENCHMARKS; done
        done
    done
    ;;
report)
    python3 - <<'EOF'
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

runs = defaultdict(list)
for path in sorted(Path("results/seeds").glob("*/*/*-run?.json")):
    model, benchmark = path.parts[2:4]
    runs[model, benchmark, path.stem.rsplit("-run", 1)[0]].append(json.loads(path.read_text()))
for (model, benchmark, name), found in runs.items():
    scores = [100 * run["accuracy"] for run in found]
    seeds = [f"{run['server_seed']} (server)" if "reused_from" in run else run["seed"] for run in found]
    print(f"{model:15} {benchmark:14} {name:6} {mean(scores):5.1f} ± {stdev(scores) if len(scores) > 1 else float('nan'):3.1f}  "
          f"runs {', '.join(f'{s:.1f}' for s in scores)}; cut off {', '.join(str(r['num_truncated']) for r in found)}; seeds {seeds}")
EOF
    ;;
*)
    sed -n '2,/^set /p' "$0" | sed '$d; s/^# \{0,1\}//' >&2
    exit 1
    ;;
esac
[ -z "${DRY_RUN:-}" ] || echo "$jobs jobs" >&2
