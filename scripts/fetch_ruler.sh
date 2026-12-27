#!/bin/bash
# Make the questions of four RULER tasks (https://github.com/NVIDIA/RULER, Apache-2.0) with its own generators, for texts of
# 32,768 and 65,536 tokens: `niah_multikey_3` (find one key among keys that all look alike), `vt` (follow variables through the
# text), `cwe` and `fwe` (which words are the most common). `scripts/bench.py` then has them as `ruler-vt-32k` and so on. There are
# two sets of questions, with the random seeds 42 (RULER's own) and 43 (`ruler-vt-32k-seed43`). Needs git-lfs. Takes a few minutes, on the CPU.
#   scripts/fetch_ruler.sh [questions per set, default 100] [model whose tokenizer measures the length]
set -euo pipefail
cd "$(dirname "$0")/.."
count=${1:-100} model=${2:-Qwen/Qwen3.5-4B} commit=db43f92ff634bbce1c33d1fb15858aec4bba509a
folder=$PWD/artifacts/benchmarks/ruler
mkdir -p "$folder"

if [ ! -d "$folder/source" ]; then
    git init -q "$folder/source"
    git -C "$folder/source" remote add origin https://github.com/NVIDIA/RULER  # by name, for git-lfs: it has the word list
    git -C "$folder/source" fetch -q --depth 1 origin "$commit"
    git -C "$folder/source" -c core.hooksPath=/dev/null checkout -q FETCH_HEAD
fi
# RULER asks for a sentence splitter at the start, which these tasks never use: an empty folder keeps it from downloading one.
mkdir -p "$folder/nltk_data/tokenizers/punkt"
export NLTK_DATA=$folder/nltk_data TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1

prepare=(uv run --frozen --with wonderwords==2.2.0 --with nltk==3.9.1 --with scipy --with tenacity --with pyyaml
    python "$folder/source/scripts/data/prepare.py" --benchmark synthetic --tokenizer_type hf --tokenizer_path "$model"
    --model_template_type base --num_samples "$count")
"${prepare[@]}" --help >/dev/null  # sets up the environment once, before 16 processes want it
for length in 32 64; do
    for seed in 42 43; do
        for task in niah_multikey_3 vt cwe fwe; do
            "${prepare[@]}" --save_dir "$folder/${length}k/seed$seed" --task "$task" --max_seq_length $((length * 1024)) \
                --random_seed "$seed" >"$folder/$task-${length}k-$seed.log" 2>&1 &
        done
    done
done
wait
for file in "$folder"/{32,64}k/seed{42,43}/{niah_multikey_3,vt,cwe,fwe}/validation.jsonl; do
    [ "$(wc -l <"$file")" = "$count" ] || { echo "$file is not complete, see the logs in $folder" >&2; exit 1; }
done
echo "$folder: 16 sets of $count questions"
