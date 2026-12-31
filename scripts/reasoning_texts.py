"""Turn saved answers to GSM8K training problems into a calibration file for `calibrate_ranks.py --answers`.

    sbatch --time=00:12:00 slurm/bench.sbatch dense gsm8k-train-think:64
    python scripts/reasoning_texts.py results/gsm8k-train-think/dense.json artifacts/calibration/gsm8k_train_reasoning.jsonl

The answers that the package ships are to problems of the GSM8K *test* set, so a GSM8K score with ranks from them is not
independent of the calibration. All answers are kept in order, right or wrong.
"""

import argparse
import json
from pathlib import Path

from lowrank_qwen.data import BENCHMARKS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run = json.loads(args.results.read_text())
    if run["benchmark"] != "gsm8k-train-think":
        parser.error(f"{args.results} holds answers to {run['benchmark']}, not to training problems")
    prompts = {p.id: p.prompt for p in BENCHMARKS[run["benchmark"]](run["num_problems"]).problems}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"prompt": prompts[p["id"]], "response": p["response"]}) for p in run["problems"]]
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out}: {len(lines)} answers")


if __name__ == "__main__":
    main()
