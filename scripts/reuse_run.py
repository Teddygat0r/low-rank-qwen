"""Take a result of an earlier run into the table of three seeds, after checking that it answered the same questions.

    python scripts/reuse_run.py OLD.json results/seeds/Qwen3.5-9B/hmmt/dense-run1.json --log slurm-lrq-bench-25123.out

Older runs drew all answers from the random seed of their server, which SGLang chose by itself and wrote into the log.
`--log` finds it there and saves it. The new file also says where it came from.
"""

import argparse
import json
import re
from pathlib import Path

from lowrank_qwen.data import BENCHMARKS

PROBLEMS = {"hmmt": 33, "hmmt25": 30, "aime26": 30, "beyond-aime": 100, "gpqa": 198, "livecodebench": 131}


def server_seed(log: str) -> int:
    """The seed in SGLang's line about its settings. A log with several servers does not say which one answered."""
    seeds = {int(seed) for seed in re.findall(r"\brandom_seed['\"]?\s*[=:]\s*(\d+)", log)}
    if len(seeds) != 1:
        raise ValueError(f"expected one random seed in the log, found {sorted(seeds)}")
    return seeds.pop()


def reused(old: dict, problems: list, max_tokens: int) -> dict:
    """`old` without changes to its answers. Raises ValueError if it is not a whole run of `problems`."""
    expected = {p.id: p.answer for p in problems}
    answered = {p["id"]: p["answer"] for p in old["problems"]}
    if len(old["problems"]) != len(problems) or answered != expected:
        raise ValueError("the run did not answer the same questions")
    if old["max_tokens"] != max_tokens:
        raise ValueError(f"its answers could have {old['max_tokens']} tokens, not {max_tokens}")
    return old


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path, help="results/seeds/<model>/<benchmark>/<format>-run<n>.json")
    parser.add_argument("--log", type=Path, help="of the job that wrote the old result")
    args = parser.parse_args()
    if args.new.exists():
        parser.error(f"{args.new} exists")
    name = args.new.parent.name
    benchmark = BENCHMARKS[name](PROBLEMS[name])
    run = reused(json.loads(args.old.read_text()), benchmark.problems, benchmark.max_tokens)
    seed = server_seed(args.log.read_text(errors="replace")) if args.log else None
    run |= {"label": args.new.stem, "reused_from": str(args.old), "log": str(args.log or ""), "server_seed": seed}
    args.new.parent.mkdir(parents=True, exist_ok=True)
    args.new.write_text(json.dumps(run, indent=1))
    print(f"{args.new}: {run['num_correct']:g}/{run['num_problems']}, server seed {seed}, from {args.old}")


if __name__ == "__main__":
    main()
