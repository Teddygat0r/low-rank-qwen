"""Run benchmarks against a running SGLang server and save the graded results.

    python scripts/bench.py --port 30000 --label dense gsm8k:1000 mmlu:500

All problems of a benchmark are sent at once, so the server batches them. Decoding is greedy,
except for benchmarks that use the model's reasoning mode (see `Benchmark.sampling`).
Results land in `<out-dir>/<benchmark>/<label>.json`. With `--part 2/3` a run takes every third problem from the
second on and its file is called `<label>.part2of3.json`; `--merge` joins the parts of a benchmark:

    python scripts/bench.py --merge --label dense livecodebench:131

`--seed 3` gives every answer a random seed of its own, made from 3 and the problem's id, and saves it with the answer.
The same seed then draws the same random numbers again, whatever else the server is doing. The answers can still come
out different: the sums of a GPU depend on which requests share a batch, and one other token changes all that follow.

`--together` sends the questions of all benchmarks at once, so that the server has more to do at a time and waits for the
longest answers only once. `--resume` saves every answer as soon as it is there, in `<label>.answers.jsonl`; a job that was
stopped and starts again then asks only for the others.

If no answer of a reasoning benchmark shows where the reasoning ends, the tag was lost on the way and all answers count
as wrong. The results are saved then too, but the script fails.
"""

import argparse
import asyncio
import dataclasses
import hashlib
import json
import sys
import time
from pathlib import Path

import aiohttp

from lowrank_qwen.data import BENCHMARKS, END_OF_REASONING, Benchmark, Problem


def answer_seed(seed: int, problem: str) -> int:
    """The random seed for the answer to `problem` in run `seed`. It does not depend on the format of the states."""
    return int.from_bytes(hashlib.sha256(f"{seed}/{problem}".encode()).digest()[:4]) >> 1  # fits into 31 bits


async def solve(
    session: aiohttp.ClientSession, url: str, benchmark: Benchmark, problem: Problem, seed: int | None = None
) -> dict:
    request = {
        "model": "default",
        "messages": [{"role": "user", "content": problem.prompt}],
        "max_tokens": benchmark.max_tokens,
        **benchmark.sampling,
        "chat_template_kwargs": {"enable_thinking": benchmark.thinking},
    }
    if seed is not None:
        request["seed"] = answer_seed(seed, problem.id)
    if problem.start_of_reply:
        request["messages"].append({"role": "assistant", "content": problem.start_of_reply})
        request["continue_final_message"] = True
    if benchmark.thinking:
        # In Qwen4's tokenizer `</think>` is a special token, which servers leave out of the text by default. The token
        # that ends the answer is special too, but SGLang drops it in any case.
        request["skip_special_tokens"] = False
    async with session.post(url, json=request) as response:
        response.raise_for_status()
        body = await response.json()
    choice = body["choices"][0]
    # The server runs without a reasoning parser, so the reasoning block is part of the content.
    text = choice["message"]["content"] or ""
    if benchmark.runs_programs:  # in a thread, so that the other answers keep coming in
        extracted, correct = await asyncio.to_thread(benchmark.grade, text, problem.answer)
    else:
        extracted, correct = benchmark.grade(text, problem.answer)
    return {
        "id": problem.id,
        "seed": request.get("seed"),
        "answer": problem.answer,
        "extracted": extracted,
        "correct": correct,
        "finish_reason": choice["finish_reason"],
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "completion_tokens": body["usage"]["completion_tokens"],
        "response": text,
    }


async def run(url: str, benchmark: Benchmark, chosen: slice, seed: int | None, journal: Path | None = None) -> dict:
    """The graded answers. Those in the file `journal` are not asked for again, and new ones are added to it."""
    done = saved_answers(journal, seed) if journal else {}

    async def answer(session: aiohttp.ClientSession, problem: Problem) -> dict:
        if problem.id not in done:
            done[problem.id] = await solve(session, url, benchmark, problem, seed)
            if journal:
                save_answer(journal, done[problem.id])
        return done[problem.id]

    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    started = time.time()
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        problems = await asyncio.gather(*(answer(session, p) for p in benchmark.problems[chosen]))
    return summary(problems, time.time() - started)


def save_answer(journal: Path, answer: dict) -> None:
    with open(journal, "a") as file:
        file.write(json.dumps(answer) + "\n")


def saved_answers(journal: Path, seed: int) -> dict[str, dict]:
    """The answers of run `seed` in `journal`, by problem. The last line can be cut off, if the job was stopped there."""
    if not journal.exists():
        return {}
    lines = journal.read_text().split("\n")
    if lines.pop():  # does not end in a newline
        journal.write_text("".join(line + "\n" for line in lines))
    answers = {answer["id"]: answer for answer in map(json.loads, lines)}
    if any(answer["seed"] != answer_seed(seed, problem) for problem, answer in answers.items()):
        raise ValueError(f"{journal} has answers of a run with another seed")
    return answers


def summary(problems: list[dict], seconds: float) -> dict:
    generated = sum(p["completion_tokens"] for p in problems)
    return {
        "accuracy": sum(p["correct"] for p in problems) / len(problems),
        "num_problems": len(problems),
        "num_correct": sum(p["correct"] for p in problems),
        "num_without_answer": sum(p["extracted"] is None for p in problems),
        "num_truncated": sum(p["finish_reason"] == "length" for p in problems),
        "mean_completion_tokens": generated / len(problems),
        "seconds": seconds,
        "generated_tokens_per_second": generated / seconds,
        "problems": problems,
    }


def lost_the_tag(benchmark: Benchmark, problems: list[dict]) -> bool:
    """Whether the grader could not find a single end of the reasoning."""
    return benchmark.thinking and not any(END_OF_REASONING in p["response"] for p in problems)


def merge(folder: Path, label: str, ids: list[str]) -> dict:
    """The run that the parts of `label` make up, with the problems `ids`; `seconds` is the sum over the parts."""
    parts = [json.loads(path.read_text()) for path in folder.glob(f"{label}.part*of*.json")]
    problems = {p["id"]: p for part in parts for p in part["problems"]}
    if set(problems) != set(ids) or sum(len(part["problems"]) for part in parts) != len(ids):
        raise ValueError(f"the {len(parts)} parts of {label} in {folder} do not make up the {len(ids)} problems")
    return summary([problems[i] for i in ids], sum(part["seconds"] for part in parts))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks", nargs="+", help=f"NAME:LIMIT with NAME from {sorted(BENCHMARKS)}")
    parser.add_argument("--port", type=int, help="of the server; not needed for --merge")
    parser.add_argument("--label", required=True, help="name of the served configuration")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--part", default="1/1", help="I/N: only every Nth problem, from the Ith on")
    parser.add_argument("--max-tokens", type=int, help="cut answers off here instead of at the benchmark's own limit")
    parser.add_argument("--seed", type=int, help="number of this run; without it the server draws as it likes")
    parser.add_argument("--skip-existing", action="store_true", help="leave out benchmarks whose result is there")
    parser.add_argument("--together", action="store_true", help="ask the questions of all benchmarks at once")
    parser.add_argument("--resume", action="store_true", help="save every answer and go on from there; needs --seed")
    parser.add_argument("--merge", action="store_true", help="join the parts that were run before")
    args = parser.parse_args()
    if not args.merge and args.port is None:
        parser.error("--port is needed")
    if args.resume and args.seed is None:
        parser.error("--resume needs --seed")
    part, parts = map(int, args.part.split("/"))

    url, lost = f"http://127.0.0.1:{args.port}/v1/chat/completions", []

    async def one(spec: str) -> None:
        name, limit = spec.split(":")
        folder = Path(args.out_dir) / name
        path = folder / (args.label + (f".part{part}of{parts}" if parts > 1 and not args.merge else "") + ".json")
        if args.skip_existing and path.exists():
            print(f"{path} exists, leaving it out", flush=True)
            return
        benchmark = BENCHMARKS[name](int(limit))
        if args.max_tokens:
            benchmark = dataclasses.replace(benchmark, max_tokens=args.max_tokens)
        if args.merge:
            graded = merge(folder, args.label, [p.id for p in benchmark.problems])
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            journal = path.with_suffix(".answers.jsonl") if args.resume else None
            graded = await run(url, benchmark, slice(part - 1, None, parts), args.seed, journal)
        about = {"benchmark": name, "label": args.label, "max_tokens": benchmark.max_tokens}
        result = {**about, "seed": args.seed, "sampling": benchmark.sampling, **graded}
        path.parent.mkdir(parents=True, exist_ok=True)
        unfinished = path.with_suffix(".tmp")  # a job that is stopped here must not leave half a result behind
        unfinished.write_text(json.dumps(result, indent=1))
        unfinished.rename(path)
        if args.resume:
            path.with_suffix(".answers.jsonl").unlink()  # all of it is in the result
        print(
            f"{name} [{args.label}]: {result['num_correct']:g}/{result['num_problems']} = {result['accuracy']:.1%}, "
            f"{result['num_without_answer']} without answer, {result['num_truncated']} truncated, "
            f"{result['mean_completion_tokens']:.0f} tokens/answer, "
            f"{result['generated_tokens_per_second']:.0f} tokens/s over {result['seconds']:.0f}s",
            flush=True,
        )
        if lost_the_tag(benchmark, result["problems"]):
            lost.append(name)

    async def ask_all() -> None:
        if args.together:
            await asyncio.gather(*map(one, args.benchmarks))
        else:
            for spec in args.benchmarks:
                await one(spec)

    asyncio.run(ask_all())
    if lost:
        sys.exit(f"ERROR: no answer of {', '.join(lost)} contains {END_OF_REASONING}, so all count as without answer")


if __name__ == "__main__":
    main()
