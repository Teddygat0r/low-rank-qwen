"""Run benchmarks against a running SGLang server and save the graded results.

    python scripts/bench.py --port 30000 --label dense gsm8k:1000 mmlu:500

All problems of a benchmark are sent at once, so the server batches them. Decoding is greedy,
except for benchmarks that use the model's reasoning mode (see `Benchmark.sampling`).
Results land in `<out-dir>/<benchmark>/<label>.json`.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import aiohttp

from lowrank_qwen.data import BENCHMARKS, Benchmark, Problem


async def solve(session: aiohttp.ClientSession, url: str, benchmark: Benchmark, problem: Problem) -> dict:
    request = {
        "model": "default",
        "messages": [{"role": "user", "content": problem.prompt}],
        "max_tokens": benchmark.max_tokens,
        **benchmark.sampling,
        "chat_template_kwargs": {"enable_thinking": benchmark.thinking},
    }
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
        "answer": problem.answer,
        "extracted": extracted,
        "correct": correct,
        "finish_reason": choice["finish_reason"],
        "prompt_tokens": body["usage"]["prompt_tokens"],
        "completion_tokens": body["usage"]["completion_tokens"],
        "response": text,
    }


async def run(url: str, benchmark: Benchmark) -> dict:
    connector = aiohttp.TCPConnector(limit=0)
    timeout = aiohttp.ClientTimeout(total=None)
    started = time.time()
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        problems = await asyncio.gather(*(solve(session, url, benchmark, p) for p in benchmark.problems))
    seconds = time.time() - started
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks", nargs="+", help=f"NAME:LIMIT with NAME from {sorted(BENCHMARKS)}")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True, help="name of the served configuration")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"
    for spec in args.benchmarks:
        name, limit = spec.split(":")
        result = {"benchmark": name, "label": args.label, **asyncio.run(run(url, BENCHMARKS[name](int(limit))))}
        path = Path(args.out_dir) / name / f"{args.label}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=1))
        print(
            f"{name} [{args.label}]: {result['num_correct']}/{result['num_problems']} = {result['accuracy']:.1%}, "
            f"{result['num_without_answer']} without answer, {result['num_truncated']} truncated, "
            f"{result['mean_completion_tokens']:.0f} tokens/answer, "
            f"{result['generated_tokens_per_second']:.0f} tokens/s over {result['seconds']:.0f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
