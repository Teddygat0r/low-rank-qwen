"""Measure the decode speed of a running server for several batch sizes and prompt lengths.

    python scripts/throughput.py --port 30000 --label dense
    python scripts/throughput.py --port 30000 --label vllm-bf16 --engine openai --contexts 4096 16384 --batch-sizes 1 32

For each point of the grid, `batch` different prompts of exactly `context` tokens are sent at once and decoded greedily,
ignoring the end-of-sequence token. The answers are streamed. Counting starts when every request is decoding and stops
when the first one is done, so prompt processing drops out: decode speed is the tokens all requests received in between
over the time in between. The prompt time runs from sending to the last request's first token.

The server must send tokens in groups (`--stream-interval 16` or the like), or this client becomes the bottleneck.
Points whose tokens do not fit the server's cache are skipped, see `--cache-tokens`. The results, with every repeat and
the start of every answer (`scripts/speed_table.py` compares them), land in `<out-dir>/throughput/<label>.json`.
"""

import argparse
import asyncio
import json
import math
import random
import statistics
import subprocess
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from lowrank_qwen.data import BENCHMARKS
from lowrank_qwen.hf_reference import MODEL_NAME

PROMPT_TOKENS = 128
WINDOW = 256  # tokens per request that are timed, at least
STREAM_INTERVAL = 16  # what slurm/env.sh starts every server with
PREFILL_CHUNK = 8192  # likewise; prompt tokens per step
KEPT_CHARACTERS = 160  # of each answer

Events = list[tuple[float, int]]  # when a group of tokens arrived, and how many tokens there were by then


def prompts(count: int, length: int = PROMPT_TOKENS) -> list[list[int]]:
    """`count` different prompts of exactly `length` tokens, made of GSM8K questions."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    problems = [problem.prompt + "\n\n" for problem in BENCHMARKS["gsm8k"](1000).problems]
    if length <= PROMPT_TOKENS:
        ids = tokenizer("".join(problems), add_special_tokens=False).input_ids
        return [ids[i * length : (i + 1) * length] for i in range(count)]
    questions = tokenizer(problems, add_special_tokens=False).input_ids
    batch = []
    for i in range(count):  # every prompt has the questions in its own order
        shuffled = random.Random(i).sample(questions, len(questions))
        batch.append([token for question in shuffled for token in question][:length])
    assert all(len(prompt) == length for prompt in batch)
    return batch


class SGLang:
    path = "/generate"
    # Running requests wait while prompts are processed, so all of them start decoding together.
    decodes_during_prompts = False

    @staticmethod
    def request(input_ids: list[int], new_tokens: int) -> dict:
        sampling = {"temperature": 0, "max_new_tokens": new_tokens, "ignore_eos": True}
        return {"input_ids": input_ids, "sampling_params": sampling, "stream": True}

    @staticmethod
    def read(body: dict, text: str) -> tuple[int, str]:
        return body["meta_info"]["completion_tokens"], body["text"]


class OpenAI:
    """The completions endpoint of vLLM and TensorRT-LLM."""

    path = "/v1/completions"
    decodes_during_prompts = True

    @staticmethod
    def request(input_ids: list[int], new_tokens: int) -> dict:
        return {
            "model": "default",
            "prompt": input_ids,
            "max_tokens": new_tokens,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True},
        }

    @staticmethod
    def read(body: dict, text: str) -> tuple[int, str]:
        return body["usage"]["completion_tokens"], text + "".join(choice["text"] for choice in body["choices"])


ENGINES = {"sglang": SGLang, "openai": OpenAI}


async def answer(session: aiohttp.ClientSession, url: str, engine, input_ids: list[int], new_tokens: int):
    events, text = [], ""
    async with session.post(url + engine.path, json=engine.request(input_ids, new_tokens)) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            now, body = time.perf_counter(), json.loads(line[6:])
            assert "error" not in body, body
            count, text = engine.read(body, text)
            if count > (events[-1][1] if events else 0):
                events.append((now, count))
    assert events[-1][1] == new_tokens, f"{events[-1][1]} tokens instead of {new_tokens}"
    return events, text


async def decode(url: str, engine, batch: list[list[int]], new_tokens: int) -> tuple[float, list[Events], list[str]]:
    """Send all prompts at once. Returns when they were sent, and each request's events and answer."""
    timeout = aiohttp.ClientTimeout(total=None)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, read_bufsize=2**20) as session:
        started = time.perf_counter()
        answers = await asyncio.gather(*(answer(session, url, engine, input_ids, new_tokens) for input_ids in batch))
    return started, [events for events, _ in answers], [text for _, text in answers]


def tokens_at(events: Events, moment: float) -> float:
    """How many tokens a request had at `moment`, taking the tokens of a group as evenly spread."""
    after = next(i for i, (arrived, _) in enumerate(events) if arrived >= moment)
    if after == 0:
        return events[0][1]
    (t0, n0), (t1, n1) = events[after - 1 : after + 1]
    return n0 + (n1 - n0) * (moment - t0) / (t1 - t0)


def decode_speed(answers: list[Events]) -> tuple[float, float]:
    """Tokens per second while all requests decode, and the tokens per request this was measured over."""
    # From the second group on: the time between two groups of an early request can contain another one's prompt.
    start = max(events[1][0] for events in answers)
    stop = min(events[-1][0] for events in answers)
    assert stop > start, "the first request was done before the last one started: raise the number of new tokens"
    tokens = sum(tokens_at(events, stop) - tokens_at(events, start) for events in answers)
    return tokens / (stop - start), tokens / len(answers)


def gpu_memory() -> int:
    """MiB in use on this job's GPU."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.run(query, capture_output=True, text=True, check=True).stdout.split()[0])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--engine", choices=ENGINES, default="sglang")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 256])
    parser.add_argument("--contexts", type=int, nargs="+", default=[PROMPT_TOKENS], help="prompt lengths in tokens")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cache-tokens", type=int, default=2_600_000, help="skip points that need more than this")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    url, engine = f"http://127.0.0.1:{args.port}", ENGINES[args.engine]
    for batch_size in args.batch_sizes:  # warm-up: compiles what is left to compile
        asyncio.run(decode(url, engine, prompts(batch_size), 2 * STREAM_INTERVAL + 1))
    if max(args.contexts) > PREFILL_CHUNK:
        asyncio.run(decode(url, engine, prompts(2, 2 * PREFILL_CHUNK), 2 * STREAM_INTERVAL + 1))

    points = []
    for context in args.contexts:
        all_prompts = prompts(max(args.batch_sizes), context)
        for batch_size in args.batch_sizes:
            new_tokens = WINDOW + 3 * STREAM_INTERVAL
            if engine.decodes_during_prompts:  # the first request must not be done before the last one starts
                new_tokens += math.ceil(1.2 * batch_size * context / PREFILL_CHUNK)
            if batch_size * (context + new_tokens) > args.cache_tokens:
                print(f"[{args.label}] {batch_size} x {context}: skipped, does not fit", flush=True)
                continue
            point = {"batch": batch_size, "context": context, "tokens_per_second": [], "prompt_seconds": []}
            point |= {"window": [], "answers": []}
            for _ in range(args.repeats):
                started, answers, texts = asyncio.run(decode(url, engine, all_prompts[:batch_size], new_tokens))
                speed, window = decode_speed(answers)
                point["tokens_per_second"].append(speed)
                point["window"].append(window)
                point["prompt_seconds"].append(max(events[0][0] for events in answers) - started)
                point["answers"].append([text[:KEPT_CHARACTERS] for text in texts])
            points.append(point)
            speeds = point["tokens_per_second"]
            print(
                f"[{args.label}] {batch_size} x {context}: {statistics.median(speeds):.0f} tokens/s "
                f"({min(speeds):.0f}-{max(speeds):.0f}, over {min(point['window']):.0f}+ tokens each), "
                f"prompts {statistics.median(point['prompt_seconds']):.2f} s",
                flush=True,
            )

    result = {"label": args.label, "gpu_memory_mib": gpu_memory(), "points": points}
    # What scripts/report.py shows.
    result["decode_tokens_per_second"] = {
        p["batch"]: statistics.median(p["tokens_per_second"]) for p in points if p["context"] == args.contexts[0]
    }
    path = Path(args.out_dir) / "throughput" / f"{args.label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
