"""Measure the decode speed of a running server for several batch sizes and prompt lengths.

    python scripts/throughput.py --port 30000 --label dense
    python scripts/throughput.py --port 30000 --label vllm-bf16 --engine openai --contexts 4096 16384 --batch-sizes 1 32

    python scripts/throughput.py --port 30000 --label dense-mtp3-bf16 --text aime --window 1024

For each point of the grid, `batch` different prompts of exactly `context` tokens are sent at once and decoded greedily,
ignoring the end-of-sequence token. The answers are streamed. Counting starts when every request is decoding and stops
when the first one is done, so prompt processing drops out: decode speed is the tokens all requests received in between
over the time in between. The prompt time runs from sending to the last request's first token.

The text matters only to servers that guess tokens ahead (`dense-mtp3-bf16`): repetitive text is easier to guess. For them
use `--text aime` or `--text code`, contest problems that the model reasons about for thousands of tokens, with a window
of 1024: the first few hundred tokens mostly repeat the question. For SGLang the results also hold the tokens gained per
check of the guesses, and the share of timed tokens after the natural end of an answer, which should be zero.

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
from dataclasses import dataclass
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from lowrank_qwen import livecodebench
from lowrank_qwen.data import BENCHMARKS, cached_split
from lowrank_qwen.hf_reference import MODEL_NAME

PROMPT_TOKENS = 128
WINDOW = 256  # tokens per request that are timed, at least; see --window
STREAM_INTERVAL = 16  # what slurm/env.sh starts every server with
PREFILL_CHUNK = 8192  # likewise; prompt tokens per step
KEPT_CHARACTERS = 160  # of each answer

POSITIONS = 128  # tokens gained per check are listed for this many tokens at a time

# When a group of tokens arrived, how many tokens there were by then, and how many checks of guesses it took.
Events = list[tuple[float, int, int]]


@dataclass
class Answer:
    events: Events
    text: str
    natural_end: float  # how many tokens the answer had when the model wanted to stop; infinity if it did not


def prompts(count: int, length: int = PROMPT_TOKENS, text: str = "gsm8k") -> list[list[int]]:
    """`count` different prompts of exactly `length` tokens."""
    return gsm8k_prompts(count, length) if text == "gsm8k" else reasoning_prompts(count, length, PROBLEMS[text]())


PROBLEMS = {
    "aime": lambda: [row["Question"] for row in cached_split("di-zhang-fdu/AIME_1983_2024", "default", "train")],
    "code": lambda: [livecodebench.prompt(row) for row in livecodebench.problems().values()],
}


def reasoning_prompts(count: int, length: int, problems: list[str]) -> list[list[int]]:
    """Chats that ask for one problem after a reasoning block, filled up in front with other problems."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    chat = [{"role": "user", "content": "PROBLEM"}]
    template = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    before, after = template.split("PROBLEM")
    parts = [before, "\n\nIgnore the text above. Solve this problem:\n\n", after]
    before, request, after = tokenizer(parts, add_special_tokens=False).input_ids
    problems = tokenizer([problem + "\n\n" for problem in problems], add_special_tokens=False).input_ids
    room = length - len(before + request + after)
    fitting = [problem for problem in problems if len(problem) <= room]
    batch = []
    for i in range(count):
        problem = fitting[i % len(fitting)]
        others = [token for other in random.Random(i).sample(problems, len(problems)) for token in other]
        filler = others[len(others) - (room - len(problem)) :]
        batch.append(before + filler + request + problem + after)
    assert all(len(prompt) == length for prompt in batch)
    return batch


def gsm8k_prompts(count: int, length: int) -> list[list[int]]:
    """GSM8K questions in a row, cut off anywhere."""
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
    def read(body: dict, text: str) -> tuple[int, int, str]:
        return body["meta_info"]["completion_tokens"], body["meta_info"].get("spec_verify_ct", 0), body["text"]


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
    def read(body: dict, text: str) -> tuple[int, int, str]:
        return body["usage"]["completion_tokens"], 0, text + "".join(choice["text"] for choice in body["choices"])


ENGINES = {"sglang": SGLang, "openai": OpenAI}
STOP_TOKENS = {248044, 248046}  # <|endoftext|> and <|im_end|>


async def answer(session: aiohttp.ClientSession, url: str, engine, input_ids: list[int], new_tokens: int) -> Answer:
    events, text, output_ids = [], "", []
    async with session.post(url + engine.path, json=engine.request(input_ids, new_tokens)) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            now, body = time.perf_counter(), json.loads(line[6:])
            assert "error" not in body, body
            count, checks, text = engine.read(body, text)
            output_ids = body.get("output_ids", [])  # all of them so far; only SGLang sends them
            if count > (events[-1][1] if events else 0):
                events.append((now, count, checks))
    assert events[-1][1] == new_tokens, f"{events[-1][1]} tokens instead of {new_tokens}"
    return Answer(events, text, next((i for i, token in enumerate(output_ids) if token in STOP_TOKENS), math.inf))


async def decode(url: str, engine, batch: list[list[int]], new_tokens: int) -> tuple[float, list[Answer]]:
    """Send all prompts at once. Returns when they were sent, and the answers."""
    timeout = aiohttp.ClientTimeout(total=None)
    connector = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout, read_bufsize=2**20) as session:
        started = time.perf_counter()
        answers = await asyncio.gather(*(answer(session, url, engine, input_ids, new_tokens) for input_ids in batch))
    return started, answers


def tokens_at(events: Events, moment: float) -> float:
    """How many tokens a request had at `moment`, taking the tokens of a group as evenly spread."""
    after = next(i for i, (arrived, *_) in enumerate(events) if arrived >= moment)
    if after == 0:
        return events[0][1]
    (t0, n0, _), (t1, n1, _) = events[after - 1 : after + 1]
    return n0 + (n1 - n0) * (moment - t0) / (t1 - t0)


def decode_speed(answers: list[Events]) -> tuple[float, float]:
    """Tokens per second while all requests decode, and the tokens per request this was measured over."""
    # From the second group on: the time between two groups of an early request can contain another one's prompt.
    start = max(events[1][0] for events in answers)
    stop = min(events[-1][0] for events in answers)
    assert stop > start, "the first request was done before the last one started: raise the number of new tokens"
    tokens = sum(tokens_at(events, stop) - tokens_at(events, start) for events in answers)
    return tokens / (stop - start), tokens / len(answers)


def per_check(answers: list[Answer], start: float, stop: float) -> float | None:
    """Tokens gained per check of the guesses, over the groups that hold tokens `start` to `stop` of an answer."""
    tokens = checks = 0
    for events in (answer.events for answer in answers):
        for (_, n0, c0), (_, n1, c1) in zip(events, events[1:]):
            if start <= n0 and n1 <= stop:
                tokens, checks = tokens + n1 - n0, checks + c1 - c0
    return tokens / checks if checks else None


def text_statistics(answers: list[Answer], new_tokens: int) -> dict:
    """What the text of the answers does to the speed of guessing ahead."""
    counted = sum(answer.events[-1][1] for answer in answers)
    past_end = sum(max(0, answer.events[-1][1] - answer.natural_end) for answer in answers)
    # Groups do not start at round numbers, so every position reaches a little into the next one.
    positions = range(0, new_tokens, POSITIONS)
    split = {"answer": [0, 0], "past_end": [0, 0]}
    for answer in answers:
        for (_, n0, c0), (_, n1, c1) in zip(answer.events, answer.events[1:]):
            if n1 <= answer.natural_end or n0 >= answer.natural_end:
                part = split["answer" if n1 <= answer.natural_end else "past_end"]
                part[0], part[1] = part[0] + n1 - n0, part[1] + c1 - c0
    return {
        "ended": sum(answer.natural_end < math.inf for answer in answers),
        "share_past_end": past_end / counted,
        "per_check": {part: tokens / checks if checks else None for part, (tokens, checks) in split.items()},
        "per_check_by_position": [per_check(answers, start, start + POSITIONS + STREAM_INTERVAL) for start in positions],
    }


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
    parser.add_argument("--text", choices=["gsm8k", *PROBLEMS], default="gsm8k", help="what the prompts are made of")
    parser.add_argument("--window", type=int, default=WINDOW, help="tokens per request that are timed, at least")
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
        all_prompts = prompts(max(args.batch_sizes), context, args.text)
        for batch_size in args.batch_sizes:
            new_tokens = args.window + 3 * STREAM_INTERVAL
            if engine.decodes_during_prompts:  # the first request must not be done before the last one starts
                new_tokens += math.ceil(1.2 * batch_size * context / PREFILL_CHUNK)
            if batch_size * (context + new_tokens) > args.cache_tokens:
                print(f"[{args.label}] {batch_size} x {context}: skipped, does not fit", flush=True)
                continue
            point = {"batch": batch_size, "context": context, "tokens_per_second": [], "prompt_seconds": []}
            point |= {"text": args.text, "asked_window": args.window, "window": [], "answers": [], "statistics": []}
            for _ in range(args.repeats):
                started, answers = asyncio.run(decode(url, engine, all_prompts[:batch_size], new_tokens))
                all_events = [answer.events for answer in answers]
                speed, window = decode_speed(all_events)
                point["tokens_per_second"].append(speed)
                point["window"].append(window)
                point["prompt_seconds"].append(max(events[0][0] for events in all_events) - started)
                point["answers"].append([answer.text[:KEPT_CHARACTERS] for answer in answers])
                point["statistics"].append(text_statistics(answers, new_tokens))
            points.append(point)
            speeds = point["tokens_per_second"]
            print(
                f"[{args.label}] {batch_size} x {context}: {statistics.median(speeds):.0f} tokens/s "
                f"({min(speeds):.0f}-{max(speeds):.0f}, over {min(point['window']):.0f}+ tokens each), "
                f"prompts {statistics.median(point['prompt_seconds']):.2f} s, "
                f"{point['statistics'][-1]['ended']} ended, per check {point['statistics'][-1]['per_check']}",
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
