"""Measure the decode throughput of a running SGLang server.

    python scripts/throughput.py --port 30000 --label dense

For each batch size, that many requests with 128-token prompts are decoded at once for a fixed
number of tokens (end-of-sequence is ignored). Each batch is timed for a short and for a long
generation, several times each; the extra tokens divided by the extra time (between the medians)
is the decode throughput, free of prompt processing and request overhead. Results land in `<out-dir>/throughput/<label>.json`.
"""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from lowrank_qwen.data import BENCHMARKS
from lowrank_qwen.hf_reference import MODEL_NAME

PROMPT_TOKENS = 128
SHORT, LONG = 32, 544  # new tokens of the two timed generations


def prompts(count: int) -> list[list[int]]:
    """`count` different prompts of exactly `PROMPT_TOKENS` tokens, cut from GSM8K questions."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    text = "\n\n".join(problem.prompt for problem in BENCHMARKS["gsm8k"](1000).problems)
    ids = tokenizer(text, add_special_tokens=False).input_ids
    return [ids[i * PROMPT_TOKENS : (i + 1) * PROMPT_TOKENS] for i in range(count)]


async def seconds_to_decode(url: str, batch: list[list[int]], new_tokens: int) -> float:
    sampling = {"temperature": 0, "max_new_tokens": new_tokens, "ignore_eos": True}

    async def generate(session: aiohttp.ClientSession, input_ids: list[int]) -> None:
        async with session.post(url, json={"input_ids": input_ids, "sampling_params": sampling}) as response:
            response.raise_for_status()
            body = await response.json()
        assert body["meta_info"]["completion_tokens"] == new_tokens

    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), timeout=timeout) as session:
        started = time.time()
        await asyncio.gather(*(generate(session, input_ids) for input_ids in batch))
        return time.time() - started


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[32, 128, 256])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}/generate"
    all_prompts = prompts(max(args.batch_sizes))
    results = {}
    for batch_size in args.batch_sizes:
        batch = all_prompts[:batch_size]
        asyncio.run(seconds_to_decode(url, batch, SHORT))  # warm-up
        seconds = {SHORT: [], LONG: []}
        for _ in range(args.repeats):
            for new_tokens, timings in seconds.items():
                timings.append(asyncio.run(seconds_to_decode(url, batch, new_tokens)))
        extra_seconds = statistics.median(seconds[LONG]) - statistics.median(seconds[SHORT])
        results[batch_size] = batch_size * (LONG - SHORT) / extra_seconds
        spread = {tokens: f"{min(timings):.2f}-{max(timings):.2f} s" for tokens, timings in seconds.items()}
        print(f"[{args.label}] batch {batch_size}: {results[batch_size]:.0f} tokens/s ({spread})", flush=True)

    path = Path(args.out_dir) / "throughput" / f"{args.label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"label": args.label, "decode_tokens_per_second": results}, indent=1))


if __name__ == "__main__":
    main()
