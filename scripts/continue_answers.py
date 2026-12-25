"""Hand half-finished HMMT answers to a running SGLang server and see how many end right.

    sbatch -p background --time=00:40:00 slurm/continue.sbatch CONFIG OUT --problems 8 9 --after 32768 NAME=RESULT.json ...

Is it the state or the text that goes wrong when a compressed model fails? Each `NAME=RESULT.json` is a result of
`scripts/bench.py`. Of its answers that go on after `--after` tokens, the text up to there (to the end of a line) becomes
the prompt, and the server writes the rest, up to `--total` tokens (the benchmark allows 81,920). A server reads a prompt with
full-size states, so whatever the state of the first model had lost is back, and only its text stays.

The benchmark's presence penalty counts the tokens of an answer. Here the first part of the answer is in the prompt, so
its tokens get the same penalty as a fixed bias.
"""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from lowrank_qwen.data import BENCHMARKS, REASONING_SAMPLING


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", metavar="NAME=RESULT.json")
    parser.add_argument("--model", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--problems", nargs="+", required=True)
    parser.add_argument("--after", type=int, default=32768)
    parser.add_argument("--total", type=int, default=81920)
    parser.add_argument("--part", default="1/1", help="I/N: only every Nth of these answers, from the Ith on")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    benchmark = BENCHMARKS["hmmt"](10**6)
    problems = {problem.id: problem for problem in benchmark.problems}
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sampling = {k: v for k, v in REASONING_SAMPLING.items() if k != "presence_penalty"}
    chosen = []
    connector, timeout = aiohttp.TCPConnector(limit=0), aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:

        async def finish(name: str, answer: dict) -> dict:
            problem = problems[answer["id"]]
            chat = [{"role": "user", "content": problem.prompt}]
            start = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = tokenizer(answer["response"], add_special_tokens=False).input_ids[: args.after]
            text = tokenizer.decode(ids)
            text = text[: text.rindex("\n") + 1]
            ids = tokenizer(text, add_special_tokens=False).input_ids
            bias = {str(i): -REASONING_SAMPLING["presence_penalty"] for i in set(ids)}
            body = {
                "input_ids": tokenizer(start, add_special_tokens=False).input_ids + ids,
                "sampling_params": sampling | {"max_new_tokens": args.total - len(ids), "logit_bias": bias},
            }
            async with session.post(f"http://127.0.0.1:{args.port}/generate", json=body) as response:
                response.raise_for_status()
                result = await response.json()
            extracted, correct = benchmark.grade(text + result["text"], problem.answer)
            meta = result["meta_info"]
            return {
                "from": name,
                "id": answer["id"],
                "extracted": extracted,
                "correct": correct,
                # As the first model went on itself, within the same length.
                "correct_before": answer["correct"] and answer["completion_tokens"] <= args.total,
                "finish_reason": meta["finish_reason"]["type"],
                "prefix_tokens": len(ids),
                "completion_tokens": meta["completion_tokens"],
                "prefix": text,
                "response": result["text"],
            }

        for entry in args.results:
            name, path = entry.split("=", 1)
            for answer in json.loads(Path(path).read_text())["problems"]:
                if answer["id"].split("/")[0] in args.problems and answer["completion_tokens"] > args.after + 256:
                    chosen.append((name, answer))
        part, parts = map(int, args.part.split("/"))
        done = await asyncio.gather(*(finish(*x) for x in chosen[part - 1 :: parts]))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(done, indent=1))
    for name in dict.fromkeys(x["from"] for x in done):
        mine = [x for x in done if x["from"] == name]
        print(
            f"text by {name}: {sum(x['correct'] for x in mine)} of {len(mine)} right, "
            f"{sum(x['finish_reason'] == 'length' for x in mine)} without an end; the first model itself: "
            f"{sum(x['correct_before'] for x in mine)}",
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(main())
