"""Whether two servers give the same answers, and how often the guesses of one that guesses tokens ahead are right.

    python scripts/same_answers.py --port 30000 ask --label dense-mtp3 gsm8k:1000 aime:64x4096 long:16x1000
    python scripts/same_answers.py --port 30000 ask --label dense --log-probs gsm8k:64x256
    python scripts/same_answers.py compare dense dense-again dense-mtp3

`ask` sends fixed prompts, all at once and greedy, and saves the tokens of every answer to
`<out-dir>/same-answers/<text>/<label>.json`, with `--log-probs` also their log-probabilities. The texts:

* `gsm8k:N`: N GSM8K problems without reasoning, up to the end of the answer. Also says how many are solved.
  `gsm8k:NxT` stops after T tokens.
* `aime:NxT`: N AIME problems with reasoning, T tokens each, also past the end of the answer.
* `long:NxT`: the same after 16,384 tokens of other problems.

`compare` pairs the answers of the first label and of every other one by prompt. Greedy answers never agree fully: a
request's numbers are rounded differently in another batch, and one other token changes the rest. So also run the same
configuration twice, and look at how far two answers go together: `the same` is the share of tokens before the first
other one, and `differs every` the number of tokens per first difference. If both have log-probabilities, it also says
how far apart those of the shared tokens are on average.
"""

import argparse
import asyncio
import json
import math
from pathlib import Path

import aiohttp
from throughput import PROBLEMS, load_tokenizer, reasoning_prompts

from lowrank_qwen.data import BENCHMARKS

LONG = 16_384


async def ask(url: str, prompts: list[list[int]], sampling: dict, log_probs: bool) -> list[dict]:
    async def one(session, input_ids):
        body = {"input_ids": input_ids, "sampling_params": {"temperature": 0, **sampling}}
        if log_probs:
            body["return_logprob"] = True
        async with session.post(f"{url}/generate", json=body) as response:
            response.raise_for_status()
            answer = await response.json()
        meta = answer["meta_info"]
        kept = {"text": answer["text"], "tokens": answer["output_ids"], "checks": meta.get("spec_verify_ct", 0)}
        if log_probs:
            kept["log_p"] = [log_p for log_p, *_ in meta["output_token_logprobs"]]
        return kept

    timeout, connector = aiohttp.ClientTimeout(total=None), aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        return await asyncio.gather(*(one(session, prompt) for prompt in prompts))


def run(url: str, spec: str, log_probs: bool) -> list[dict]:
    name, size = spec.split(":")
    if name == "gsm8k":
        count, _, most_tokens = size.partition("x")
        benchmark, tokenizer = BENCHMARKS["gsm8k"](int(count)), load_tokenizer()
        chats = [[{"role": "user", "content": problem.prompt}] for problem in benchmark.problems]
        texts = tokenizer.apply_chat_template(chats, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts = tokenizer(texts, add_special_tokens=False).input_ids
        sampling = {"max_new_tokens": int(most_tokens or benchmark.max_tokens)}
        answers = asyncio.run(ask(url, prompts, sampling, log_probs))
        for answer, problem in zip(answers, benchmark.problems, strict=True):
            answer["correct"] = benchmark.grade(answer["text"], problem.answer)[1]
        return answers
    count, new_tokens = map(int, size.split("x"))
    prompts = reasoning_prompts(count, {"aime": 1024, "long": LONG}[name], PROBLEMS["aime"]())
    return asyncio.run(ask(url, prompts, {"max_new_tokens": new_tokens, "ignore_eos": True}, log_probs))


def tokens_per_check(answers: list[dict]) -> float | None:
    checks = sum(answer["checks"] for answer in answers)  # the prompt gives the first token
    return sum(len(answer["tokens"]) - 1 for answer in answers) / checks if checks else None


def first_difference(one: list[int], other: list[int]) -> int | None:
    if one == other:
        return None
    return next((i for i, (x, y) in enumerate(zip(one, other)) if x != y), min(len(one), len(other)))


def compare(one: list[dict], other: list[dict]) -> str:
    pairs = [(x["tokens"], y["tokens"]) for x, y in zip(one, other, strict=True)]
    differences = [first_difference(*pair) for pair in pairs]
    together = sum(len(x) if d is None else d for (x, _), d in zip(pairs, differences))
    count = sum(d is not None for d in differences)
    share = together / sum(len(x) for x, _ in pairs)
    text = f"{len(pairs) - count}/{len(pairs)} answers identical, {share:.1%} the same"
    text += f", differs every {together / count:.0f} tokens" if count else ""
    if "log_p" in one[0] and "log_p" in other[0]:
        gaps = []
        for x, y, first in zip(one, other, differences):
            gaps += [abs(p - q) for p, q in zip(x["log_p"][:first], y["log_p"][:first])]
        if gaps:
            text += f", mean log-probability gap {sum(gaps) / len(gaps):.4f} (largest {max(gaps):.2f})"
    if "correct" in one[0]:
        better = sum(y["correct"] > x["correct"] for x, y in zip(one, other))
        worse = sum(y["correct"] < x["correct"] for x, y in zip(one, other))
        error = 1.96 * math.sqrt(better + worse - (better - worse) ** 2 / len(pairs)) / len(pairs)
        solved = [sum(answer["correct"] for answer in answers) for answers in (one, other)]
        text += f"; solves {solved[1]} against {solved[0]} ({better} won, {worse} lost, "
        text += f"{(better - worse) / len(pairs):+.1%} ± {error:.1%})"
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--port", type=int, help="of the server, for `ask`")
    commands = parser.add_subparsers(dest="command", required=True)
    asking = commands.add_parser("ask")
    asking.add_argument("texts", nargs="+")
    asking.add_argument("--label", required=True)
    asking.add_argument("--log-probs", action="store_true")
    comparing = commands.add_parser("compare")
    comparing.add_argument("reference")
    comparing.add_argument("labels", nargs="+")
    args = parser.parse_args()
    folder = Path(args.out_dir) / "same-answers"

    if args.command == "ask":
        if args.port is None:
            parser.error("`ask` needs --port")
        for spec in args.texts:
            answers = run(f"http://127.0.0.1:{args.port}", spec, args.log_probs)
            path = folder / spec.split(":")[0] / f"{args.label}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"spec": spec, "answers": answers}))
            length = sum(len(answer["tokens"]) for answer in answers) / len(answers)
            line = f"{spec} [{args.label}]: {length:.0f} tokens per answer"
            if "correct" in answers[0]:
                line += f", {sum(a['correct'] for a in answers)} of {len(answers)} solved"
            if (kept := tokens_per_check(answers)) is not None:
                line += f", {kept:.3f} tokens per check"
            print(line, flush=True)
        return
    for text in sorted(folder.iterdir()):
        for label in args.labels:
            paths = [text / f"{name}.json" for name in (args.reference, label)]
            if all(path.exists() for path in paths):
                one, other = (json.loads(path.read_text()) for path in paths)
                assert one["spec"] == other["spec"], text
                result = compare(one["answers"], other["answers"])
                print(f"{one['spec']}, {label} against {args.reference}: {result}")


if __name__ == "__main__":
    main()
