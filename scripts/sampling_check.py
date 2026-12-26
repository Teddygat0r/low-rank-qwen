"""Were the tokens of saved benchmark answers drawn from the distribution that the sampling parameters promise?

    sbatch -p background --time=00:15:00 slurm/python.sbatch scripts/sampling_check.py score DIR NAME=RESULT.json ...
    python scripts/sampling_check.py report DIR NAME ...
    sbatch -p background --time=00:15:00 slurm/serve.sbatch dense-mtp3 'scripts/sampling_check.py ask OUT.json'

`score` reads each answer once with the uncompressed Hugging Face model and rebuilds, for every token, the distribution
that the server should have drawn it from: temperature, presence penalty over the tokens so far, top-k and top-p.
`report` then compares what was drawn with what was expected: how often the most probable token, a token that the answer
already had, or the end of the reasoning. Guessing ahead (MTP) must not change any of it, and unlike two answers of a
sampled benchmark, this comparison has no luck of the draw beyond that of single tokens, of which there are millions.
`ask` draws answers with other settings than the benchmark's, which `score` reads like a result.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lowrank_qwen.data import BENCHMARKS, END_OF_REASONING, REASONING_SAMPLING

EDGES = (0, 4096, 16384, 32768, 49152, 81921)
CHECK = 4  # tokens per check with three guesses


def score_answers(model, prompts: list[list[int]], answers: list[list[int]], penalty: float, end_of_reasoning: int):
    """For every answer, per token: what was drawn and what was expected."""
    import torch

    rows = [prompt + answer[:-1] for prompt, answer in zip(prompts, answers, strict=True)]
    ids = torch.zeros(len(rows), max(map(len, rows)), dtype=torch.long)
    for i, row in enumerate(rows):  # filled up at the end, where nothing before it looks
        ids[i, : len(row)] = torch.tensor(row)
    with torch.inference_mode():
        hidden = model.model(input_ids=ids.to(model.device), use_cache=False).last_hidden_state
        for prompt, answer, states in zip(prompts, answers, hidden, strict=True):
            states = states[len(prompt) - 1 : len(prompt) - 1 + len(answer)]
            yield compare_draws(states, model.lm_head.weight, answer, penalty, end_of_reasoning)


def compare_draws(hidden, weight, answer: list[int], penalty: float, end_of_reasoning: int, block: int = 1024) -> dict:
    import torch

    tokens = torch.tensor(answer, device=hidden.device)
    first = torch.full((weight.shape[0],), len(answer), device=hidden.device)  # where the answer has each token first
    first.scatter_reduce_(0, tokens, torch.arange(len(answer), device=hidden.device), "amin")
    columns = []
    for start in range(0, len(answer), block):
        token = tokens[start : start + block]
        position = torch.arange(start, start + len(token), device=hidden.device)[:, None]
        raw = (hidden[start : start + block] @ weight.T).float() / REASONING_SAMPLING["temperature"]
        row = {}
        for kind, seen_before in {"": position, "late_": position - (CHECK - 1), "none_": position * 0}.items():
            # "late": the last three tokens are missing in the history. "none": no penalty at all.
            if kind and not penalty:
                row[kind + "log"] = row["log"]
                continue
            shift = penalty / REASONING_SAMPLING["temperature"]
            probabilities = torch.where(first < seen_before, raw - shift, raw).softmax(-1)
            top, index = probabilities.topk(REASONING_SAMPLING["top_k"])
            top = top * (top.cumsum(-1) - top <= REASONING_SAMPLING["top_p"])
            top = top / top.sum(-1, keepdim=True)
            drawn = (top * (index == token[:, None])).sum(-1)
            full = probabilities.gather(-1, token[:, None])[:, 0]
            row[kind + "log"] = (0.99 * drawn + 0.01 * full).log()
            if not kind:
                where = first[index]
                row |= {
                    "expected_log": (top * (0.99 * top + 0.01 * probabilities.gather(-1, index)).log()).sum(-1),
                    "outside": (drawn == 0).float(),
                    "first": (index[:, 0] == token).float(),
                    "expected_first": top[:, 0],
                    "seen": (first[token] < position[:, 0]).float(),
                    "expected_seen": (top * (where < position)).sum(-1),
                    "recent": ((first[token] < position[:, 0]) & (first[token] >= position[:, 0] - 3)).float(),
                    "expected_recent": (top * ((where < position) & (where >= position - 3))).sum(-1),
                    "end": (token == end_of_reasoning).float(),
                    "expected_end": (top * (index == end_of_reasoning)).sum(-1),
                }
        columns.append(row)
    return {name: torch.cat([c[name] for c in columns]).float().cpu().numpy() for name in columns[0]}


def prompt_of(tokenizer, text: str) -> list[int]:
    chat = [{"role": "user", "content": text}]
    text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    return tokenizer(text, add_special_tokens=False).input_ids


def ask(args) -> None:
    """Draw answers from a running server, with their tokens."""
    import asyncio

    import aiohttp
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sampling = REASONING_SAMPLING | {"presence_penalty": args.penalty, "max_new_tokens": args.tokens}

    async def draw(session, problem) -> dict:
        body = {"input_ids": prompt_of(tokenizer, problem.prompt), "sampling_params": sampling}
        async with session.post(f"http://127.0.0.1:{args.port}/generate", json=body) as response:
            response.raise_for_status()
            result = await response.json()
        about = result["meta_info"]
        return {
            "id": problem.id,
            "prompt_tokens": len(body["input_ids"]),
            "output_ids": result["output_ids"],
            "finish_reason": about["finish_reason"]["type"],
            "retractions": about.get("num_retractions"),
        }

    async def draw_all() -> list[dict]:
        connector, timeout = aiohttp.TCPConnector(limit=0), aiohttp.ClientTimeout(total=None)
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            return await asyncio.gather(*(draw(session, p) for p in BENCHMARKS["hmmt"](10**6).problems))

    answers = asyncio.run(draw_all())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"presence_penalty": args.penalty, "problems": answers}))
    lengths, thrown_out = [len(a["output_ids"]) for a in answers], [a["retractions"] for a in answers]
    print(f"{args.out.name}: {len(answers)} answers, {sum(lengths)} tokens, retractions {thrown_out}", flush=True)


def score(args) -> None:
    from lowrank_qwen.hf_reference import load_model

    model, tokenizer = load_model(args.model)
    problems = {p.id: p.prompt for p in BENCHMARKS["hmmt"](10**6).problems}
    end_of_reasoning, end = (tokenizer.convert_tokens_to_ids(t) for t in (END_OF_REASONING, "<|im_end|>"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in (item.split("=", 1) for item in args.results):
        saved = json.loads(Path(path).read_text())
        chosen, skipped, count = [], 0, {}
        for number, answer in enumerate(saved["problems"]):
            problem = answer["id"].split("/")[0]
            if count.get(problem, 0) >= args.samples:
                continue
            prompt = prompt_of(tokenizer, problems[answer["id"]])
            assert len(prompt) == answer["prompt_tokens"], answer["id"]
            ids = answer.get("output_ids")
            if ids is None:
                ids = tokenizer(answer["response"], add_special_tokens=False).input_ids
                ids += [end] * (answer["finish_reason"] == "stop")
                if len(ids) != answer["completion_tokens"]:  # the text does not give back the tokens that were drawn
                    skipped += 1
                    continue
            count[problem] = count.get(problem, 0) + 1
            chosen.append((len(ids), number, prompt, ids))
        penalty = saved.get("presence_penalty", REASONING_SAMPLING["presence_penalty"])
        chosen.sort(reverse=True)
        while chosen:
            size = max(1, args.batch_tokens // (chosen[0][0] + 1000))
            batch, chosen = chosen[:size], chosen[size:]
            _, numbers, prompts, answers = zip(*batch, strict=True)
            results = score_answers(model, prompts, answers, penalty, end_of_reasoning)
            for number, result in zip(numbers, results, strict=True):
                np.savez(args.out / f"{name}-{number:03d}.npz", **result)
        print(f"{name}: {sum(count.values())} answers of {len(count)} problems, {skipped} skipped", flush=True)


def report(args) -> None:
    runs = {name: [np.load(f) for f in sorted(args.out.glob(f"{name}-[0-9][0-9][0-9].npz"))] for name in args.names}
    runs = {name: [{k: a[k].astype("f8") for k in a.files} for a in answers] for name, answers in runs.items()}

    def line(label: str, value, scale: float = 1.0) -> None:
        """The mean of value(answer) over tokens, with 95% limits from the spread between answers."""
        print(f"\n{label}")
        for name, answers in runs.items():
            cells = []
            for low, high in [*zip(EDGES, EDGES[1:]), (0, EDGES[-1])]:
                parts = [value(a)[low:high] for a in answers if len(a["log"]) > low]
                if not parts:
                    cells.append(" " * 16)
                    continue
                sums, sizes = np.array([p.sum() for p in parts]), np.array([*map(len, parts)])
                total = sizes.sum()
                mean = sums.sum() / total
                spread = 1.96 * np.sqrt(((sums - mean * sizes) ** 2).sum()) / total
                cells.append(f"{scale * mean:+8.3f}+-{scale * spread:<6.3f}")
            print(f"  {name:22}", " ".join(cells))

    print("tokens", {name: sum(len(a["log"]) for a in answers) for name, answers in runs.items()})
    print("columns: tokens", ", ".join(f"{a}-{b}" for a, b in zip(EDGES, EDGES[1:])), "and all")
    line("log-likelihood minus its expected value (1e-3 per token)", lambda a: a["log"] - a["expected_log"], 1e3)
    line("tokens outside the allowed set (%)", lambda a: a["outside"], 100)
    for name, label in {
        "first": "the most probable token",
        "seen": "a token that the answer already had",
        "recent": "a token that first came in the last three",
    }.items():
        line(f"{label}: drawn minus expected (% of all tokens)", lambda a, n=name: a[n] - a["expected_" + n], 100)
    line("log-likelihood lost if the last three tokens had no penalty (1e-3)", lambda a: a["log"] - a["late_log"], 1e3)
    line("log-likelihood lost if there were no penalty (1e-3)", lambda a: a["log"] - a["none_log"], 1e3)
    print("\nends of the reasoning: drawn, expected")
    for name, answers in runs.items():
        drawn, expected = (sum(a[kind].sum() for a in answers) for kind in ("end", "expected_end"))
        print(f"  {name:22} {drawn:.0f} {expected:.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, help="of the server, for `ask`")
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("ask")
    command.add_argument("out", type=Path)
    command.add_argument("--model", default="Qwen/Qwen3.5-4B")
    command.add_argument("--penalty", type=float, default=REASONING_SAMPLING["presence_penalty"])
    command.add_argument("--tokens", type=int, default=16384)
    command.set_defaults(run=ask)
    command = commands.add_parser("score")
    command.add_argument("out", type=Path)
    command.add_argument("results", nargs="+", metavar="NAME=RESULT.json")
    command.add_argument("--model", default="Qwen/Qwen3.5-4B")
    command.add_argument("--samples", type=int, default=1, help="answers per problem")
    command.add_argument("--batch-tokens", type=int, default=330_000)
    command.set_defaults(run=score)
    command = commands.add_parser("report")
    command.add_argument("out", type=Path)
    command.add_argument("names", nargs="+")
    command.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)
