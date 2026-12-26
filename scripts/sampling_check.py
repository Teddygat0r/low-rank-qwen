"""Were the tokens of saved benchmark answers drawn from the distribution that the sampling parameters promise?

    sbatch -p background --time=00:15:00 slurm/python.sbatch scripts/sampling_check.py score OUT_DIR NAME=RESULT.json ...
    python scripts/sampling_check.py report OUT_DIR REFERENCE NAME ...

`score` reads each answer once with the uncompressed Hugging Face model and rebuilds, for every token, the distribution
that the server should have drawn it from: temperature, presence penalty over the tokens written so far, top-k and top-p.
`report` then compares what was drawn with what was expected: how often the most probable token, a token that the answer
already had, or the end of the reasoning. Guessing ahead (MTP) must not change any of it, and unlike two answers of a
sampled benchmark, this comparison has no luck of the draw beyond that of single tokens, of which there are millions.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from lowrank_qwen.data import BENCHMARKS, END_OF_REASONING, REASONING_SAMPLING

EDGES = (0, 4096, 16384, 32768, 49152, 81921)
CHECK = 4  # tokens per check with three guesses


def score_answer(model, prompt: list[int], answer: list[int], end_of_reasoning: int, block: int = 512) -> dict:
    """Per token of `answer`: what was drawn and what was expected."""
    import torch

    device = model.device
    ids = torch.tensor([prompt + answer], device=device)
    with torch.inference_mode():
        hidden = model.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[0, len(prompt) - 1 :]
        tokens = ids[0, len(prompt) :]
        weight = model.lm_head.weight
        first = torch.full((weight.shape[0],), len(answer), device=device)  # where the answer has each token first
        first.scatter_reduce_(0, tokens, torch.arange(len(answer), device=device), "amin")
        columns = []
        for start in range(0, len(answer), block):
            token = tokens[start : start + block]
            position = torch.arange(start, start + len(token), device=device)[:, None]
            raw = (hidden[start : start + block] @ weight.T).float() / REASONING_SAMPLING["temperature"]
            penalty = REASONING_SAMPLING["presence_penalty"] / REASONING_SAMPLING["temperature"]
            row = {}
            for kind, seen_before in {"": position, "late_": position - (CHECK - 1), "none_": position * 0}.items():
                # "late": the last three tokens are missing in the history. "none": no penalty at all.
                probabilities = torch.where(first < seen_before, raw - penalty, raw).softmax(-1)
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
        return {name: torch.cat([c[name] for c in columns]).cpu().numpy() for name in columns[0]}


def score(args) -> None:
    from lowrank_qwen.hf_reference import load_model

    model, tokenizer = load_model(args.model)
    problems = {p.id: p.prompt for p in BENCHMARKS["hmmt"](10**6).problems}
    end_of_reasoning, end = (tokenizer.convert_tokens_to_ids(t) for t in (END_OF_REASONING, "<|im_end|>"))
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in (item.split("=", 1) for item in args.results):
        used, skipped, count = set(), 0, {}
        for number, answer in enumerate(json.loads(Path(path).read_text())["problems"]):
            problem = answer["id"].split("/")[0]
            if count.get(problem, 0) >= args.samples:
                continue
            chat = [{"role": "user", "content": problems[answer["id"]]}]
            text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            prompt = tokenizer(text, add_special_tokens=False).input_ids
            assert len(prompt) == answer["prompt_tokens"], answer["id"]
            ids = tokenizer(answer["response"], add_special_tokens=False).input_ids
            ids += [end] * (answer["finish_reason"] == "stop")
            if len(ids) != answer["completion_tokens"]:  # the text does not give back the tokens that were drawn
                skipped += 1
                continue
            count[problem] = count.get(problem, 0) + 1
            used.add(problem)
            result = score_answer(model, prompt, ids, end_of_reasoning)
            np.savez_compressed(args.out / f"{name}-{number:03d}.npz", **{k: v.astype("f4") for k, v in result.items()})
        print(f"{name}: {sum(count.values())} answers of {len(used)} problems, {skipped} skipped", flush=True)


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
                total, sums, sizes = sum(map(len, parts)), np.array([p.sum() for p in parts]), np.array([*map(len, parts)])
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
        print(f"  {name:22} {sum(a['end'].sum() for a in answers):.0f} {sum(a['expected_end'].sum() for a in answers):.1f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("score")
    command.add_argument("out", type=Path)
    command.add_argument("results", nargs="+", metavar="NAME=RESULT.json")
    command.add_argument("--model", default="Qwen/Qwen3.5-4B")
    command.add_argument("--samples", type=int, default=1, help="answers per problem")
    command.set_defaults(run=score)
    command = commands.add_parser("report")
    command.add_argument("out", type=Path)
    command.add_argument("names", nargs="+")
    command.set_defaults(run=report)
    args = parser.parse_args()
    args.run(args)
