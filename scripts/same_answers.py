"""Do two servers give the same answers? For state formats that should change nothing.

    python scripts/same_answers.py --port 30000 --save dense          # against each server
    python scripts/same_answers.py --compare dense dense-again adaptive-r128-rebasis-w8

The server continues GSM8K test questions greedily, all at once, and the tokens are kept with their log-probabilities. The
comparison with the first name: how many answers are the same to the end, how many tokens they share before the first
difference, and the mean difference of the log-probabilities of the shared tokens. No two runs agree completely, as rounding
depends on which requests run together: save the reference twice to see what is normal.
"""

import argparse
import json
import os
import urllib.request
from pathlib import Path

from transformers import AutoTokenizer

from lowrank_qwen.data import BENCHMARKS

FOLDER = Path("results/same-answers")


def answers(port: int, model: str, count: int, tokens: int) -> list[dict]:
    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code="Kimi" in model)
    chats = [[{"role": "user", "content": problem.prompt}] for problem in BENCHMARKS["gsm8k"](count).problems]
    texts = [tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True) for chat in chats]
    body = {
        "input_ids": [tokenizer(text, add_special_tokens=False).input_ids for text in texts],
        "sampling_params": {"temperature": 0, "max_new_tokens": tokens},
        "return_logprob": True,
    }
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request) as response:
        results = json.load(response)
    chosen = [result["meta_info"]["output_token_logprobs"] for result in results]
    return [{"tokens": [token for _, token, *_ in x], "log_p": [log_p for log_p, *_ in x]} for x in chosen]


def compare(names: list[str]) -> None:
    reference, *others = ([json.loads(line) for line in (FOLDER / f"{name}.jsonl").open()] for name in names)
    for name, other in zip(names[1:], others, strict=True):
        same, shared, gaps, length = 0, [], [], []
        for a, b in zip(reference, other, strict=True):
            pairs = list(zip(a["tokens"], b["tokens"]))
            first = next((i for i, (x, y) in enumerate(pairs) if x != y), len(pairs))
            same += a["tokens"] == b["tokens"]
            shared.append(first)
            length.append(len(a["tokens"]))
            gaps += [abs(x - y) for x, y in zip(a["log_p"][:first], b["log_p"][:first])]
        print(
            f"{name} against {names[0]}: {same} of {len(other)} answers the same to the end, "
            f"{sum(shared) / sum(length):.1%} of the tokens before the first difference, "
            f"mean log-probability gap {sum(gaps) / len(gaps):.4f} over {len(gaps)} tokens (largest {max(gaps):.2f})"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int)
    parser.add_argument("--model", default=os.environ.get("MODEL"))
    parser.add_argument("--save", help="ask the server and keep its answers under this name")
    parser.add_argument("--compare", nargs="+", help="kept answers: the reference, then the others")
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--tokens", type=int, default=256)
    args = parser.parse_args()
    if args.save:
        FOLDER.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(answer) for answer in answers(args.port, args.model, args.count, args.tokens)]
        (FOLDER / f"{args.save}.jsonl").write_text("\n".join(lines) + "\n")
    if args.compare:
        compare(args.compare)


if __name__ == "__main__":
    main()
