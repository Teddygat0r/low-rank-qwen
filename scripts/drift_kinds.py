"""Which tokens does the drift sit on, and which words does it make rarer or more frequent?

    python scripts/drift_kinds.py Qwen/Qwen3.5-4B FOLDER CONFIG [CONFIG ...]     # FOLDER from scripts/drift_where.py --save

First table: the drift of each kind of token, also as a multiple ("x") of the drift of all tokens on which dense was equally
unsure. Second table: where dense wrote a word, the mean of p(ours) / p(dense): 0.94 means that we would write it 6% less often.
"""

import argparse
import re

import numpy as np
import torch
from transformers import AutoTokenizer


def word_group(text: str) -> str:
    word = text.strip()
    for name, words in {
        "Wait": ("Wait", "wait"),
        "So/Thus": ("So", "Thus", "Therefore", "Hence"),
        "But/Actually": ("But", "However", "Actually"),
        "check/verify": ("Check", "check", "Verify", "verify", "Double", "double", "Re"),
    }.items():
        if word in words:
            return name
    if "</think>" in text:
        return "</think>"
    if "\n" in text:
        return "blank line" if "\n\n" in text else "newline"
    return "number" if re.fullmatch(r"\d+", word) else "other"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model")
    parser.add_argument("folder")
    parser.add_argument("configs", nargs="+")
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    texts = torch.load(f"{args.folder}/texts.pt", weights_only=False)
    results = {name: torch.load(f"{args.folder}/{name}.pt", weights_only=False)["texts"] for name in args.configs}
    decoded: dict[int, str] = {}

    def text_of(token: int) -> str:
        return decoded.setdefault(token, tokenizer.decode([token]))

    kinds, groups, owner = [], [], []
    drift, ratio, entropy = {name: [] for name in results}, {name: [] for name in results}, []
    for i, (start, end) in enumerate(zip(texts["starts"], texts["ends"])):
        tokens = texts["tokens"][i, :end].tolist()
        last: dict[tuple, int] = {}
        for t in range(3, end):
            three = tuple(tokens[t - 3 : t])
            source = last.get(three)
            last[three] = t
            if t < start + 1:
                continue
            before, text = text_of(tokens[t - 1]), text_of(tokens[t])
            back = t - source if source is not None and tokens[source] == tokens[t] else 0
            kinds.append(
                {
                    "all": True,
                    "first token of a line": "\n" in before,
                    "first token after a blank line": "\n\n" in before,
                    "number": bool(re.fullmatch(r"\s*\d+", text)),
                    "number right after =": bool(re.fullmatch(r"\s*\d+", text) and re.search(r"=\s*$", before)),
                    "word": bool(re.fullmatch(r"\s*[A-Za-z]{3,}", text)),
                    "repeats text < 512 back": 0 < back < 512,
                    "repeats text 512-4096 back": 512 <= back < 4096,
                    "repeats text > 4096 back": back >= 4096,
                }
            )
            groups.append(word_group(text))
            owner.append(i)
        part = slice(start, end - 1)
        entropy.append(results[args.configs[0]][i]["entropy"][part].numpy())
        for name, result in results.items():
            drift[name].append(result[i]["kl"][part].numpy())
            ratio[name].append(np.minimum(np.exp((result[i]["ours"] - result[i]["dense"])[part].numpy()), 20))
    entropy, owner, groups = np.concatenate(entropy), np.array(owner), np.array(groups)
    assert len(entropy) == len(kinds)
    bins = np.digitize(entropy, np.quantile(entropy, np.linspace(0, 1, 41)[1:-1]))
    for name in results:
        kl, change = np.concatenate(drift[name]), np.concatenate(ratio[name])
        expected = np.array([kl[bins == b].mean() for b in range(40)])[bins]
        print(f"\n{name}\n  kind of token: share of tokens, KL, x that of equally unsure tokens")
        for kind in kinds[0]:
            chosen = np.array([k[kind] for k in kinds])
            x = kl[chosen].sum() / expected[chosen].sum()
            print(f"    {kind:32s} {100 * chosen.mean():5.1f}%  {kl[chosen].mean():.5f}  x{x:.2f}")
        print("  word: times written, p(ours) / p(dense), +- 2 standard errors over the texts")
        for group in sorted(set(groups), key=lambda g: -(groups == g).sum()):
            chosen = groups == group
            count = np.bincount(owner[chosen], minlength=owner.max() + 1)
            mean = change[chosen].mean()
            off = np.bincount(owner[chosen], change[chosen] - mean, minlength=owner.max() + 1)
            print(f"    {group:16s} {count.sum():7d}  {mean:.4f} +- {2 * (off**2).sum() ** 0.5 / count.sum():.4f}")


if __name__ == "__main__":
    main()
