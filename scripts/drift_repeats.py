"""Does a compressed model lose text that it should repeat word for word?

    python scripts/drift_repeats.py FOLDER CONFIG [CONFIG ...]     # FOLDER from scripts/drift_where.py --save

A token counts as repeated if the 8 tokens before it stood in the text before and were followed by the same token there.
Prints the drift of repeated and of new tokens, and how often ours has another first choice where dense is sure (above 90%).
"""

import argparse

import numpy as np
import torch

BEFORE = 8


def repeated(tokens: list[int]) -> np.ndarray:
    last, found = {}, np.zeros(len(tokens), bool)
    for t in range(BEFORE, len(tokens)):
        source = last.get(key := tuple(tokens[t - BEFORE : t]))
        found[t] = source is not None and tokens[source] == tokens[t]
        last[key] = t
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("configs", nargs="+")
    args = parser.parse_args()
    texts = torch.load(f"{args.folder}/texts.pt", weights_only=False)
    spans = list(zip(texts["starts"], texts["ends"]))
    # What is saved at place t is about the token at t + 1.
    old = np.concatenate([repeated(texts["tokens"][i, :e].tolist())[s + 1 :] for i, (s, e) in enumerate(spans)])
    print(f"{100 * old.mean():.1f}% of the tokens are repeated")
    for name in args.configs:
        result = torch.load(f"{args.folder}/{name}.pt", weights_only=False)["texts"]
        kl, sure, other = (
            np.concatenate([f(x)[s : e - 1].numpy() for x, (s, e) in zip(result, spans)])
            for f in (lambda x: x["kl"].float(), lambda x: x["dense_top_p"] > 0.9, lambda x: x["dense_top"] != x["ours_top"])
        )
        print(
            f"{name}: KL new {kl[~old].mean():.4f}, repeated {kl[old].mean():.4f} ({kl[old].sum() / kl.sum():.0%} of all); "
            f"another first choice, per 1000 sure tokens: new {1000 * other[sure & ~old].mean():.2f}, "
            f"repeated {1000 * other[sure & old].mean():.2f}"
        )


if __name__ == "__main__":
    main()
