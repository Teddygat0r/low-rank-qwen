"""How far do compressed models drift from the dense one, token by token? (needs one GPU)

    python scripts/fidelity.py artifacts/bases/state_pca-r16.safetensors adaptive-r16-greedy periodic-r16-n64

Uses the PyTorch reference, no server. Every model reads the same held-out text; reported are
its perplexity and the mean KL divergence of its next-token distribution from the dense
model's. This is a quick and sensitive check that needs no generation.

A configuration is one of
  * a basis file: one fixed basis for all requests;
  * `adaptive-r<rank>-<rule>`: per-request factors cut back to `rank` after every token,
    from the first token on (rules: see `lowrank_qwen.adaptive`);
  * `periodic-r<rank>-n<period>`: a dense state replaced by its best rank-`rank` fit every
    `period` tokens (a simulation; it saves no memory).

With `--parts N` the KL divergence is also shown for each N-th of the sequence, which shows
whether errors build up along a long text:

    python scripts/fidelity.py --sources longchat --count 16 --length 8192 --parts 8 adaptive-r8-rotate
"""

import argparse
import time
from pathlib import Path

import torch

from lowrank_qwen.data import TEXT_SOURCES, text_sequences
from lowrank_qwen.hf_reference import configure, load_model

SLICE = 512  # positions whose next-token distributions are held at once; the vocabulary is large


@torch.no_grad()
def final_hidden(model, tokens: torch.Tensor, configuration: str) -> torch.Tensor:
    configure(model, configuration)
    return model.model(tokens).last_hidden_state[:, :-1]


@torch.no_grad()
def log_probs(model, hidden: torch.Tensor) -> torch.Tensor:
    return model.lm_head(hidden).float().log_softmax(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configurations", nargs="+", help="configurations to compare with the dense model")
    parser.add_argument(
        "--sources", default="wiki+chat", help=f"'+'-separated text sources from {sorted(TEXT_SOURCES)}"
    )
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--parts", type=int, default=1, help="also report the KL divergence per N-th of the text")
    args = parser.parse_args()

    model, tokenizer = load_model()
    sequences = text_sequences(tokenizer, args.sources, args.count, args.length, seed=1, split="test")

    # Sums over all sequences, by position.
    names = ["dense", *args.configurations]
    nll = {name: torch.zeros(args.length - 1, dtype=torch.float64) for name in names}
    kl = {name: torch.zeros(args.length - 1, dtype=torch.float64) for name in names}
    seconds = dict.fromkeys(names, 0.0)
    done = 0
    for batch in sequences.split(args.batch_size):
        tokens = batch.cuda()
        dense_hidden = final_hidden(model, tokens, "dense")
        for name in names:
            started = time.time()
            hidden = final_hidden(model, tokens, name)
            for start in range(0, args.length - 1, SLICE):
                part = slice(start, start + SLICE)
                dense, compressed = (log_probs(model, dense_hidden[:, part]), log_probs(model, hidden[:, part]))
                targets = tokens[:, 1:][:, part, None]
                nll[name][part] -= compressed.gather(-1, targets)[..., 0].double().sum(0).cpu()
                kl[name][part] += (dense.exp() * (dense - compressed)).sum(-1).double().sum(0).cpu()
            seconds[name] += time.time() - started
            print(f"done: {name} ({seconds[name]:.0f} s so far)", flush=True)
        done += len(tokens)

        # Printed after every batch, so that a job cut short still leaves a table.
        parts = [f"KL, part {i + 1}/{args.parts}" for i in range(args.parts)] if args.parts > 1 else []
        print(f"\n{done} sequences x {args.length - 1} next-token predictions on held-out {args.sources} text\n")
        print("| " + " | ".join(["model", "perplexity", "KL from dense (nats)", *parts, "seconds"]) + " |")
        print("|---|" + "---:|" * (3 + len(parts)))
        for name in names:
            by_part = [f"{chunk.mean() / done:.3f}" for chunk in kl[name].chunk(args.parts)] if parts else []
            cells = [
                Path(name).stem,
                f"{(nll[name].mean() / done).exp():.2f}",
                f"{kl[name].mean() / done:.3f}",
                *by_part,
                f"{seconds[name]:.0f}",
            ]
            print("| " + " | ".join(cells) + " |", flush=True)
    configure(model, "dense")


if __name__ == "__main__":
    main()
