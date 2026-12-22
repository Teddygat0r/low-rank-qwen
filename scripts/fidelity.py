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
"""

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from lowrank_qwen.data import TEXT_SOURCES, text_sequences
from lowrank_qwen.hf_reference import configure, load_model


@torch.no_grad()
def log_probs(model, tokens: torch.Tensor, configuration: str) -> torch.Tensor:
    configure(model, configuration)
    return model(tokens).logits[:, :-1].float().log_softmax(-1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configurations", nargs="+", help="configurations to compare with the dense model")
    parser.add_argument(
        "--sources", default="wiki+chat", help=f"'+'-separated text sources from {sorted(TEXT_SOURCES)}"
    )
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    model, tokenizer = load_model()
    sequences = text_sequences(tokenizer, args.sources, args.count, args.length, seed=1, split="test")

    nll = dict.fromkeys(["dense", *args.configurations], 0.0)
    kl = dict.fromkeys(args.configurations, 0.0)
    seconds = dict.fromkeys(args.configurations, 0.0)
    predictions = 0
    for batch in sequences.split(args.batch_size):
        tokens = batch.cuda()
        targets = tokens[:, 1:, None]
        dense = log_probs(model, tokens, "dense")
        nll["dense"] -= dense.gather(-1, targets).sum().item()
        for configuration in args.configurations:
            started = time.time()
            compressed = log_probs(model, tokens, configuration)
            seconds[configuration] += time.time() - started
            nll[configuration] -= compressed.gather(-1, targets).sum().item()
            for row in range(len(tokens)):  # one sequence at a time: the vocabulary is large
                kl[configuration] += F.kl_div(compressed[row], dense[row], reduction="sum", log_target=True).item()
            del compressed
            print(f"done: {configuration} ({seconds[configuration]:.0f} s so far)", flush=True)
        predictions += tokens.shape[0] * (tokens.shape[1] - 1)

        # Printed after every batch, so that a job cut short still leaves a table.
        print(f"\n{predictions} next-token predictions on held-out {args.sources} text\n")
        print("| model | perplexity | KL from dense (nats) | seconds |")
        print("|---|---:|---:|---:|")
        print(f"| dense | {torch.tensor(nll['dense'] / predictions).exp():.2f} | 0 | |")
        for name in args.configurations:
            perplexity = torch.tensor(nll[name] / predictions).exp()
            print(
                f"| {Path(name).stem} | {perplexity:.2f} | {kl[name] / predictions:.3f} | {seconds[name]:.0f} |",
                flush=True,
            )
    configure(model, "dense")


if __name__ == "__main__":
    main()
