"""Record calibration statistics of the dense model (needs one GPU).

python scripts/calibrate.py --sources wiki+chat --out artifacts/stats/general.pt
"""

import argparse
import time

import torch

from lowrank_qwen.data import TEXT_SOURCES, text_sequences
from lowrank_qwen.hf_reference import MODEL_NAME, StatsRecorder, load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--sources", default="wiki+chat", help=f"'+'-separated text sources from {sorted(TEXT_SOURCES)}"
    )
    parser.add_argument("--count", type=int, default=256, help="number of calibration sequences")
    parser.add_argument("--length", type=int, default=2048, help="tokens per sequence")
    parser.add_argument("--stride", type=int, default=128, help="sample the recurrent state every this many tokens")
    parser.add_argument("--spectrum-states", type=int, default=128, help="states per layer that get a full spectrum")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split", choices=["train", "test"], default="train", help="'test' gives held-out text")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    model, tokenizer = load_model()
    sequences = text_sequences(tokenizer, args.sources, args.count, args.length, args.seed, args.split)
    print(f"recording states on {tuple(sequences.shape)} tokens from {args.sources} ({args.split})", flush=True)

    started = time.time()
    with StatsRecorder(model, args.stride, args.spectrum_states) as recorder, torch.no_grad():
        for done, batch in enumerate(sequences.split(args.batch_size), start=1):
            model(batch.cuda())
            print(f"batch {done}: {time.time() - started:.0f}s", flush=True)

    stats = recorder.stats(meta={"model": MODEL_NAME, **vars(args)})
    stats.save(args.out)
    print(
        f"saved {args.out}: {stats.meta['num_states']} states per head, median r95 = {stats.r95.float().median():.1f}"
    )


if __name__ == "__main__":
    main()
