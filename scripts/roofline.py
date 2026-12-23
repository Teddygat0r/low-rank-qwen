"""Estimate what each recurrent-state format costs per decode step, before running anything. (CPU only)

    python scripts/roofline.py artifacts/spectra/Qwen3.5-4B.pt --batch 256

Uses the ranks a model's real states need (`scripts/record_spectra.py`) and the memory traffic
each format causes, at the memory bandwidth measured on this GPU. Reading and writing states
is what limits a dense decode step. So these are lower bounds: they leave out starting the kernels,
any solver work, and arithmetic. For the small states of our own kernels arithmetic takes longer than
the traffic, most of all in bfloat16.
"""

import argparse
from pathlib import Path

from lowrank_qwen.formats import DENSE, formats
from lowrank_qwen.spectra import Spectra, calibrated_ranks, relative_ranks

BANDWIDTH = 4.27e12  # bytes/s, measured on the H200


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spectra", nargs="+")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    for path in args.spectra:
        spectra = Spectra.load(path)
        prompts, layers, heads, _ = spectra.singular_values.shape
        states = layers * heads
        sink, fast = relative_ranks(spectra, 1e-2).float(), calibrated_ranks(spectra).float()
        print(f"\n### {Path(path).stem}: {layers} layers x {heads} heads, {prompts} prompts\n")
        print(
            f"SinkState rank: mean {sink.mean():.1f}, 10%/50%/90% {[int(sink.flatten().quantile(q)) for q in (0.1, 0.5, 0.9)]}, "
            f"{(sink >= 64).float().mean():.1%} stay dense. "
            f"FastRebase rank: mean {fast[fast > 0].mean():.1f}, {(fast == 0).float().mean():.1%} stay dense.\n"
        )
        print(
            f"| format | kept per request | smaller | traffic per token | ms per step, batch {args.batch} | without clean-up |"
        )
        print("|---|---:|---:|---:|---:|---:|")
        for name, cost in formats(spectra).items():
            moved = cost.step + cost.clean_up
            ms, ms_step = (states * args.batch * x / BANDWIDTH * 1e3 for x in (moved, cost.step))
            print(
                f"| {name} | {states * cost.kept / 2**20:.1f} MiB | {DENSE / cost.kept:.1f}x "
                f"| {states * moved / 2**20:.1f} MiB | {ms:.2f} | {ms_step:.2f} |"
            )


if __name__ == "__main__":
    main()
