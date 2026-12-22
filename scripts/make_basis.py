"""Turn calibration statistics into a basis file for the SGLang plug-in (CPU only).

    python scripts/make_basis.py --stats artifacts/stats/general.pt --method state_pca --rank 16 \
        --out artifacts/bases/state_pca-r16.safetensors
"""

import argparse

import torch

from lowrank_qwen.subspace import (
    BASIS_BUILDERS,
    StateStats,
    allocate_ranks,
    build_basis,
    pooled_spectrum,
    retained_energy,
)

# How the rank budget is split over heads: evenly, greedily by the spectrum of individual
# states (the paper's SPARE-H), or greedily by the spectrum of the states pooled per head.
ALLOCATION_RULES = {
    "uniform": lambda stats: ("uniform", stats.spectrum),
    "greedy": lambda stats: ("greedy", stats.spectrum),
    "pooled-greedy": lambda stats: ("greedy", pooled_spectrum(stats)),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", required=True)
    parser.add_argument("--method", choices=sorted(BASIS_BUILDERS), default="state_pca")
    parser.add_argument("--rank", type=int, required=True, help="mean rank per head")
    parser.add_argument("--allocation", choices=sorted(ALLOCATION_RULES), default="uniform")
    parser.add_argument("--min-rank", type=int, default=4, help="lower bound for greedy allocation")
    parser.add_argument("--max-rank", type=int, default=64, help="upper bound for greedy allocation")
    parser.add_argument("--seed", type=int, default=0, help="only used by the random basis")
    parser.add_argument("--renormalize", action="store_true", help="rescale projected keys/queries to unit length")
    parser.add_argument(
        "--layers",
        help="compress only this slice of the linear-attention layers, e.g. 0:8; the others keep full rank",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    # Batched decompositions of many small matrices get ~30x slower when LAPACK spreads each
    # tiny problem over all cores.
    torch.set_num_threads(1)

    stats = StateStats.load(args.stats)
    rule, spectrum = ALLOCATION_RULES[args.allocation](stats)
    ranks = allocate_ranks(spectrum, args.rank, rule, args.min_rank, args.max_rank)
    if args.layers:
        start, stop = (int(bound) for bound in args.layers.split(":"))
        untouched = torch.ones(len(ranks), dtype=torch.bool)
        untouched[start:stop] = False
        ranks[untouched] = stats.spectrum.shape[-1]
    basis = build_basis(stats, args.method, ranks, args.seed, args.renormalize)
    basis.meta.update(vars(args))
    basis.save(args.out)

    energy = retained_energy(stats.state_moment, basis)
    print(
        f"{args.out}: ranks {int(ranks.min())}-{int(ranks.max())} (mean {ranks.float().mean():.1f}), "
        f"stored width {basis.width}, calibration state energy kept: "
        f"mean {energy.mean():.3f}, worst head {energy.min():.3f}"
    )


if __name__ == "__main__":
    main()
