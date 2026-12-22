"""How low-rank are the recurrent states, and how much of them does a fixed basis keep? (CPU only)

    python scripts/state_report.py --calibration artifacts/stats/general.pt --heldout artifacts/stats/general-heldout.pt

Bases are built from the calibration statistics and scored on the held-out states. The score
is the share of a state's energy (squared Frobenius norm) that survives the projection,
averaged over states and heads. "oracle" gives every single state its own best rank-r
approximation, which no fixed basis can beat.
"""

import argparse
import dataclasses

import torch

from lowrank_qwen.subspace import (
    BASIS_BUILDERS,
    StateStats,
    allocate_ranks,
    build_basis,
    oracle_energy,
    retained_energy,
)

RANKS = (4, 8, 12, 16, 24, 32, 64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--heldout", required=True)
    args = parser.parse_args()
    # Batched decompositions of many small matrices get ~30x slower when LAPACK spreads each
    # tiny problem over all cores.
    torch.set_num_threads(1)

    calibration, heldout = StateStats.load(args.calibration), StateStats.load(args.heldout)

    r95 = heldout.r95.float().median(dim=0).values.flatten()  # per head: median over sampled states
    quantiles = torch.quantile(r95, torch.tensor([0.1, 0.5, 0.9, 1.0])).tolist()
    print(f"Effective rank r95 over {r95.numel()} heads (state size {heldout.spectrum.shape[-1]}):")
    print("  10% of heads <= {:.0f}, median {:.1f}, 90% <= {:.0f}, max {:.0f}\n".format(*quantiles))

    # Every builder orders its vectors by importance, so one full-width basis per method
    # contains the basis of every smaller rank as a prefix.
    full_rank = allocate_ranks(calibration.spectrum, max(RANKS))
    full = {method: build_basis(calibration, method, full_rank) for method in BASIS_BUILDERS}

    print("Mean share of state energy kept on held-out states:\n")
    print("| rank | oracle | " + " | ".join(BASIS_BUILDERS) + " | state_pca, worst head |")
    print("|---:|---:|" + "---:|" * (len(BASIS_BUILDERS) + 1))
    for rank in RANKS:
        ranks = allocate_ranks(calibration.spectrum, rank)
        kept = {
            method: retained_energy(
                heldout.unit_state_moment, dataclasses.replace(basis, vectors=basis.vectors[..., :rank])
            )
            for method, basis in full.items()
        }
        cells = [f"{oracle_energy(heldout.spectrum, ranks).mean():.3f}"]
        cells += [f"{kept[m].mean():.3f}" for m in BASIS_BUILDERS]
        cells += [f"{kept['state_pca'].min():.3f}"]
        print(f"| {rank} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
