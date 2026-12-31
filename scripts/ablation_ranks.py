"""Rank files that choose ranks in other ways than by the effect on the output, for the same server and kernels.

    python scripts/ablation_ranks.py artifacts/ranks/final/Qwen3.5-4B.pt

writes next to a file of `calibrate_ranks.py`

* `<model>-energy.pt`: ranks by the share of a state's energy that is lost,
* `<model>-uniform.pt`: rank 16 for every state.

Serve one with `RANKS=<file>` and the format `adaptive-u16-int8-w8-r16`, so that only the ranks differ.
"""

import argparse
from pathlib import Path

import torch

from lowrank_qwen import uneven


def variants(costs: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """The cost `[states, 129]` that `uneven.allocate` should see, by name of the variant."""
    uniform = torch.ones_like(costs["output"])
    uniform[:, 16:] = 0  # nothing to gain above rank 16, and the same loss for every state below
    return {"energy": costs["energy"], "uniform": uniform}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("ranks", type=Path)
    args = parser.parse_args()
    costs = torch.load(args.ranks, weights_only=True)["costs"]
    if "energy" not in costs:
        parser.error(f"{args.ranks} only has the costs that the package ships; run scripts/calibrate_ranks.py first")
    for name, cost in {"output": costs["output"], **variants(costs)}.items():
        columns = uneven.allocate(cost, 16, uneven.ranks_for(8, rank_16=True))
        print(f"{name}: " + ", ".join(f"{(columns == c).sum()} states at {c}" for c in (*uneven.RANKS, uneven.DENSE)))
        if name != "output":
            torch.save({"costs": {"output": cost}}, args.ranks.with_name(f"{args.ranks.stem}-{name}.pt"))


if __name__ == "__main__":
    main()
