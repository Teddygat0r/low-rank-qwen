"""Read a file of `scripts/cut_lab.py --transcripts ...`: which way to cut loses least, and how late the loss is read.

    python scripts/cut_lab_report.py FILE Qwen3.5-4B

`sizes in use`: with the numbers of columns of artifacts/ranks/MODEL.pt at average 16. `sizes for this way`: chosen again from
the losses measured here, on the same texts, so a little too good.
"""

import argparse

import torch

from lowrank_qwen import uneven

DISTANCES = ["next token", "2-8", "9-64", "65-512"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file")
    parser.add_argument("model")
    args = parser.parse_args()
    lab = torch.load(args.file, weights_only=False)
    costs = torch.load(f"artifacts/ranks/{args.model}.pt", weights_only=True)["costs"]["output"]
    names = sorted({name for name, _, _ in lab["runs"]})
    print("texts:", ", ".join(names), "\npredicted KL per token, sizes 4/8/full and 4/8/16/full")
    for way in dict.fromkeys(way for _, way, _ in lab["runs"]):
        measured = torch.zeros(len(costs), 129)
        for rank in (4, 8, 16):
            runs = [lab["runs"][name, way, rank]["cost"][64:].mean(0) for name in names]
            measured[:, rank] = torch.stack(runs).mean(0)
        line = []
        for chosen_from in (costs, measured):
            for with16 in (False, True):
                sizes = uneven.allocate(chosen_from, 16, uneven.ranks_for(8, with16)).long()
                line.append(f"{measured.gather(1, sizes[:, None] * (sizes < 64)[:, None]).sum():.5f}")
        print(f"  {way:20s} sizes in use {line[0]} {line[1]} | sizes for this way {line[2]} {line[3]}")
    sizes = uneven.allocate(costs, 16, (4, 8))
    print("\none cut: share of the energy lost, and share of the effect on the output lost, by how much later it is read")
    for size in (4, 8):
        states = sizes == size
        for way in ("energy", "both"):
            cuts = [x for one in lab["single"].values() for (w, r, _), x in one.items() if w == way and r == size]
            energy = torch.stack([(x[0][0] / x[0][1].clamp_min(1e-30))[states] for x in cuts]).mean()
            line = [f"energy {100 * energy:.1f}%"]
            for i, distance in enumerate(DISTANCES, 1):
                lost, whole = (sum(x[i][j][states].sum() for x in cuts if len(x) > i) for j in (2, 3))
                line.append(f"{distance} {100 * lost / whole:.1f}%")
            print(f"  rank {size}, cut by {way:7s}", ", ".join(line))


if __name__ == "__main__":
    main()
