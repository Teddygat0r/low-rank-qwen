"""Which heads make the errors that `direction_drift.py` measured, and whether those grow over the text.

python scripts/direction_drift_heads.py results/direction_drift/Qwen3.5-4B-100000.pt
"""

import sys

import torch

out = torch.load(sys.argv[1])
positions = torch.tensor(out["positions"])
early, late = positions <= positions[-1] // 4, positions > positions[-1] * 3 // 4
# How long a head remembers: the mean age of the tokens that built its strongest direction, over the second half.
age = out["built"][len(out["built"]) // 2 :, 1, ..., 0].median(0).values.flatten()
order = age.argsort()
groups = [
    order[: len(order) // 4],
    order[len(order) // 4 : len(order) // 2],
    order[len(order) // 2 : len(order) * 3 // 4],
]
groups += [order[len(order) * 3 // 4 : len(order) * 9 // 10], order[len(order) * 9 // 10 :]]


def heads(x: torch.Tensor) -> torch.Tensor:
    return x.flatten(1)  # [positions, layers * heads]


names = [n for n in out["error"] if "reset" not in n]
print("Heads sorted by how long they remember. Mean state error, first quarter of the text -> last quarter\n")
print("| heads | memory (tokens) | best at 16 | " + " | ".join(names) + " |\n|---|---:|---:|" + "---:|" * len(names))
for label, g in zip(("shortest 25%", "25 to 50%", "50 to 75%", "75 to 90%", "longest 10%"), groups):
    cells = [out["best"][16], *(out["error"][n] for n in names)]
    cells = [f"{heads(x)[early][:, g].mean():.3f} -> {heads(x)[late][:, g].mean():.3f}" for x in cells]
    print(f"| {label} | {age[g].median():.0f} | " + " | ".join(cells) + " |")

print("\nHow unevenly the error is spread: share of the summed squared error in the worst heads\n")
for label, x in [
    ("best at 16", out["best"][16]),
    ("best at 8", out["best"][8]),
    *((n, out["error"][n]) for n in names),
]:
    e = heads(x).square().mean(0).sort(descending=True).values
    n = len(e)
    print(
        f"{label:18s} worst 5% of heads: {e[: n // 20].sum() / e.sum():.0%}, worst 25%: {e[: n // 4].sum() / e.sum():.0%}; "
        f"error in the median head {heads(x).mean(0).median():.3f}, in the worst 5% {heads(x).mean(0).quantile(0.95):.3f} and more"
    )
print(
    "\nWhat following token by token adds to the best possible, by head (error / best possible): 50% / 90% / 99% / most"
)
for n in names:
    rank = int(n[1:].split("-")[0])
    ratio = heads(out["error"][n]).mean(0) / heads(out["best"][rank]).mean(0).clamp_min(1e-3)
    print(f"{n:18s} " + " / ".join(f"{ratio.quantile(q):.2f}" for q in (0.5, 0.9, 0.99, 1.0)))
layers = out["best"][16].mean((0, 2))
print("\nBest possible error at rank 16 by layer:", " ".join(f"{x:.3f}" for x in layers.tolist()))
