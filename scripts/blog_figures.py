"""Draw the figures of docs/blog.md into docs/images.

    uv run --with matplotlib python scripts/blog_figures.py --spectra artifacts/spectra/Qwen3.5-4B.pt

`--spectra` are the singular values of all states after 128 texts of 2,048 tokens, which
`slurm/spectra.sbatch` records. The other numbers are copied from docs/results.md.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.patches import FancyArrowPatch, Rectangle

from lowrank_qwen import uneven

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#c4c4c4"
RAMP = ("#84b9f3", "#338ced", "#1b64be", "#0e3d7e")  # from small to large ranks

plt.rcParams.update(
    {
        "font.family": ["Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "cm",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": GRID,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.axisbelow": True,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "ytick.minor.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
    }
)


def canvas(width: float, height: float):
    """An empty drawing whose units are the entries of a matrix, so that shapes are to scale."""
    figure, axes = plt.subplots(figsize=(8, 8 * height / width))
    axes.set(xlim=(0, width), ylim=(0, height), aspect="equal")
    axes.axis("off")
    figure.subplots_adjust(0, 0, 1, 1)
    return figure, axes


def low_rank_shapes():
    figure, axes = canvas(470, 200)
    top = 168
    shapes = [  # left edge, width, height, color, name, what it holds
        (22, 128, 128, GRAY, "$S$", "128 × 128\n16,384 numbers"),
        (222, 16, 128, BLUE, "$L$", "128 × 16\n2,048 numbers\n(values)"),
        (310, 128, 16, BLUE, r"$R^\top$", "16 × 128\n2,048 numbers\n(key patterns)"),
    ]
    for left, width, height, color, name, note in shapes:
        axes.add_patch(Rectangle((left, top - height), width, height, color=color, linewidth=0))
        axes.text(left + width / 2, top + 8, name, ha="center", va="bottom", fontsize=19)
        axes.text(left + width / 2, top - height - 8, note, ha="center", va="top", color=MUTED, linespacing=1.35)
    for x, sign in ((186, "$=$"), (274, r"$\cdot$")):
        axes.text(x, top - 64 if sign == "$=$" else top - 8, sign, ha="center", va="center", fontsize=28)
    axes.set_ylim(-14, 200)
    figure.set_size_inches(8, 8 * 214 / 470)
    return figure


def buffer():
    figure, axes = canvas(560, 236)
    top, column, tall = 186, 3.0, 110
    stages = [(20, 0, "Right after a cut"), (210, 3, "Each token adds one column"), (400, 8, "After 8 tokens: cut")]
    for left, filled, title in stages:
        middle = left + 70
        axes.text(middle, top + 34, title, ha="center", va="center", fontsize=12, weight="bold")
        for x, name, new in ((left, "$L$", "$w$"), (left + 84, "$R$", "$k$")):
            for i in range(24):
                kept, present = i < 16, i < 16 + filled
                axes.add_patch(
                    Rectangle(
                        (x + i * column, top - tall),
                        column - 0.6,
                        tall,
                        facecolor=BLUE if kept else ORANGE if present else "#f1f1f1",
                        linewidth=0,
                    )
                )
            axes.text(x + 8 * column, top + 5, name, ha="center", va="bottom", fontsize=15)
            axes.text(x + 20 * column, top + 5, new, ha="center", va="bottom", fontsize=15)
        note = {0: "16 columns, empty buffer", 3: "16 + 3 columns", 8: "16 + 8 = 24 columns"}[filled]
        axes.text(middle + 8, top - tall - 8, note, ha="center", va="top", color=MUTED)
    arrow = {"arrowstyle": "-|>", "mutation_scale": 14, "color": MUTED, "linewidth": 1.3}
    for start in (178, 368):
        axes.add_patch(FancyArrowPatch((start, top - tall / 2), (start + 26, top - tall / 2), **arrow))
    axes.plot([478, 478, 98, 98], [52, 30, 30, 40], color=MUTED, linewidth=1.3, solid_joinstyle="miter")
    axes.add_patch(FancyArrowPatch((98, 38), (98, 56), shrinkA=0, shrinkB=0, **arrow))
    axes.text(288, 22, "mix the 24 columns into the best 16, empty the buffer", ha="center", va="top", color=MUTED)
    return figure


def lost_energy(spectra: Path):
    """Share of the energy that the best cut to each rank loses, over the states of the model."""
    energy = torch.load(spectra, weights_only=True)["singular_values"].double().square().flatten(1, 2)
    kept = energy.cumsum(-1) / energy.sum(-1, keepdim=True)  # [texts, states, 128]
    lost = 100 * (1 - kept).clamp_min(0).mean(0)  # a rank is chosen per state, not per text
    figure, axes = plt.subplots(figsize=(8, 4.3))
    ranks = torch.arange(1, 65)
    lines = [
        (0.99, RAMP[3], "worst 1% of states (99th percentile)"),
        (0.9, RAMP[1], "worst 10% (90th percentile)"),
        (0.5, RAMP[0], "typical state (median)"),
    ]
    for quantile, color, name in lines:
        y = lost.quantile(quantile, dim=0)
        axes.plot(ranks, y[:64], color=color, linewidth=2.2, solid_capstyle="round", label=name)
        axes.plot(16, y[15], "o", color=color, markersize=9, markeredgecolor="white", markeredgewidth=1.8, zorder=4)
        axes.annotate(f"{y[15]:.1f}%", (16, y[15]), (9, 5), textcoords="offset points", weight="bold")
        print(f"rank 16, {name}: {y[15]:.3f}% lost")
    axes.axvline(16, color=MUTED, linewidth=1.2, dashes=(5, 3.5), zorder=1)
    axes.set_xscale("log", base=2)
    axes.set_yscale("log")
    axes.set(xlim=(0.93, 64), ylim=(0.01, 100))
    axes.set_xticks([1, 2, 4, 8, 16, 32, 64], ["1", "2", "4", "8", "16", "32", "64"])
    axes.set_yticks([0.01, 0.1, 1, 10, 100], ["0.01%", "0.1%", "1%", "10%", "100%"])
    axes.set_xlabel("rank kept, of 128")
    axes.set_title("Energy lost by the best possible cut", loc="left", fontsize=13, weight="bold", pad=12)
    axes.grid(axis="y")
    axes.legend(loc="lower left", frameon=False, handlelength=1.6, labelspacing=0.6)
    return figure


def chosen_ranks():
    """How many of the 32 heads of every layer get which rank."""
    costs = uneven.SHIPPED / "Qwen3.5-4B.pt"
    output = torch.load(costs, weights_only=True)["costs"]["output"]
    ranks = uneven.allocate(output, 16, uneven.ranks_for(8, rank_16=True)).view(24, 32)
    figure, axes = plt.subplots(figsize=(8, 3.9))
    below = torch.zeros(24)
    names = ("rank 4", "rank 8", "rank 16", "full matrix")
    for rank, color, name in reversed(list(zip((4, 8, 16, uneven.DENSE), RAMP, names, strict=True))):
        heads = (ranks == rank).sum(1)
        axes.bar(range(1, 25), heads, 0.74, below, color=color, edgecolor="white", linewidth=1.2, label=name)
        below += heads
        print(f"{name}: {heads.sum()} states")
    axes.set(xlim=(0.4, 24.6), ylim=(0, 32))
    axes.set_xticks([1, 6, 12, 18, 24])
    axes.set_yticks([0, 8, 16, 24, 32])
    axes.set_xlabel("Gated DeltaNet layer, first to last")
    axes.set_title("Heads per layer, by the rank they get", loc="left", fontsize=13, weight="bold", pad=34)
    axes.legend(
        loc="lower left", bbox_to_anchor=(-0.01, 1.0), ncols=4, frameon=False, handlelength=0.9, handleheight=0.9
    )
    axes.grid(axis="y")
    return figure


def step_time():
    """Tables of "What limits the kernels" (256 chats); ours: the same recording with the CUDA kernels."""
    rows = [("SGLang as shipped", 6.82, 13.04), ("LeapQuant", 2.26, 8.64), ("ours", 0.57, 7.11)]
    figure, axes = plt.subplots(figsize=(8, 2.7))
    for y, (_, state, step) in enumerate(rows):
        first = {"label": "reading and writing states"} if y == 0 else {}
        second = {"label": "rest of the model"} if y == 0 else {}
        axes.barh(y, state, 0.5, color=BLUE, edgecolor="white", linewidth=1.5, **first)
        axes.barh(y, step - state, 0.5, state, color=GRAY, edgecolor="white", linewidth=1.5, **second)
        axes.text(step + 0.15, y, f"{step:.1f} ms", va="center", weight="bold")
        size = 11 if state > 1 else 9
        axes.text(state / 2, y, f"{state:.1f}", va="center", ha="center", color="white", weight="bold", fontsize=size)
    axes.set(xlim=(0, 14.4), ylim=(2.5, -0.5))
    axes.set_yticks(range(3), [name for name, *_ in rows], color=INK)
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    axes.set_title("Time of one step with 256 chats", loc="left", fontsize=13, weight="bold", pad=32)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncols=2, frameon=False, handlelength=0.9)
    return figure


def speed():
    """Table of "Other engines, small batches and long prompts", 128 prompt tokens."""
    chats = [1, 8, 32, 128, 256, 512]
    lines = [
        ("ours", BLUE, [330, 2505, 9193, 26190, 35713, 40749]),
        ("LeapQuant", "#6b6b6b", [302, 2286, 8115, 22211, 29340, 32995]),
        ("SGLang, 16-bit states", "#969696", [328, 2425, 8115, 20251, 25803, 28687]),
        ("SGLang as shipped", "#bdbdbd", [320, 2292, 7204, 15959, 19373, 20901]),
    ]
    figure, axes = plt.subplots(figsize=(8, 4.1))
    for name, color, tokens in lines:
        ours = name == "ours"
        axes.plot(chats, tokens, "-o", color=color, linewidth=2.6 if ours else 2, markersize=7, markeredgecolor="white")
        axes.annotate(
            name, (512, tokens[-1]), (9, 0), textcoords="offset points", va="center", weight="bold" if ours else None
        )
    axes.set_xscale("log", base=2)
    axes.set(xlim=(0.93, 560), ylim=(0, 44000))
    axes.set_xticks(chats, [str(n) for n in chats])
    axes.set_yticks([0, 10000, 20000, 30000, 40000], ["0", "10K", "20K", "30K", "40K"])
    axes.set_xlabel("chats at once")
    axes.set_title("Tokens per second, all chats together", loc="left", fontsize=13, weight="bold", pad=12)
    axes.grid(axis="y")
    return figure


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spectra", type=Path, default=Path("artifacts/spectra/Qwen3.5-4B.pt"))
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    figures = {
        "low-rank-shapes": low_rank_shapes(),
        "buffer": buffer(),
        "lost-energy": lost_energy(args.spectra),
        "chosen-ranks": chosen_ranks(),
        "step-time": step_time(),
        "speed": speed(),
    }
    for name, figure in figures.items():
        figure.savefig(args.out / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.12, facecolor="white")


if __name__ == "__main__":
    main()
