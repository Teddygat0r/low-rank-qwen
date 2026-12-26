"""Draw the figures of docs/blog.md into docs/images.

    uv run --with matplotlib python scripts/blog_figures.py

`--spectra` are the singular values of all states after 128 texts of 2,048 tokens, which `slurm/spectra.sbatch`
records. `--traces` holds every GPU kernel of 32 decode steps with 256 chats, recorded for each version with

    LOWRANK_QWEN_CUDA=decode,fold sbatch -p background --time=00:08:00 slurm/server_profile.sbatch dense --keep-trace

and the same for `adaptive-u16-rebasis-int8-w8-r16`. The other numbers are copied from docs/results.md.
"""

import argparse
import collections
import gzip
import json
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
    """Totals of the two recordings in `--traces`, waits of the GPU included.

    LeapQuant is from the table in "What limits the kernels", recorded a day earlier, when a step of SGLang as shipped
    took 13.04 ms, 6.82 of them for states.
    """
    rows = [("SGLang as shipped", 6.81, 12.82), ("LeapQuant", 2.26, 8.64), ("ours", 0.59, 7.09)]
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


BEFORE, AFTER = "dense-256x128", "adaptive-u16-rebasis-int8-w8-r16-256x128"
FIRST_KERNEL = "_fused_decode_metadata_kernel"  # of every step

# Kernels that start a new part of the step, with the name of that part and of the piece of it they belong to. The
# kernels in between (norms, sums, activations) count to the piece before them.
PIECES = (
    (FIRST_KERNEL, "rest", "bookkeeping"),
    ("nvjet_sm90_tst_192x128", "Gated DeltaNet", "matrix products"),
    ("_fused_qkvzba_causal_conv1d", "Gated DeltaNet", "convolution"),
    ("fused_recurrent_gated_delta", "Gated DeltaNet", "states"),
    ("decode", "Gated DeltaNet", "states"),
    ("_layer_norm_fwd", "Gated DeltaNet", "matrix products"),
    ("nvjet_sm90_tst_168x128", "attention", "matrix products"),
    ("flash::enable_sm90_or_later", "attention", "KV cache"),
    ("_fused_sigmoid_mul", "attention", "matrix products"),
    ("nvjet_sm90_tst_144x128", "feed-forward", "matrix products"),
    ("nvjet_sm90_tst_320x128", "rest", "scores of all words"),
    ("low_rank_int8", "Gated DeltaNet", "cut"),
    ("rank_16_int8", "Gated DeltaNet", "cut"),
    ("dense_int8", "Gated DeltaNet", "cut"),
    ("softcap", "rest", "choosing the word"),
    ("vectorized_elementwise_kernel", "rest", "bookkeeping"),
)


def recorded_steps(trace: Path) -> list[list[tuple[float, float, str, str]]]:
    """The kernels of every whole step: start and duration in ms, part and piece."""
    with gzip.open(trace) as file:
        events = json.load(file)["traceEvents"]
    events = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    steps, place, after_scores = [], ("rest", "bookkeeping"), False
    for e in sorted(events, key=lambda e: e["ts"]):
        name = e["name"]
        if name == FIRST_KERNEL:
            steps.append([])
            start, after_scores = e["ts"], False
        if not steps:
            continue
        for key, part, piece in PIECES:
            if name == key if key == "decode" else key in name:
                if key != "vectorized_elementwise_kernel" or after_scores:
                    place = part, piece
                after_scores |= piece == "scores of all words"
                break
        steps[-1].append(((e["ts"] - start) / 1e3, e["dur"] / 1e3, *place))
    return steps[:-1]  # the last one may not be complete


def length(step) -> float:
    return max(start + duration for start, duration, *_ in step)


def has_cut(step) -> bool:
    return any(piece == "cut" for *_, piece in step)


def median_step(steps):
    return sorted(steps, key=length)[len(steps) // 2]


def step_timeline(before, after):
    rows = [
        ("SGLang as shipped", median_step(before)),
        ("ours, 7 of 8 steps", median_step([s for s in after if not has_cut(s)])),
        ("ours, every 8th step", median_step([s for s in after if has_cut(s)])),
    ]
    colors = {"states": BLUE, "cut": ORANGE, "KV cache": "#7d7d7d"}
    names = {"states": "reading and writing states", "cut": "cutting", "KV cache": "attention", None: "everything else"}
    figure, axes = plt.subplots(figsize=(8, 3.0))
    for y, (name, step) in enumerate(rows):
        for start, duration, _, piece in step:
            order = 3 if piece in colors else 2  # kernels overlap by a microsecond or two
            axes.barh(
                y, duration, 0.56, start, color=colors.get(piece, "#d6d6d6"), linewidth=0, snap=False, zorder=order
            )
        axes.text(length(step) + 0.15, y, f"{length(step):.1f} ms", va="center", weight="bold")
        print(f"{name}: {length(step):.2f} ms")
    for piece, label in names.items():
        axes.barh(0, 0, color=colors.get(piece, "#d6d6d6"), label=label)
    axes.set(xlim=(0, 14.2), ylim=(2.5, -0.5))
    axes.set_yticks(range(3), [name for name, _ in rows], color=INK)
    axes.set_xticks(range(0, 13, 2))
    axes.set_xlabel("milliseconds")
    axes.set_title("Every GPU kernel of one step, 256 chats", loc="left", fontsize=13, weight="bold", pad=32)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncols=4, frameon=False, handlelength=0.9)
    return figure


def mean_times(steps) -> dict[tuple[str, str], float]:
    """Milliseconds per step of every piece, over whole periods of 8 steps."""
    steps = steps[: len(steps) // 8 * 8]
    total = collections.Counter()
    for step in steps:
        for _, duration, part, piece in step:
            total[part, piece] += duration / len(steps)
    return total


def one_layer(before, after):
    """An average Gated DeltaNet layer with its feed-forward layer."""
    order = [
        ("Gated DeltaNet", "matrix products", "#d6d6d6"),
        ("Gated DeltaNet", "convolution", "#a8a8a8"),
        ("Gated DeltaNet", "states", BLUE),
        ("Gated DeltaNet", "cut", ORANGE),
        ("feed-forward", "matrix products", "#ececec"),
    ]
    labels = (
        "matrix products",
        "convolution",
        "reading and writing states",
        "cutting (mean per step)",
        "feed-forward layer",
    )
    figure, axes = plt.subplots(figsize=(8, 2.5))
    for y, steps in enumerate((before, after)):
        left, times = 0.0, mean_times(steps)
        for (part, piece, color), label in zip(order, labels, strict=True):
            width = 1e3 * times[part, piece] / (32 if part == "feed-forward" else 24)
            axes.barh(y, width, 0.52, left, color=color, edgecolor="white", linewidth=1.2, label=label if y else None)
            if width > 14:
                ink = "white" if color == BLUE else INK
                axes.text(left + width / 2, y, f"{width:.0f}", ha="center", va="center", color=ink, weight="bold")
            print(f"layer, {'after' if y else 'before'}, {label}: {width:.1f} us")
            left += width
        axes.text(left + 5, y, f"{left:.0f} µs", va="center", weight="bold")
    axes.set(xlim=(0, 480), ylim=(1.5, -0.5))
    axes.set_yticks(range(2), ["SGLang as shipped", "ours"], color=INK)
    axes.set_xticks([])
    axes.spines["bottom"].set_visible(False)
    axes.set_title("One Gated DeltaNet layer, 256 chats", loc="left", fontsize=13, weight="bold", pad=50)
    axes.legend(loc="lower left", bbox_to_anchor=(-0.01, 0.98), ncols=3, frameon=False, handlelength=0.9)
    return figure


def flame(before, after):
    """Flame graphs of both versions on one scale: the step, its parts, and the pieces of the parts."""
    figure, axes = plt.subplots(figsize=(8, 4.4))
    grays = {"Gated DeltaNet": "#bcd7f7", "attention": "#cfcfcf", "feed-forward": "#dedede", "rest": "#ececec"}
    colors = {"states": BLUE, "cut": ORANGE}

    def block(left, width, y, color, text, ink=INK):
        axes.barh(y, width, 0.94, left, color=color, edgecolor="white", linewidth=1.2)
        stacked = "\n".join([*text.split(), f"{width:.1f}"])
        for shown in (f"{text}, {width:.1f} ms", stacked, f"{width:.1f}"):
            if max(map(len, shown.split("\n"))) * 0.122 < width:
                axes.text(left + width / 2, y, shown, ha="center", va="center", color=ink, fontsize=9)
                break

    for base, name, steps in ((4.0, "SGLang as shipped", before), (0.0, "ours", after)):
        times = mean_times(steps)
        whole = sum(times.values())

        block(0, whole, base, "#f3f3f3", f"{name}: one step")
        left = 0.0
        for part, gray in grays.items():
            pieces = {piece: ms for (p, piece), ms in times.items() if p == part}
            block(left, sum(pieces.values()), base + 1, gray, part)
            for piece in sorted(pieces, key=lambda piece: (piece not in colors, -pieces[piece])):
                ink = "white" if piece in colors else INK
                block(left, pieces[piece], base + 2, colors.get(piece, gray), piece, ink)
                print(f"flame, {name}, {part}, {piece}: {pieces[piece]:.3f} ms")
                left += pieces[piece]
    axes.set(xlim=(0, 12.9), ylim=(-0.6, 6.6))
    axes.axis("off")
    axes.set_title("Where the kernel time of a step goes, 256 chats", loc="left", fontsize=13, weight="bold", pad=8)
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
    parser.add_argument("--traces", type=Path, default=Path("artifacts/step-traces"))
    parser.add_argument("--out", type=Path, default=Path("docs/images"))
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    before, after = (recorded_steps(args.traces / f"{name}.trace.json.gz") for name in (BEFORE, AFTER))
    figures = {
        "low-rank-shapes": low_rank_shapes(),
        "buffer": buffer(),
        "lost-energy": lost_energy(args.spectra),
        "chosen-ranks": chosen_ranks(),
        "step-time": step_time(),
        "speed": speed(),
        "step-timeline": step_timeline(before, after),
        "one-layer": one_layer(before, after),
        "flame": flame(before, after),
    }
    for name, figure in figures.items():
        figure.savefig(args.out / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=0.12, facecolor="white")


if __name__ == "__main__":
    main()
