"""Tables of the speed grid from the results of slurm/throughput.sbatch (run with GRID=1).

    python scripts/speed_table.py results/speed --reference dense-bf16

Pools all jobs of a configuration: every cell is the median of all repeats, "±" half the distance between the fastest
and the slowest one, both in tokens per second. The last table says how often an answer starts with the same characters
as the first answer the reference gave to the same prompt. The row of the reference itself compares its own repeats:
rounding differs with the batch, so this is the most that a correct method can reach.
"""

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path

SAME_CHARACTERS = 40  # about ten tokens


def load(folder: Path, text: str, window: int) -> dict[str, dict[tuple[int, int], dict[str, list]]]:
    """All repeats on this text and window, by configuration and point (context, batch)."""
    runs = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for path in sorted(folder.glob("*/throughput/*.json")):
        run = json.loads(path.read_text())
        for point in run["points"]:
            if (point.get("text", "gsm8k"), point.get("asked_window", 256)) != (text, window):
                continue
            cell = runs[run["label"]][point["context"], point["batch"]]
            for key in ("tokens_per_second", "prompt_seconds", "answers"):
                cell[key] += point[key]
    return runs


def table(title: str, runs: dict, points: list[tuple[int, int]], text) -> str:
    """One row per configuration; `text(label, point)` fills the cells it has results for."""
    lines = [f"\n### {title}\n", "| prompt tokens | " + " | ".join(str(context) for context, _ in points) + " |"]
    lines += ["|---|" + "---:|" * len(points), "| **batch** | " + " | ".join(f"**{b}**" for _, b in points) + " |"]
    for label, cells in runs.items():
        lines.append(f"| {label} | " + " | ".join(text(label, p) if p in cells else "" for p in points) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--reference", default="dense-bf16", help="what the other configurations are compared with")
    parser.add_argument("--text", default="gsm8k", help="as in scripts/throughput.py")
    parser.add_argument("--window", type=int, default=256, help="as in scripts/throughput.py")
    args = parser.parse_args()

    runs = load(args.folder, args.text, args.window)
    points = sorted({point for cells in runs.values() for point in cells})
    reference = runs[args.reference]

    def speeds(label: str, point: tuple[int, int]) -> list[float]:
        return runs[label][point]["tokens_per_second"]

    def speed(label, point):
        values = speeds(label, point)
        return f"{statistics.median(values):.0f} ±{(max(values) - min(values)) / 2:.0f}"

    def ratio(label, point):
        if point not in reference:
            return ""
        return f"{statistics.median(speeds(label, point)) / statistics.median(speeds(args.reference, point)):.2f}x"

    def prompt_speed(label, point):
        context, batch = point
        return f"{context * batch / statistics.median(runs[label][point]['prompt_seconds']):.0f}"

    def same_start(label, point):
        if point not in reference:
            return ""
        expected, *others = reference[point]["answers"]
        answers = others if label == args.reference else runs[label][point]["answers"]
        same = [a[:SAME_CHARACTERS] == e[:SAME_CHARACTERS] for repeat in answers for a, e in zip(repeat, expected)]
        return f"{statistics.mean(same):.0%}" if same else ""

    print(table("Decode speed, tokens per second", runs, points, speed))
    print(table(f"Decode speed relative to {args.reference}", runs, points, ratio))
    print(table("Prompt processing, tokens per second", runs, points, prompt_speed))
    print(table(f"Answers that start like those of {args.reference}", runs, points, same_start))
    for path in sorted(args.folder.glob("*/gsm8k/*.json")):
        run = json.loads(path.read_text())
        print(f"GSM8K {path.stem} (job {path.parts[-3]}): {run['num_correct']} of {run['num_problems']}")


if __name__ == "__main__":
    main()
