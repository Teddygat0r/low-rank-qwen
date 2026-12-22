"""Summarise benchmark results as Markdown tables, one per benchmark.

    python scripts/report.py                 # everything under results/
    python scripts/report.py gsm8k mmlu      # only these benchmarks
    python scripts/report.py --results-dir results/compare/Qwen3.5-27B --spectra artifacts/spectra/Qwen3.5-27B.pt

Each configuration is compared with the `dense` run on the same problems: "lost" are problems
dense solved and the configuration did not, "gained" the reverse. `dense-rerun` is the same
dense model served a second time, which shows how much greedy decoding alone moves between
runs (requests are batched differently, which changes floating-point rounding).
"""

import argparse
import json
from pathlib import Path

from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.formats import formats
from lowrank_qwen.spectra import Spectra
from lowrank_qwen.subspace import Basis

LAYERS, HEADS, VALUE_DIM, KEY_DIM = 24, 32, 128, 128  # Qwen3.5-4B's Gated DeltaNet states, float32
DENSE_STATE_MIB = LAYERS * HEADS * VALUE_DIM * KEY_DIM * 4 / 2**20


KNOWN_SIZES: dict[str, float] = {}  # MiB by label, from --spectra


def state_mib(label: str, bases_dir: Path) -> float:
    """Recurrent state per request of the configuration a run is labelled with."""
    label = label.removesuffix("-rerun")  # a second run of the same configuration
    if label in KNOWN_SIZES:
        return KNOWN_SIZES[label]
    path = bases_dir / f"{label}.safetensors"
    if path.exists():
        return Basis.load(path).state_bytes(value_dim=VALUE_DIM) / 2**20
    if adaptive := AdaptiveState.parse(label):
        return adaptive.state_bytes(LAYERS, HEADS, VALUE_DIM, KEY_DIM) / 2**20
    return DENSE_STATE_MIB


def table(benchmark_dir: Path, bases_dir: Path) -> str:
    runs = {path.stem: json.loads(path.read_text()) for path in sorted(benchmark_dir.glob("*.json"))}
    dense = {p["id"]: p["correct"] for p in runs["dense"]["problems"]} if "dense" in runs else None
    lines = [
        "| configuration | state MiB | accuracy | lost / gained vs dense | tokens per answer | truncated | tokens/s |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, run in sorted(runs.items(), key=lambda item: (-state_mib(item[0], bases_dir), item[0])):
        accuracy, count = run["accuracy"], run["num_problems"]
        error = (accuracy * (1 - accuracy) / count) ** 0.5
        if dense is None or label == "dense":
            flips = ""
        else:
            lost = sum(dense[p["id"]] and not p["correct"] for p in run["problems"])
            gained = sum(p["correct"] and not dense[p["id"]] for p in run["problems"])
            flips = f"{lost} / {gained}"
        lines.append(
            f"| {label} | {state_mib(label, bases_dir):.1f} | {accuracy:.1%} ± {error:.1%} | {flips} "
            f"| {run['mean_completion_tokens']:.0f} | {run['num_truncated']} | {run['generated_tokens_per_second']:.0f} |"
        )
    return "\n".join(lines)


def throughput_table(throughput_dir: Path, bases_dir: Path) -> str:
    """Decode tokens per second by batch size, with the speed-up over dense in brackets."""
    runs = {
        path.stem: json.loads(path.read_text())["decode_tokens_per_second"] for path in throughput_dir.glob("*.json")
    }
    batch_sizes = sorted(runs["dense"], key=int)
    lines = [
        "| configuration | state MiB | " + " | ".join(f"batch {size}" for size in batch_sizes) + " |",
        "|---|---:|" + "---:|" * len(batch_sizes),
    ]
    for label, rates in sorted(runs.items(), key=lambda item: -state_mib(item[0], bases_dir)):
        cells = [f"{rates[size]:.0f} ({rates[size] / runs['dense'][size]:.2f}x)" for size in batch_sizes]
        lines.append(f"| {label} | {state_mib(label, bases_dir):.1f} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def chat_table(chat_dir: Path, bases_dir: Path) -> str:
    """Accuracy in long chats, overall and by third of the chat (early / middle / late rounds)."""
    lines = [
        "| configuration | state MiB | mode | math | math by third | recall | recall by third | tokens per chat |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    runs = [json.loads(path.read_text()) for path in chat_dir.glob("*.json")]
    for run in sorted(runs, key=lambda run: (-state_mib(run["label"], bases_dir), run["label"], run["mode"])):
        cells = []
        for kind in ("math", "recall"):
            turns = [turn for chat in run["chats"] for turn in chat if turn["kind"] == kind]
            thirds = [[], [], []]
            for turn in turns:
                thirds[(turn["round"] - 1) * 3 // run["rounds"]].append(turn["correct"])
            cells.append(f"{sum(turn['correct'] for turn in turns) / len(turns):.1%}")
            cells.append(" / ".join(f"{sum(third) / len(third):.1%}" for third in thirds))
        length = sum(chat[-1]["context_tokens"] for chat in run["chats"]) / len(run["chats"])
        lines.append(
            f"| {run['label']} | {state_mib(run['label'], bases_dir):.1f} | {run['mode']} | "
            + " | ".join(cells)
            + f" | {length:.0f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("benchmarks", nargs="*", help="default: every benchmark with results")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--bases-dir", type=Path, default=Path("artifacts/bases"))
    parser.add_argument("--spectra", type=Path, help="for models other than Qwen3.5-4B and for the published methods")
    args = parser.parse_args()

    if args.spectra:
        spectra = Spectra.load(args.spectra)
        states = spectra.singular_values[0, ..., 0].numel()
        KNOWN_SIZES.update({label: states * cost.kept / 2**20 for label, cost in formats(spectra).items()})

    names = args.benchmarks or sorted(p.name for p in args.results_dir.iterdir() if any(p.glob("*.json")))
    for name in names:
        make_table = throughput_table if name == "throughput" else chat_table if name.startswith("chat-") else table
        print(f"### {name}\n\n{make_table(args.results_dir / name, args.bases_dir)}\n")


if __name__ == "__main__":
    main()
