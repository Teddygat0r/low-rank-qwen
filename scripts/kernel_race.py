"""Time published decode kernels of Gated DeltaNet and ours in isolation, and measure their error. (needs one GPU)

    source ~/.claude/skills/coriander-slurm/scripts/env.sh
    LOWRANK_QWEN_CUDA=decode,fold sbatch -p background --time=00:03:00 slurm/python.sbatch scripts/kernel_race.py --only "ours, average 16"
    KERNELS=... VENV=.venv-vllm sbatch -p background --time=00:05:00 slurm/python.sbatch scripts/kernel_race.py --environment vllm
    python scripts/kernel_race.py --table results/kernels/*.jsonl

Speed: milliseconds per token for the 24 linear-attention layers of Qwen3.5-4B on random inputs, as a recorded CUDA
graph. Kernels that write their states every few tokens are timed over whole periods, so the writes are included.
Error: 96 tokens with new random inputs each, from an empty state, against the same recurrence in float64; the relative
error of the output, averaged over the last 32 tokens. "few" uses keys from 4 directions per head, so that a state of low
rank loses nothing and only the arithmetic is left; "any" uses fully random keys, the worst case for a low rank.
"""

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from race_kernels import DIM, HEADS, LAYERS, REGISTRY, Inputs, Reference

import lowrank_qwen
from lowrank_qwen.sglang_adaptive import cuda

TOKENS = 96
CHECKED = 32
BATCHES = [1, 8, 32, 128, 256, 512]


def recorded(function):
    function()  # compiles
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        function()
    return graph


def error(make, directions: int | None) -> float:
    torch.manual_seed(0)
    x = Inputs(4, directions)
    kernel = make(x, 1)
    for layer in range(kernel.count):
        kernel.load(layer, torch.zeros(x.batch, HEADS, DIM, DIM, device="cuda"))
    reference, errors = Reference(x, kernel.per_key), []
    for token in range(TOKENS):
        x.draw()
        expected = kernel.expected(reference.step(x))
        kernel.before()
        for layer in range(kernel.count):
            x.out.zero_()
            kernel.run(layer, token % kernel.cycle)
            errors.append((x.out[:, 0] - expected).norm() / expected.norm())
            if hasattr(kernel, "write_back") and token % kernel.cycle == kernel.cycle - 1:
                kernel.write_back(layer)
        kernel.after()
    return torch.stack(errors[-CHECKED * kernel.count :]).mean().item()


def speed(make, batch: int) -> tuple[list[float], object]:
    torch.manual_seed(0)
    x = Inputs(batch)
    kernel = make(x, LAYERS)
    for layer in range(kernel.count):
        dense = torch.randn(batch, HEADS, DIM, DIM, device="cuda") * 0.9 ** torch.arange(DIM, device="cuda")
        kernel.load(layer, dense)
    del dense

    def tokens():
        for token in range(kernel.cycle):
            for layer in range(kernel.count):
                kernel.run(layer, token)

    kernel.before()
    graph = recorded(tokens)

    def measure(repeats: int) -> float:
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            kernel.before()
            graph.replay()
            kernel.after()
        torch.cuda.synchronize()
        return (time.perf_counter() - started) / repeats / kernel.cycle * 1e3

    shortest = -(-48 // kernel.cycle)
    first = measure(shortest)
    repeats = max(shortest, round(200 / first / 48) * shortest)
    assert x.out.isfinite().all()
    return [measure(repeats) for _ in range(2)], kernel


def table(paths: list[Path]) -> None:
    rows: dict[str, dict] = {}
    for path in paths:
        for line in path.read_text().splitlines():
            entry = json.loads(line)
            row = rows.setdefault(entry["name"], {"ms": {}})
            if "ms" in entry:
                row["ms"][entry["batch"]] = entry["ms"]
            row |= {key: entry[key] for key in ("few", "any", "bytes") if key in entry}
    print("| kernel | MiB per request | " + " | ".join(map(str, BATCHES)) + " | error, few | error, any |")
    print("|---" * (len(BATCHES) + 4) + "|")
    for name, row in rows.items():
        means = [sum(ms) / len(ms) if (ms := row["ms"].get(batch)) else None for batch in BATCHES]
        cells = ["–" if mean is None else f"{mean:.3f}" if mean < 1 else f"{mean:.2f}" for mean in means]
        errors = [f"{row[key]:.2%}" if key in row else "–" for key in ("few", "any")]
        print(f"| {name} | {row.get('bytes', 0) / 2**20:.1f} | " + " | ".join([*cells, *errors]) + " |")


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--environment", choices=["main", "vllm", "leapquant"], default="main")
    parser.add_argument("--only", nargs="+", default=[""], help="parts of the names of the kernels to run")
    parser.add_argument("--skip", nargs="+", default=[], help="parts of the names of the kernels to leave out")
    parser.add_argument("--batch-sizes", type=int, nargs="*", default=BATCHES)
    parser.add_argument("--no-error", action="store_true")
    parser.add_argument("--table", type=Path, nargs="+", help="print the table of these results instead")
    args = parser.parse_args()
    if args.table:
        table(args.table)
        return
    output = Path(f"results/kernels/{os.environ.get('SLURM_JOB_ID', 'local')}.jsonl")
    output.parent.mkdir(parents=True, exist_ok=True)

    def save(**entry):
        with output.open("a") as file:
            file.write(json.dumps(entry) + "\n")

    if args.environment != "vllm":
        print(f"our code: {lowrank_qwen.__file__}, kernels in CUDA: {sorted(cuda.ENABLED)}", flush=True)
    for name, (environment, make) in REGISTRY.items():
        chosen = any(part in name for part in args.only) and not any(part in name for part in args.skip)
        if environment != args.environment or not chosen:
            continue
        started = time.perf_counter()
        try:
            if not args.no_error:
                few, everything = error(make, 4), error(make, None)
                save(name=name, few=few, any=everything)
                print(f"{name}: error {few:.3%} few, {everything:.3%} any", flush=True)
            for batch in args.batch_sizes:
                ms, kernel = speed(make, batch)
                save(name=name, batch=batch, ms=ms, bytes=kernel.bytes, prepared=kernel.prepared, note=kernel.note)
                print(f"{name}: batch {batch}: {ms[0]:.3f} {ms[1]:.3f} ms, {kernel.bytes / 2**20:.2f} MiB", flush=True)
                del kernel
                gc.collect()
                torch.cuda.empty_cache()
        except Exception as problem:  # one kernel that does not work must not stop the others
            print(f"{name}: FAILED {type(problem).__name__}: {str(problem)[:600]}", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        print(f"  ({time.perf_counter() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
