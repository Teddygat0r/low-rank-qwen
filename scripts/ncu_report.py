"""Roofline table from the counters `slurm/ncu.sbatch` collected. (CPU only)

    python scripts/ncu_report.py results/ncu/*.csv

One line per kernel, over all its launches: the time, float32 operations per byte of main memory, how busy main memory, the
on-chip scratch memory and the arithmetic units were (shares of what the GPU can sustain), and what the threads waited for.
"""

import argparse
import csv
import io
from collections import defaultdict
from pathlib import Path

OP = "smsp__sass_thread_inst_executed_op_{}_pred_on.sum"
FLOPS = {OP.format("fadd"): 1, OP.format("fmul"): 1, OP.format("ffma"): 2}
PEAK_FMA = "sm__sass_thread_inst_executed_op_ffma_pred_on.sum.peak_sustained"
STALL = "smsp__average_warps_issue_stalled_{}_per_issue_active.ratio"
STALLS = {
    "long_scoreboard": "main memory",
    "short_scoreboard": "scratch memory",
    "mio_throttle": "scratch memory queue",
    "math_pipe_throttle": "busy arithmetic units",
    "wait": "fixed delays",
    "dispatch_stall": "dispatch",
    "not_selected": "other threads",
}
FLOPS |= {OP.format("fadd2"): 2, OP.format("fmul2"): 2, OP.format("ffma2"): 4}


def launches(path: Path) -> list[dict]:
    text = path.read_text()
    rows = list(csv.reader(io.StringIO(text[text.index('"ID"') :])))
    header, units = rows[0], rows[1]
    result = []
    for row in rows[2:]:
        if len(row) == len(header):
            values = {"kernel": row[header.index("Kernel Name")]}
            for name, unit, value in zip(header, units, row):
                try:
                    values[name] = float(value.replace(",", ""))
                except ValueError:
                    continue
                values[f"{name} unit"] = unit
            result.append(values)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--columns", action="store_true", help="only list the counters in the first file")
    args = parser.parse_args()
    if args.columns:
        for name, value in launches(args.files[0])[0].items():
            if not name.endswith(" unit"):
                print(name, value)
        return
    print(
        "| method | kernel | launches | us each | flop/byte | main memory | scratch memory | arithmetic | waits for |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|---|")
    for path in args.files:
        kernels = defaultdict(list)
        for launch in launches(path):
            if launch["gpu__time_duration.sum"] > 10_000:  # leaves out the small copies in between
                kernels[launch["kernel"]].append(launch)
        for kernel, runs in kernels.items():
            ns = sum(run["gpu__time_duration.sum"] for run in runs)
            flops = sum(weight * run.get(name, 0) for run in runs for name, weight in FLOPS.items())
            moved = sum(run["dram__bytes_read.sum"] + run["dram__bytes_write.sum"] for run in runs)

            def mean(name, runs=runs, ns=ns):  # weighted by time
                return sum(run.get(name, float("nan")) * run["gpu__time_duration.sum"] for run in runs) / ns

            ceiling = mean(PEAK_FMA) * 2 * mean("gpc__cycles_elapsed.avg.per_second") / 1e9  # flops per ns
            total = mean("smsp__average_warp_latency_per_inst_issued.ratio")
            waits = sorted(((mean(STALL.format(name)) / total, label) for name, label in STALLS.items()), reverse=True)
            print(
                f"| {path.stem} | {kernel[:40]} | {len(runs)} | {ns / len(runs) / 1e3:.0f} | {flops / max(moved, 1):.1f} "
                f"| {mean('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'):.0f}% ({moved / ns / 1e3:.2f} TB/s) "
                f"| {mean('l1tex__data_pipe_lsu_wavefronts.avg.pct_of_peak_sustained_elapsed'):.0f}% "
                f"| {100 * flops / ns / ceiling:.0f}% ({flops / ns / 1e3:.1f} Tflop/s) "
                f"| {', '.join(f'{label} {share:.0%}' for share, label in waits[:2])} |"
            )


if __name__ == "__main__":
    main()
