"""Run one decode step of a method's state kernels under Nsight Compute, to see what limits them. (needs one GPU)

    ncu --profile-from-start off ... python scripts/kernel_profile.py --method ours --period 8

`scripts/ncu_report.py` turns the counters into a roofline table. Only the launches of one full period are
profiled: the appending step of `--layers` layers with a half-full buffer, and one write-back.
"""

import argparse

import torch
from buffer_speed import DIM, HEADS, KEY_HEADS, LAYERS, Bench, dense_pool, stores

from lowrank_qwen.sglang_states import DenseStore


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", required=True, help="`dense`, `dense-bf16` or one of buffer_speed.py")
    parser.add_argument("--variant", type=int, default=0, help="which of the method's stores")
    parser.add_argument("--period", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--layers", type=int, nargs="+", default=[0, 6, 12, 18])
    parser.add_argument("--steps", type=int, default=1, help="LeapQuant writes back inside its step: take a whole period")
    args = parser.parse_args()

    bench = Bench(args.batch_size)
    if args.method.startswith("dense"):
        pool = dense_pool(args.batch_size, torch.bfloat16 if args.method.endswith("bf16") else torch.float32)
        name, store = args.method, DenseStore(pool, KEY_HEADS)
        pool.normal_()
    else:
        name, store = list(stores(args.method, args.batch_size, [args.period]))[args.variant]
        bench.fill(store)

    def step(layers):
        store.before_decode()
        for layer in layers:
            store.decode(layer, bench.mixed, bench.a, bench.b, bench.A_log, bench.dt_bias, bench.slots, bench.out)

    period = getattr(store, "period", args.period)
    for _ in range(2 * period + period // 2):  # compiles everything and leaves the buffer half full
        step(range(LAYERS))
        store.after_decode(bench.slots)
    torch.cuda.synchronize()
    print(f"### {name}; states {LAYERS} x {HEADS} of {DIM} x {DIM}", flush=True)
    torch.cuda.cudart().cudaProfilerStart()
    for _ in range(args.steps):
        step(args.layers)
    torch.cuda.synchronize()
    if hasattr(store, "fold"):
        store.fold(bench.slots)
    elif hasattr(store, "clean_up"):
        store.clean_up(store.due[-1], bench.slots)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStop()


if __name__ == "__main__":
    main()
