"""Where the GPU time of a decode step goes in a running SGLang server, by kernel.

    python scripts/server_profile.py --port 30000 --label dense-bf16
    python scripts/server_profile.py --port 30000 --label dense-mtp3-bf16 --text aime --points 32x128 128x128 32x16384
    python scripts/server_profile.py --port 30000 --label dense-bf16 --prompts --points 256x128 32x4096

For each point `REQUESTSxPROMPT` decodes that many requests at once and has the server record `--steps` steps in the
middle (every kernel, also those inside CUDA graphs). Prints milliseconds per step by group and the longest kernels, and
saves both to `<out-dir>/server-profile/<label>[-<point>].json`. Recording slows the server's CPU loop down, by up to
half with few requests: compare kernels, not the time in which nothing runs. With speculative decoding a step is one
check of the guesses: guessing, the target model's pass over all of them, and undoing the wrong ones. It is then also
split into the target's pass and the rest.

With `--prompts` it records how the server reads the prompts instead, all of them and nothing else (each request asks for
one token). The numbers are then milliseconds for all prompts together.

If several GPUs share the model, the numbers are those of the first one.
"""

import argparse
import asyncio
import collections
import gzip
import json
import os
import re
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

from throughput import SGLang, decode, prompts, text_statistics

GROUPS = [  # the first match counts
    (
        "state: write back",
        r"^(low_rank|rank_16|dense)(_(bf16|int8))?$|^close$|_fold_kernel|_fold_dense|_rebase_|_small_svd|_local_svd|flush|replay.*(write|commit|fold|materiali)",
    ),
    ("state: undo wrong guesses", r"^accept$|_recon_kernel|_fused_mamba_state_scatter|_fused_conv_window_scatter|spec_fold|compact_commit|exact_fold"),
    ("state: check guesses", r"fused_sigmoid_gating|^check$|spec_circular|_check_kernel"),
    ("state: cut after a prompt", r"^first_cut$"),
    ("state: read prompts", r"^chunk_|^recompute_w_u|delta_rule_dsl"),
    ("state: read and append", r"^decode$|_append|gated_delta|gdn|kda|step_kernel|kstep|replayssm|uneven|_low_rank"),
    # In Qwen4's sparse attention (QSA) an indexer first scores all earlier tokens (`mqa`) and picks some (top-k). The
    # experts and the choice of guesses have top-k kernels of their own.
    ("attention: choosing tokens", r"qsa|mqa|indexer|^(?!.*(moe|draft)).*top_?k"),
    ("exchange between GPUs, with waiting for them", r"all_?reduce|all_?gather|reduce_scatter|nccl"),
    ("around the states: convolution, gated norm", r"causal_conv1d|norm_gated"),
    ("attention", r"flash|attn|attention|sdpa|scaled_dot|kv_?cache|sparse_gqa"),
    ("copies", r"^Memcpy|^Memset|copy|fill"),
]


def group(name: str) -> str:
    return next((label for label, pattern in GROUPS if re.search(pattern, name, re.IGNORECASE)), "other")


def ask(url: str, command: str, body: dict) -> None:
    """Sends one of the commands that only an admin may send."""
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['SGLANG_ADMIN_API_KEY']}"}
    urllib.request.urlopen(urllib.request.Request(f"{url}/{command}", json.dumps(body).encode(), headers)).read()


async def record(
    url: str, batch: list[list[int]], folder: str, steps: int, wait: float, new_tokens: int, cpu: bool
) -> list:
    """Records `steps` steps, `wait` seconds after sending the prompts. Returns the answers."""
    decoding = asyncio.create_task(decode(url, SGLang, batch, new_tokens))
    await asyncio.sleep(wait)
    what = {"output_dir": folder, "num_steps": steps, "activities": ["GPU", "CPU"][: 1 + cpu]}
    await asyncio.to_thread(ask, url, "start_profile", what)
    assert not decoding.done(), "all requests were done before the recording was: raise --new-tokens"
    return (await decoding)[1]


async def record_prompts(url: str, batch: list[list[int]], folder: str, cpu: bool) -> None:
    """Records everything from sending the prompts to the last one's first token."""
    await asyncio.to_thread(ask, url, "start_profile", {"output_dir": folder, "activities": ["GPU", "CPU"][: 1 + cpu]})
    await decode(url, SGLang, batch, 1)
    await asyncio.to_thread(ask, url, "stop_profile", {})


def recorded_kernels(folder: str, keep: Path | None = None) -> list[dict]:
    for _ in range(90):  # the trace is written in the background
        time.sleep(1)
        try:
            traces = sorted(Path(folder).rglob("*.json.gz"))
            (trace,) = traces if len(traces) == 1 else [t for t in traces if re.search(r"TP-0\b", t.name)]
            events = json.loads(gzip.decompress(trace.read_bytes()))["traceEvents"]
            break
        except (ValueError, EOFError):  # not there, or not complete
            continue
    if keep:
        keep.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(trace, keep)
    events = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    return sorted(events, key=lambda e: e["ts"])


def target_pass(events: list[dict]) -> float:
    """Milliseconds from the first state kernel of every check to its undoing: nearly all of the target model's pass."""
    total, started = 0.0, None
    for e in events:
        kind = group(e["name"])
        if kind == "state: check guesses" and started is None:
            started = e["ts"]
        elif kind == "state: undo wrong guesses" and started is not None:
            total, started = total + e["ts"] - started, None
    return total / 1e3


def waits(events: list[dict], steps: int) -> list[tuple[float, str, str]]:
    """Milliseconds per step in which nothing runs, by the kernel before and the kernel after, the longest first."""
    total, last = collections.Counter(), events[0]
    for e in events[1:]:
        end = last["ts"] + last["dur"]
        if e["ts"] > end:
            total[last["name"], e["name"]] += (e["ts"] - end) / 1e3 / steps
        if e["ts"] + e["dur"] > end:
            last = e
    return [(ms, *names) for names, ms in total.most_common()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--points", nargs="+", default=["256x128"], help="requests x prompt tokens")
    parser.add_argument("--text", default="gsm8k", help="what the prompts are made of, see scripts/throughput.py")
    parser.add_argument("--steps", type=int, default=32, help="a multiple of every write-back period")
    parser.add_argument("--new-tokens", type=int, default=800)
    parser.add_argument("--prompts", action="store_true", help="record reading the prompts, not generating")
    parser.add_argument("--cpu", action="store_true", help="record the CPU too and keep the trace; slower still")
    parser.add_argument("--keep-trace", action="store_true", help="keep the trace: every kernel with its start time")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    url = f"http://127.0.0.1:{args.port}"
    for point in args.points:
        requests, length = map(int, point.split("x"))
        batch = prompts(requests, length, args.text)
        started, answers = asyncio.run(decode(url, SGLang, batch, 64))  # warm-up
        # All requests are decoding once the last one has its second group of tokens.
        wait = max(answer.events[1][0] for answer in answers) - started + 0.3
        with tempfile.TemporaryDirectory() as folder:
            if args.prompts:
                asyncio.run(record_prompts(url, batch, folder, args.cpu))
            else:
                answers = asyncio.run(record(url, batch, folder, args.steps, wait, args.new_tokens, args.cpu))
            keep = Path(args.out_dir) / "server-profile" / f"{args.label}-{point}.trace.json.gz"
            events = recorded_kernels(folder, keep if args.cpu or args.keep_trace else None)
        name = args.label if len(args.points) == 1 else f"{args.label}-{point}"
        path = Path(args.out_dir) / "server-profile" / f"{name}{'-prompts' if args.prompts else ''}.json"
        if args.prompts:
            report(name, events, 1, None, path, unit="for all prompts")
        else:
            tokens_per_check = text_statistics(answers, args.new_tokens)["tokens_per_check"]
            report(name, events, args.steps, tokens_per_check, path)


def report(
    label: str, events: list[dict], steps: int, tokens_per_check: float | None, path: Path, unit: str = "per step"
) -> None:
    kernels = collections.defaultdict(lambda: [0.0, 0])
    for e in events:
        kernels[e["name"]][0] += e["dur"] / 1e3 / steps
        kernels[e["name"]][1] += 1 / steps
    span = (max(e["ts"] + e["dur"] for e in events) - events[0]["ts"]) / 1e3 / steps
    groups = collections.Counter()
    for name, (ms, _) in kernels.items():
        groups[group(name)] += ms
    groups["GPU waits"] = span - sum(groups.values())
    target = target_pass(events) / steps
    print(f"### {label}: {span:.2f} ms {unit}")
    if target:
        print(f"  target's pass {target:.2f} ms, guessing and the rest {span - target:.2f} ms")
        print(f"  {tokens_per_check:.2f} tokens per check")
    for name, ms in groups.most_common():
        print(f"  {ms:6.2f} ms {ms / span:5.1%}  {name}")
    longest = sorted(kernels.items(), key=lambda item: -item[1][0])
    for name, (ms, count) in longest[:14]:
        print(f"    {ms:6.3f} ms {count:7.1f}x  [{group(name)}] {name[:110]}")
    idle = waits(events, steps)
    print(f"  nothing runs for {sum(ms for ms, *_ in idle):.2f} ms {unit}, most of it between")
    for ms, before, after in idle[:8]:
        print(f"    {ms:6.3f} ms  {before[:70]}  ->  {after[:70]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = {"span": span, "target_pass": target, "tokens_per_check": tokens_per_check, "groups": groups}
    saved["waits"] = idle
    path.write_text(json.dumps(saved | {"kernels": dict(longest)}, indent=1))


if __name__ == "__main__":
    main()
