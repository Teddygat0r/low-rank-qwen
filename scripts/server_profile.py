"""Where the GPU time of a decode step goes in a running SGLang server, by kernel.

    python scripts/server_profile.py --port 30000 --label dense-bf16

Decodes `--batch-size` requests at once and has the server record `--steps` steps in the middle (every kernel, also
those inside CUDA graphs). Prints milliseconds per step by group and the longest kernels, and saves both to
`<out-dir>/server-profile/<label>.json`. Recording slows the server down a little, so only compare shares and kernels.
"""

import argparse
import asyncio
import collections
import gzip
import json
import os
import re
import tempfile
import time
import urllib.request
from pathlib import Path

from throughput import PROMPT_TOKENS, SGLang, decode, prompts

GROUPS = [  # the first match counts
    (
        "state: write back",
        r"^(low_rank|dense)_(bf16|int8)$|_fold_kernel|_fold_dense|_rebase_|_small_svd|_local_svd|flush|replay.*(write|commit|fold|materiali)",
    ),
    (
        "state: read and append",
        r"^decode$|_append|gated_delta|gdn|step_kernel|rebasis|kstep|replayssm|uneven|_low_rank",
    ),
    # In Qwen4's sparse attention (QSA) an indexer first scores all earlier tokens (`mqa`) and picks some (top-k).
    ("attention: choosing tokens", r"qsa|mqa|top_?k|indexer"),
    ("attention", r"flash|attn|attention|sdpa|scaled_dot|kv_?cache|sparse_gqa"),
    ("copies", r"^Memcpy|^Memset|copy|fill"),
]


def group(name: str) -> str:
    return next((label for label, pattern in GROUPS if re.search(pattern, name, re.IGNORECASE)), "other")


async def record(url: str, batch: list[list[int]], folder: str, steps: int, wait: float) -> None:
    decoding = asyncio.create_task(decode(url, SGLang, batch, 800))
    await asyncio.sleep(wait)
    body = json.dumps({"output_dir": folder, "num_steps": steps, "activities": ["GPU"]}).encode()
    request = urllib.request.Request(
        f"{url}/start_profile",
        body,
        {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['SGLANG_ADMIN_API_KEY']}"},
    )
    await asyncio.to_thread(lambda: urllib.request.urlopen(request).read())
    await decoding


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--steps", type=int, default=32, help="a multiple of every write-back period")
    parser.add_argument("--context", type=int, default=PROMPT_TOKENS, help="prompt length in tokens")
    parser.add_argument("--wait", type=float, help="seconds until all prompts are done; measured if not given")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    url, batch = f"http://127.0.0.1:{args.port}", prompts(args.batch_size, args.context)
    asyncio.run(decode(url, SGLang, batch, 64))  # warm-up
    if args.wait is None:
        started, answers = asyncio.run(decode(url, SGLang, batch, 64))
        args.wait = max(answer.events[0][0] for answer in answers) - started + 1.5
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(record(url, batch, folder, args.steps, args.wait))
        for _ in range(60):  # the trace is written in the background
            traces = list(Path(folder).rglob("*.json.gz"))
            if traces:
                break
            time.sleep(1)
        time.sleep(10)  # until it is complete
        events = json.loads(gzip.decompress(traces[0].read_bytes()))["traceEvents"]
    events = [e for e in events if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e]
    kernels = collections.defaultdict(lambda: [0.0, 0])
    for e in events:
        kernels[e["name"]][0] += e["dur"] / 1e3 / args.steps
        kernels[e["name"]][1] += 1 / args.steps
    span = (max(e["ts"] + e["dur"] for e in events) - min(e["ts"] for e in events)) / 1e3 / args.steps
    groups = collections.Counter()
    for name, (ms, _) in kernels.items():
        groups[group(name)] += ms
    groups["GPU waits"] = span - sum(groups.values())
    shape = f"{args.batch_size}x{args.context}"
    print(f"### {args.label}, {shape}: {span:.2f} ms per step")
    for name, ms in groups.most_common():
        print(f"  {ms:6.2f} ms {ms / span:5.1%}  {name}")
    longest = sorted(kernels.items(), key=lambda item: -item[1][0])
    for name, (ms, count) in longest[:14]:
        print(f"    {ms:6.3f} ms {count:7.1f}x  [{group(name)}] {name[:110]}")
    name = args.label if args.context == PROMPT_TOKENS else f"{args.label}-{shape}"
    path = Path(args.out_dir) / "server-profile" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"span": span, "groups": groups, "kernels": dict(longest)}, indent=1))


if __name__ == "__main__":
    main()
