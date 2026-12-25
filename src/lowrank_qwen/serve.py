"""Serve a Qwen3.5 model with SGLang and per-request low-rank states.

    python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000
    python -m lowrank_qwen.serve --model-path my-org/my-qwen3.5 --ranks my-ranks.pt
    python -m lowrank_qwen.serve --state adaptive-r16-rebasis-bf16 --model-path Qwen/Qwen3.5-27B

`--state` names the state format (`lowrank_qwen.adaptive.AdaptiveState`). `--ranks` is a file that
`lowrank_qwen.calibrate` wrote; Qwen3.5-4B and 9B come with theirs. Everything else goes to
`sglang.launch_server` as it is.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

import torch

from lowrank_qwen import uneven
from lowrank_qwen.adaptive import AdaptiveState

DEFAULT_STATE = "adaptive-u16-rebasis-bf16"
PLUGIN = "lowrank_qwen.sglang_adaptive"


def server_command(
    state: str, model: str, extra: list[str], ranks: Path | None = None
) -> tuple[dict[str, str], list[str]]:
    """The environment variables and the command that serve `model` with states in the format `state`.

    `ranks` is the file with the measured costs for uneven ranks; by default the one `uneven.cost_file` finds.
    """
    config = AdaptiveState.parse(state)
    if config is None:
        raise ValueError(f"{state!r} is not a state format, expected a name like {DEFAULT_STATE}")
    environment = {"SGLANG_EXTERNAL_MODEL_PACKAGE": PLUGIN, "LOWRANK_QWEN_ADAPTIVE": state}
    if ranks and not config.uneven:
        raise ValueError(f"{state} gives every state the same rank, so it takes no file with ranks")
    if ranks and not ranks.is_file():
        raise FileNotFoundError(f"no file {ranks}")
    if config.uneven:
        environment["LOWRANK_QWEN_RANKS"] = str((ranks or uneven.cost_file(model)).resolve())
    flags = ["--disable-radix-cache"]  # prefix caching of recurrent states is not supported
    if config.dtype == torch.bfloat16:
        flags += ["--mamba-ssm-dtype", "bfloat16"]
    if config.rule == "svd":  # its solver cannot be recorded into a CUDA graph
        flags += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    return environment, [sys.executable, "-m", "sglang.launch_server", "--model-path", model, *flags, *extra]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default=DEFAULT_STATE)
    parser.add_argument("--model-path", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--ranks", type=Path, help="file written by lowrank_qwen.calibrate")
    args, extra = parser.parse_known_args()
    try:
        environment, command = server_command(args.state, args.model_path, extra, args.ranks)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    os.environ.update(environment)
    # SGLang compiles kernels at startup with the `ninja` of this environment.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    # SGLang only warns when a plug-in fails to import, and then serves dense states. Fail here instead.
    importlib.import_module(f"{PLUGIN}.gdn_adaptive")
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
