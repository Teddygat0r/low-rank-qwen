"""Serve a Qwen3.5 model with SGLang and per-request low-rank states.

    python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000
    python -m lowrank_qwen.serve --state adaptive-u16-rebasis-bf16 --model-path Qwen/Qwen3.5-4B
    python -m lowrank_qwen.serve --state adaptive-r16-rebasis-bf16 --model-path Qwen/Qwen3.5-27B

`--state` names the state format (`lowrank_qwen.adaptive.AdaptiveState`). Everything else goes to
`sglang.launch_server` as it is. The default format needs an H100 or H200; the formats of the other two
examples do not.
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

DEFAULT_STATE = "adaptive-u16-rebasis-int8-w8-r16"
WITHOUT_CUDA = "adaptive-u16-rebasis-bf16"
"""Average rank 16 too, but written back at every token, by Triton kernels, which are compiled for the GPU at hand."""

PLUGIN = "lowrank_qwen.sglang_adaptive"

RECORDED_CHATS = 512
"""SGLang records its decode steps in advance (as CUDA graphs) for up to 256 chats at once, unless told otherwise. With
more chats than recorded, ours falls to less than half of its speed."""

SETS_RECORDED_CHATS = (
    "--cuda-graph-max-bs-decode",
    "--cuda-graph-bs-decode",
    "--cuda-graph-config",
    "--disable-cuda-graph",
    "--disable-decode-cuda-graph",
    "--max-running-requests",  # SGLang then records up to this many
    "--speculative-algorithm",  # SGLang then runs at most 48 chats, unless --max-running-requests says otherwise
    "--config",  # a file that may hold any of these; the command line would win over it
)
"""Options of SGLang with which the user, or SGLang itself, chooses how many chats to record for."""


def cuda_kernels(config: AdaptiveState) -> str:
    """Which steps run on the kernels in `sglang_adaptive/cuda/`; the others, and all other formats, run on Triton's."""
    built = config.period in (4, 8) and config.rule == "rebasis" and config.dtype != torch.float32
    return "decode,fold" if built else ""


def chooses_recorded_chats(extra: list[str]) -> bool:
    """Whether the user's options hold one of `SETS_RECORDED_CHATS`, perhaps shortened, which SGLang allows."""
    names = [word.split("=")[0] for word in extra if word.startswith("--") and word != "--"]
    return any(option.startswith(name) for name in names for option in SETS_RECORDED_CHATS)


def server_command(state: str, model: str, extra: list[str]) -> tuple[dict[str, str], list[str]]:
    """The environment variables and the command that serve `model` with states in the format `state`."""
    config = AdaptiveState.parse(state)
    if config is None:
        raise ValueError(f"{state!r} is not a state format, expected a name like {DEFAULT_STATE}")
    if "kimi" in model.lower():  # this plug-in would leave its states as they are and say nothing
        raise ValueError("Kimi Linear needs another plug-in, see docs/kimi-linear.md")
    environment = {
        "SGLANG_EXTERNAL_MODEL_PACKAGE": PLUGIN,
        "LOWRANK_QWEN_ADAPTIVE": state,
        "LOWRANK_QWEN_CUDA": cuda_kernels(config),
    }
    if config.uneven:
        environment["LOWRANK_QWEN_RANKS"] = str(uneven.cost_file(model).resolve())
    flags = ["--disable-radix-cache"]  # prefix caching of recurrent states is not supported
    if config.dtype != torch.float32:  # int8 states are packed into bfloat16 numbers
        flags += ["--mamba-ssm-dtype", "bfloat16"]
    if config.rule == "svd":  # its solver cannot be recorded into a CUDA graph
        flags += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    elif not chooses_recorded_chats(extra):
        flags += ["--cuda-graph-max-bs-decode", str(RECORDED_CHATS)]
    return environment, [sys.executable, "-m", "sglang.launch_server", "--model-path", model, *flags, *extra]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", default=DEFAULT_STATE)
    parser.add_argument("--model-path", default="Qwen/Qwen3.5-4B")
    args, extra = parser.parse_known_args()
    try:
        environment, command = server_command(args.state, args.model_path, extra)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    os.environ.update(environment)
    # SGLang compiles kernels at startup with the `ninja` of this environment.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    if environment["LOWRANK_QWEN_CUDA"]:
        from lowrank_qwen.sglang_adaptive.cuda.launch import check_machine  # reads the environment

        try:
            check_machine()
        except RuntimeError as error:
            parser.error(f"cannot serve {args.state}: {error}. Without these kernels: --state {WITHOUT_CUDA}")
    # SGLang only warns when a plug-in fails to import, and then serves dense states. Fail here instead.
    importlib.import_module(f"{PLUGIN}.gdn_adaptive")
    ranks = environment.get("LOWRANK_QWEN_RANKS")
    print(f"State format: {args.state}" + (f", ranks from {ranks}" if ranks else ""), flush=True)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
