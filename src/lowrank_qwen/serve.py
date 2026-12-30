"""Serve Qwen3.5, Qwen4, Kimi K3 and K3.1, Kimi Linear or GLM-5.3-Flash with SGLang and per-request low-rank states.

    python -m lowrank_qwen.serve --model-path Qwen/Qwen3.5-4B --port 30000
    python -m lowrank_qwen.serve --model-path my-org/my-qwen3.5 --ranks my-ranks.pt
    python -m lowrank_qwen.serve --model-path zai-org/GLM-5.3-Flash --tp-size 4
    python -m lowrank_qwen.serve --state adaptive-u16-bf16 --model-path Qwen/Qwen3.5-4B
    python -m lowrank_qwen.serve --state adaptive-r16-bf16 --model-path Qwen/Qwen3.5-27B

`--state` names the state format (`lowrank_qwen.adaptive.AdaptiveState`). `--ranks` is a file that
`lowrank_qwen.calibrate` wrote; Qwen3.5-4B, 9B and 27B, Qwen4-35B-A3B and GLM-5.3-Flash come with
theirs. Everything else goes to `sglang.launch_server` as it is. The default format needs an H100 or H200; the formats of the last two
examples do not. With speculative decoding (`--speculative-algorithm NEXTN`) the default is another one, `WITH_GUESSING`.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download

from lowrank_qwen import layerwise, uneven
from lowrank_qwen.adaptive import AdaptiveState

DEFAULT_STATE = "adaptive-u16-int8-w8-r16"
WITH_GUESSING = "adaptive-u16-int8-w12-r16"
"""The default if the server guesses tokens ahead (MTP) and checks 4 at a time. Every write-back costs accuracy: a buffer of
12 rows is written back every third check, after about 9 accepted tokens, one of 8 rows every second, after about 6."""
WITHOUT_CUDA = "adaptive-u16-bf16"
"""Average rank 16 too, but written back at every token, by Triton kernels, which are compiled for the GPU at hand."""

KDA_STATE = "adaptive-u16-bf16-w8-r16"
"""The default for models with Kimi Delta Attention. `DEFAULT_STATE` works for them too, in two thirds of the memory and as
fast, and is level with dense states on HMMT for GLM, but 1.9 ± 2.4 points behind this one."""

PLUGIN, KDA_PLUGIN = "lowrank_qwen.sglang_adaptive", "lowrank_qwen.sglang_kda"
MODULES = {PLUGIN: "gdn_adaptive", KDA_PLUGIN: "plugin"}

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
)
"""Options of SGLang with which the user, or SGLang itself, chooses how many chats to record for."""

SETS_PROMPT_KERNEL = (
    "--linear-attn-prefill-backend",
    "--linear-attn-backend",
    "--enable-dynamic-chunking",
    "--enable-deterministic-inference",
)
"""Options with which the user chooses the kernel for prompts, or for which SGLang does not trust FlashInfer's."""
FLASHINFER_TOKENS = 32768
"""SGLang trusts it with at most this many prompt tokens per step (`--chunked-prefill-size`; on these GPUs 8192 if not
given, and -1 for no limit)."""


def cuda_kernels(config: AdaptiveState, guessing: bool) -> str:
    """Which steps run on the kernels in `sglang_adaptive/cuda/`; the others, and all other formats, run on Triton's."""
    if config.rule != "weakest" or config.dtype == torch.float32:
        return ""
    if config.period == 12:  # only the kernel that checks guesses can read 12 rows
        return "decode" if guessing else ""
    return "decode,fold" if config.period in (4, 8) else ""


def is_qwen4(model: str) -> bool:
    try:
        return layerwise.read_config(model).get("model_type") == "qwen4_moe"
    except (OSError, ValueError):
        return "qwen4" in model.lower()


def qwen4_flags(model: str, options: Options) -> list[str]:
    """What Qwen4 needs besides our states, as in all our tests: the plain tokenizer that lies next to its own one. Its own
    one, and what reads its images, are Python code in the model's repository, which runs only if the user allows it."""
    flags = []
    if options.get("--tokenizer-path") is None and options.get("--trust-remote-code") is None:
        folder = Path(model)
        if not folder.is_dir():
            folder = Path(snapshot_download(model, allow_patterns=["tokenizer-compat/*"]))
        flags += ["--tokenizer-path", str(folder / "tokenizer-compat")]
        if options.get("--disable-multimodal") is None:
            flags += ["--disable-multimodal"]
        print("Qwen4 with its plain tokenizer, for text only. For images add --trust-remote-code (not tested).", flush=True)
    if options.get("--qsa-indexer-dtype") is None:
        flags += ["--qsa-indexer-dtype", "fp8_e4m3"]
    if options.get("--weight-loader-disable-mmap") is None:  # its 256 experts take 7 minutes to load otherwise
        flags += ["--weight-loader-disable-mmap"]
    if options.get("--mem-fraction-static") is None:  # with the 0.9 that SGLang chooses, an H200 is full before it is ready
        flags += ["--mem-fraction-static", "0.85"]
    return flags


def has_kda(model: str) -> bool:
    """Whether the states of `model` are those of Kimi Delta Attention. If its configuration cannot be read, the name decides."""
    try:
        return layerwise.read_config(model).get("model_type") in layerwise.KDA_MODELS
    except (OSError, ValueError):  # no such model, or no network; SGLang will say what is wrong
        return any(name in model.lower() for name in ("kimi-k3", "kimi-linear", "glm-5.3-flash"))


class Options:
    """The user's options for SGLang, with their first values. Those in a `--config` file count too."""

    def __init__(self, words: list[str]):
        self.given, name = {}, None
        for word in words:
            if word.startswith("--"):
                name, _, value = word.partition("=")
                self.given[name] = value
            elif name and not self.given[name]:
                self.given[name] = word
        if "--config" in self.given:
            import yaml  # comes with SGLang

            settings = yaml.safe_load(Path(self.given["--config"]).read_text())
            if isinstance(settings, dict):  # SGLang says what is wrong with other files
                in_file = {f"--{key.replace('_', '-')}": str(value) for key, value in settings.items()}
                self.given = in_file | self.given

    def get(self, option: str) -> str | None:
        """Its value, or None. SGLang also takes shortened names."""
        return next((value for name, value in self.given.items() if option.startswith(name)), None)


def server_command(
    state: str | None, model: str, extra: list[str], ranks: Path | None = None
) -> tuple[dict[str, str], list[str]]:
    """The environment variables and the command that serve `model` with states in the format `state`, or the default.

    `ranks` is the file with the measured costs for uneven ranks; by default the one `uneven.cost_file` finds.
    """
    options = Options(extra)
    guessing = options.get("--speculative-algorithm") is not None
    kda = has_kda(model)
    if state is None and kda:
        state = KDA_STATE
    elif state is None:
        # SGLang checks 4 tokens if nothing else is asked for. With 2, the kernel cannot read 12 rows.
        four = options.get("--speculative-num-draft-tokens") in (None, "4")
        state = WITH_GUESSING if guessing and four else DEFAULT_STATE
    config = AdaptiveState.parse(state)
    if config is None:
        raise ValueError(f"{state!r} is not a state format, expected a name like {DEFAULT_STATE}")
    periods = (8,) if config.dtype == torch.int8 else (4, 8)
    if kda and (config.rule != "weakest" or config.period not in periods):
        raise ValueError(f"{state} is not built for this kind of model, use {KDA_STATE}")
    if kda and guessing:
        raise ValueError("guessing ahead (speculative decoding) is not built for this kind of model")
    environment = {
        "SGLANG_EXTERNAL_MODEL_PACKAGE": KDA_PLUGIN if kda else PLUGIN,
        "LOWRANK_QWEN_ADAPTIVE": state,
        "LOWRANK_QWEN_CUDA": cuda_kernels(config, guessing),
        # On several H100 or H200, SGLang 1.0.1 compiles a kernel that uses `assert` without including it.
        "NVCC_APPEND_FLAGS": f"{os.environ.get('NVCC_APPEND_FLAGS', '')} -include cassert".strip(),
    }
    if ranks and not config.uneven:
        raise ValueError(f"{state} gives every state the same rank, so it takes no file with ranks")
    if ranks and not ranks.is_file():
        raise FileNotFoundError(f"no file {ranks}")
    if config.uneven:
        environment["LOWRANK_QWEN_RANKS"] = str((ranks or uneven.cost_file(model)).resolve())
    flags = ["--disable-radix-cache"]  # prefix caching of recurrent states is not supported
    if config.dtype != torch.float32:  # int8 states are packed into bfloat16 numbers
        flags += ["--mamba-ssm-dtype", "bfloat16"]
    if is_qwen4(model):
        flags += qwen4_flags(model, options)
    if config.rule == "svd":  # its solver cannot be recorded into a CUDA graph
        flags += ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
    trusted = 1 <= int(options.get("--chunked-prefill-size") or 8192) <= FLASHINFER_TOKENS
    if (
        environment["LOWRANK_QWEN_CUDA"]
        and not kda
        and trusted
        and all(options.get(o) is None for o in SETS_PROMPT_KERNEL)
    ):
        # These need an H100 or H200 anyway. SGLang chooses this kernel there by itself, but only for float32 states. It
        # does not know that ours are float32 while a prompt is read.
        flags += ["--linear-attn-prefill-backend", "flashinfer"]
    if config.rule != "svd" and all(options.get(option) is None for option in SETS_RECORDED_CHATS):
        flags += ["--cuda-graph-max-bs-decode", str(RECORDED_CHATS)]
    return environment, [sys.executable, "-m", "sglang.launch_server", "--model-path", model, *flags, *extra]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--state", help=f"default: {DEFAULT_STATE}, or {WITH_GUESSING} with speculative decoding")
    parser.add_argument("--model-path", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--ranks", type=Path, help="file written by lowrank_qwen.calibrate")
    args, extra = parser.parse_known_args()
    try:
        environment, command = server_command(args.state, args.model_path, extra, args.ranks)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    os.environ.update(environment)
    state = environment["LOWRANK_QWEN_ADAPTIVE"]
    # SGLang compiles kernels at startup with the `ninja` of this environment.
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"
    if environment["LOWRANK_QWEN_CUDA"]:
        from lowrank_qwen.sglang_adaptive.cuda.launch import check_machine  # reads the environment

        try:
            check_machine()
        except RuntimeError as error:
            if environment["SGLANG_EXTERNAL_MODEL_PACKAGE"] != KDA_PLUGIN:
                parser.error(f"cannot serve {state}: {error}. Without these kernels: --state {WITHOUT_CUDA}")
            elif AdaptiveState.parse(state).dtype == torch.int8:
                parser.error(f"cannot serve {state}: {error}. Without these kernels: --state {KDA_STATE}")
            else:
                print(f"Triton kernels instead of the faster ones in CUDA: {error}", flush=True)
                os.environ["LOWRANK_QWEN_CUDA"] = ""
    # SGLang only warns when a plug-in fails to import, and then serves dense states. Fail here instead.
    plugin = environment["SGLANG_EXTERNAL_MODEL_PACKAGE"]
    importlib.import_module(f"{plugin}.{MODULES[plugin]}")
    ranks = environment.get("LOWRANK_QWEN_RANKS")
    print(f"State format: {state}" + (f", ranks from {ranks}" if ranks else ""), flush=True)
    os.execv(command[0], command)


if __name__ == "__main__":
    main()
