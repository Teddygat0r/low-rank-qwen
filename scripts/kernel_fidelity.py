"""How far does the model drift from full-size states with the kernels that the server runs? (needs one GPU)

    sbatch -p background --time=00:05:00 slurm/python.sbatch scripts/kernel_fidelity.py \\
        adaptive-u12-rebasis-int8-w8 adaptive-u12-rebasis-int8-w8-r16@decode,fold

`scripts/fidelity.py` asks the same of the PyTorch reference, which has no int8 and takes minutes per
configuration. Here the PyTorch model reads whole texts, and its recurrent states go through the server's
stores token by token, one store per layer. `full-<bf16 or int8>-w<period>` keeps every state at full size
in that format: what rounding costs alone. The kernels are those in Triton, and behind an `@` stands which ones to take
from `sglang_adaptive.cuda` instead. Reported is the mean KL divergence of the next-token distribution from the
stock model's, with its standard error over the texts, and the same paired against the first configuration.

`--transcripts FILE` reads what a model answered in a benchmark (a result of `scripts/bench.py`), the text where long
reasoning goes wrong, and `--parts N` shows whether the error grows along the text:

    ... scripts/kernel_fidelity.py --transcripts results/compare/Qwen3.5-4B/hmmt/dense.json --length 32768 --parts 4 ...
"""

import argparse
import json
import os
import re
import time

import torch

os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")  # the plug-in insists on a configuration

from lowrank_qwen import uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.data import BENCHMARKS, text_sequences
from lowrank_qwen.hf_reference import linear_attention_layers, load_model, set_state_basis
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore
from lowrank_qwen.sglang_adaptive.gdn_adaptive import UnevenStore
from lowrank_qwen.sglang_states import StateStore

SLICE = 128  # positions whose next-token distributions are held at once


def transcripts(tokenizer, path: str, count: int, length: int) -> torch.Tensor:
    """`[count, length]` tokens of prompt and answer, one answer per problem, of those that are long enough."""
    benchmark = os.path.basename(os.path.dirname(path))
    prompts = {problem.id: problem.prompt for problem in BENCHMARKS[benchmark](10**6).problems}
    found = {}
    with open(path) as file:
        for answer in json.load(file)["problems"]:
            problem = answer["id"].split("/")[0]
            if problem in found or answer["prompt_tokens"] + answer["completion_tokens"] < length + 64:
                continue
            chat = [{"role": "user", "content": prompts[answer["id"]]}]
            text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            ids = tokenizer(text + answer["response"], add_special_tokens=False).input_ids
            if len(ids) >= length:
                found[problem] = ids[:length]
            if len(found) == count:
                return torch.tensor(list(found.values()))
    raise ValueError(f"only {len(found)} problems in {path} have an answer of {length} tokens")


def parse(name: str) -> tuple[AdaptiveState, bool]:
    """The configuration, and whether all its states have full size."""
    if match := re.fullmatch(r"full-(bf16|int8)-w(\d+)", name):
        return AdaptiveState.parse(f"adaptive-u64-rebasis-{match[1]}-w{match[2]}"), True
    return AdaptiveState.parse(name), False


def make_store(columns: torch.Tensor, config: AdaptiveState, requests: int, key_heads: int, dim: int) -> StateStore:
    """A store for the states of one layer, `columns` `[heads]`."""
    heads, int8 = len(columns), config.dtype == torch.int8
    stored = -(-int(columns.sum()) // uneven.DENSE) * uneven.DENSE
    rows, row = stored + heads * config.period * (config.period > 1) + heads * int8, INT8_ROW if int8 else 2 * dim
    pool = torch.zeros(1, requests, rows * row, dtype=torch.bfloat16 if int8 else config.dtype, device="cuda")
    if config.period == 1:
        return UnevenStore(pool, key_heads, dim, dim, columns[None])
    return DelayedStore(pool, key_heads, dim, dim, columns[None], config.period, config.rule, int8)


def use_store(layer, columns: torch.Tensor, config: AdaptiveState, change=None) -> list:
    """Make the PyTorch `layer` keep its states in a store, which `change` may modify. Returns the hooks to remove."""
    seen = {}
    hooks = [
        module.register_forward_hook(lambda _, inputs, output, name=name: seen.update({name: output}))
        for name, module in (("a", layer.in_proj_a), ("b", layer.in_proj_b))
    ]

    def rule(query, key, value, **_):
        requests, length, heads, dim = value.shape
        each = heads // layer.num_k_heads
        store = make_store(columns, config, requests, layer.num_k_heads, dim)
        if change is not None:
            change(store)
        slots = torch.arange(requests, dtype=torch.int32, device="cuda")
        store.compress(slice(0, 1), slots, torch.zeros(1, requests, heads, dim, dim, device="cuda"))
        mixed = torch.cat([x.flatten(2) for x in (query[:, :, ::each], key[:, :, ::each], value)], dim=-1).bfloat16()
        A_log, dt_bias = layer.A_log.float(), layer.dt_bias.float()
        output = torch.empty(length, requests, heads, dim, dtype=torch.bfloat16, device="cuda")
        a, b = (seen.pop(name).bfloat16().transpose(0, 1).contiguous() for name in ("a", "b"))
        mixed = mixed.transpose(0, 1).contiguous()
        for t in range(length):
            store.before_decode()
            store.decode(0, mixed[t], a[t], b[t], A_log, dt_bias, slots, output[t])
            store.after_decode(slots)
        return output.transpose(0, 1), None

    layer.chunk_gated_delta_rule = rule
    return hooks


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configurations", nargs="+")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--sources", default="longchat")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--length", type=int, default=2048)
    parser.add_argument("--transcripts", help="take the texts from this result of scripts/bench.py")
    parser.add_argument("--parts", type=int, default=1, help="also report the KL divergence per N-th of the text")
    parser.add_argument("--save", help="folder for a file per configuration with the KL divergence [texts, parts]")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    if args.transcripts:
        tokens = transcripts(tokenizer, args.transcripts, args.count, args.length).cuda()
    else:
        tokens = text_sequences(tokenizer, args.sources, args.count, args.length, seed=1, split="test").cuda()
    layers = list(linear_attention_layers(model).values())
    costs = uneven.cost_file(args.model)
    dense = torch.cat([model.model(part, use_cache=False).last_hidden_state[:, :-1] for part in tokens.split(4)])
    print(f"{args.model}: {args.count} texts of {args.length} tokens, {args.transcripts or args.sources}", flush=True)
    first = None
    for name in args.configurations:
        torch.manual_seed(0)
        started = time.time()
        config, full = parse(name.split("@")[0])
        cuda.ENABLED = frozenset(name.split("@")[1].split(",")) if "@" in name else frozenset()
        shape = len(layers), layers[0].num_v_heads
        if full:
            columns = torch.full(shape, uneven.DENSE)
        else:
            columns = uneven.load_columns(costs, config.rank, *shape, config.period, config.rank_16)
        hooks = [hook for layer, mine in zip(layers, columns) for hook in use_store(layer, mine, config)]
        hidden = model.model(tokens, use_cache=False).last_hidden_state[:, :-1]
        for hook in hooks:
            hook.remove()
        set_state_basis(model, None)
        kl = []
        for ours, exact in zip(hidden.split(SLICE, dim=1), dense.split(SLICE, dim=1), strict=True):
            ours, exact = (model.lm_head(x).float().log_softmax(-1) for x in (ours, exact))
            kl.append((exact.exp() * (exact - ours)).sum(-1).double().cpu())
        kl = torch.cat(kl, dim=1)  # [texts, positions]
        by_part = torch.stack([part.mean(1) for part in kl.chunk(args.parts, dim=1)], dim=1)
        parts = " ".join(f"{part:.5f}" for part in by_part.mean(0))
        if args.save:
            os.makedirs(args.save, exist_ok=True)
            torch.save(by_part, os.path.join(args.save, f"{name}.pt"))
        kl = kl.mean(1)
        first = kl if first is None else first

        def with_error(x):
            return f"{x.mean():.5f} +- {x.std() / len(x) ** 0.5:.5f}"

        sizes = {size: int((columns == size).sum()) for size in columns.unique().tolist()}
        print(
            f"{name:40} KL {with_error(kl)} | against the first {with_error(kl - first)}, ratio "
            f"{(kl / first).log().mean().exp():.3f} | by part {parts} | states by size {sizes} | "
            f"{time.time() - started:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
