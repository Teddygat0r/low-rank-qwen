"""How far do models with KDA states drift from their dense states with the kernels that the server runs? (needs one GPU)

    sbatch --time=00:15:00 slurm/python.sbatch scripts/kda_fidelity.py \\
        adaptive-r128-w8 adaptive-u16-bf16-w8-r16 adaptive-r16-bf16-w8
    sbatch --time=00:30:00 slurm/python.sbatch scripts/kda_fidelity.py \\
        --model-path moonshotai/Kimi-K3 --trust-remote-code --ranks k3.pt adaptive-u16-bf16-w8-r16

int8 (`adaptive-u16-int8-w8-r16`) needs LOWRANK_QWEN_CUDA=decode,fold; without it bf16 runs in Triton.

Without `--model-path` it is Kimi Linear, whole on the GPU. Any other model is read one layer at a time
(`lowrank_qwen.layerwise`), and only as many layers as `lowrank_qwen.calibrate` measured for `--ranks`.

The counterpart of `scripts/kernel_fidelity.py`. transformers reads whole texts, and the recurrent states go token by
token through `sglang_kda.store.KdaStore`, one store per layer: the states are low-rank from the first token on, which is
harsher than serving, where the prompt is read with dense states. Reported is the mean KL divergence of the next-token
distribution from the dense model's, with its standard error over the texts, on held-out chats and worked GSM8K answers.

`exact:<configuration>` cuts back the dense states to the best approximation of the same ranks instead, in float64: what the
ranks cost without the kernels' rounding. `<configuration>@weighted` cuts with the weights of `scripts/state_costs.py`, and
`<configuration>@energy` takes the uneven ranks from the energy of the states instead of the measured effect on the output.
"""

import argparse
import time

import torch

from lowrank_qwen import kda_reference, layerwise, uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.data import text_sequences
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW
from lowrank_qwen.sglang_kda.store import KdaStore, layout


def layout_of(
    name: str, shape: tuple[int, int], path: str
) -> tuple[AdaptiveState, torch.Tensor, list[torch.Tensor] | None]:
    """The ranks `[layers, heads]` = `shape` of a configuration, from the costs in the file `path`."""
    name, _, by = name.partition("@")
    config = AdaptiveState.parse(name)
    if by == "energy":
        cost = torch.load(path, weights_only=True)["costs"]["energy"]
        return (
            config,
            uneven.allocate(cost, config.rank, uneven.ranks_for(config.period, config.rank_16)).view(shape),
            None,
        )
    assert by in ("", "weighted"), by
    return config, *layout(config, path, by == "weighted", *shape)


def through_store(config: AdaptiveState, columns: torch.Tensor, weights) -> kda_reference.Rule:
    """Every layer in a `KdaStore` of its own, one token at a time, from an empty state."""

    def rule(layer, query, key, value, log_decay, beta):
        heads, tokens, dim = key.shape
        rows = -(-int(columns[layer].sum()) // uneven.DENSE) * uneven.DENSE  # of this layer, not of the average one
        int8 = config.dtype == torch.int8
        rows = KdaStore.rows_of_slot(columns[layer][None], rows, config.period, int8)
        shape, dtype = (1, 1, rows, INT8_ROW if int8 else 2 * dim), torch.bfloat16 if int8 else config.dtype
        pool = torch.zeros(shape, dtype=dtype, device=key.device)
        of_layer = weights and [x[layer][None] for x in weights]
        store = KdaStore(pool, heads, dim, dim, columns[layer][None], config.period, weights=of_layer, int8=int8)
        slots = torch.zeros(1, dtype=torch.int32, device=key.device)
        # The kernel takes raw gates, here with `A_log` and `dt_bias` zero: undo the softplus and the sigmoid.
        gates = (-log_decay.double()).expm1().clamp_min(1e-30).log().where(log_decay > -20, -log_decay.double())
        mixed = torch.cat([x.transpose(0, 1).flatten(1) for x in (query * dim**0.5, key, value)], dim=1)
        a, b = gates.float().transpose(0, 1).flatten(1), beta.double().logit().float().transpose(0, 1)
        zeros, bias = torch.zeros(heads * dim, device=key.device), torch.zeros(tokens, heads * dim, device=key.device)
        if "decode" in cuda.ENABLED:
            # These kernels take bfloat16, as in the server, but `dt_bias` in float32, so the gates go there.
            mixed, a, bias, b = mixed.bfloat16(), torch.zeros_like(a).bfloat16(), a, b.bfloat16()
        output = torch.empty(tokens, 1, heads, dim, dtype=mixed.dtype, device=key.device)
        for t in range(tokens):
            now = slice(t, t + 1)
            store.before_decode()
            store.decode(
                0,
                mixed[now].contiguous(),
                a[now].contiguous(),
                b[now].contiguous(),
                zeros[:heads],
                bias[t],
                slots,
                output[t],
            )
            store.after_decode(slots)
        return output[:, 0].transpose(0, 1).to(value.dtype)

    return rule


def rule_of(name: str, *model) -> kda_reference.Rule:
    config, columns, weights = layout_of(name.removeprefix("exact:"), *model)
    exact = name.startswith("exact:")
    return (
        kda_reference.cut_every(config.period, columns, weights) if exact else through_store(config, columns, weights)
    )


def report(name: str, drifts: dict[str, torch.Tensor], started: float) -> None:
    line = [f"{kind} {x.mean():.4f} ± {x.std() / len(x) ** 0.5:.4f}" for kind, x in drifts.items()]
    print(f"{name:42s} KL {'   '.join(line)}   ({time.time() - started:.0f} s)", flush=True)


def by_layers(args) -> None:
    model = layerwise.open_model(args.model_path, torch.load(args.ranks, weights_only=True)["layers"])
    tokenizer, started, shape = (
        layerwise.load_tokenizer(args.model_path, args.trust_remote_code),
        time.time(),
        (len(model.kda_layers), model.heads),
    )
    print(f"{args.model_path}: {model.layers} layers, {shape[0]} with KDA states, {shape[1]} heads", flush=True)
    texts = [
        t
        for source in ("longchat", "gsm8k")
        for t in text_sequences(tokenizer, source, args.count, args.length, 1, "test")
    ]
    rules = {name: rule_of(name, shape, args.ranks) for name in args.configurations}
    for name, drift in layerwise.drift(model, texts, rules).items():
        report(name, dict(zip(("chats", "gsm8k"), drift.chunk(2), strict=True)), started)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configurations", nargs="+")
    parser.add_argument("--count", type=int, default=6, help="texts of each kind")
    parser.add_argument("--length", type=int, default=1024)
    parser.add_argument("--model-path", help="read this model one layer at a time")
    parser.add_argument("--trust-remote-code", action="store_true", help="for --model-path: run Kimi's own tokenizer")
    parser.add_argument("--ranks", help="for --model-path: the file that lowrank_qwen.calibrate wrote")
    args = parser.parse_args()
    if args.model_path:
        return by_layers(args)

    model, tokenizer = kda_reference.load_model()
    kda_layers = kda_reference.kda_layers(model)
    of_model = (len(kda_layers), kda_layers[0].num_heads), str(uneven.cost_file(kda_reference.MODEL_NAME))
    texts = {
        kind: text_sequences(tokenizer, source, args.count, args.length, seed=1, split="test").cuda()
        for kind, source in (("chats", "longchat"), ("gsm8k", "gsm8k"))
    }

    def log_p(rule, tokens):
        kda_reference.set_rule(model, rule)
        return model(tokens[None], use_cache=False).logits[0].float().log_softmax(-1)

    reference = {kind: [log_p(kda_reference.dense, tokens).cpu() for tokens in some] for kind, some in texts.items()}
    for name in ["transformers' own kernel", *args.configurations]:
        started = time.time()
        rule = None if name.startswith("transformers") else rule_of(name, *of_model)
        found = {}
        for kind, some in texts.items():
            drifts = []
            for tokens, expected in zip(some, reference[kind], strict=True):
                expected = expected.cuda()
                drifts.append((expected.exp() * (expected - log_p(rule, tokens))).sum(-1).mean())
            found[kind] = torch.stack(drifts)
        report(name, found, started)


if __name__ == "__main__":
    main()
