"""How far does Kimi Linear drift from its dense states with the kernels that the server runs? (needs one GPU)

    sbatch -p background --time=00:15:00 slurm/python.sbatch scripts/kda_fidelity.py \\
        adaptive-r128-rebasis-w8 adaptive-u16-rebasis-bf16-w8-r16 adaptive-r16-rebasis-bf16-w8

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

from lowrank_qwen import kda_reference, uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.data import text_sequences
from lowrank_qwen.sglang_kda.store import KdaStore, layout


def layout_of(name: str, model) -> tuple[AdaptiveState, torch.Tensor, list[torch.Tensor] | None]:
    name, _, by = name.partition("@")
    config, kda_layers = AdaptiveState.parse(name), kda_reference.kda_layers(model)
    shape, path = (len(kda_layers), kda_layers[0].num_heads), str(uneven.cost_file(kda_reference.MODEL_NAME))
    if by == "energy":
        cost = torch.load(path, weights_only=True)["costs"]["energy"]
        return config, uneven.allocate(cost, config.rank, uneven.ranks_for(config.period, config.rank_16)).view(shape), None
    assert by in ("", "weighted"), by
    return config, *layout(config, path, by == "weighted", *shape)


def through_store(config: AdaptiveState, columns: torch.Tensor, weights) -> kda_reference.Rule:
    """Every layer in a `KdaStore` of its own, one token at a time, from an empty state."""

    def rule(layer, query, key, value, log_decay, beta):
        heads, tokens, dim = key.shape
        rows = -(-int(columns[layer].sum()) // uneven.DENSE) * uneven.DENSE  # of this layer, not of the average one
        pool = torch.zeros(1, 1, rows + heads * config.period, 2 * dim, dtype=config.dtype, device=key.device)
        of_layer = weights and [x[layer][None] for x in weights]
        store = KdaStore(pool, heads, dim, dim, columns[layer][None], config.period, weights=of_layer)
        slots = torch.zeros(1, dtype=torch.int32, device=key.device)
        # The kernel takes raw gates, here with `A_log` and `dt_bias` zero: undo the softplus and the sigmoid.
        gates = (-log_decay.double()).expm1().clamp_min(1e-30).log().where(log_decay > -20, -log_decay.double())
        mixed = torch.cat([x.transpose(0, 1).flatten(1) for x in (query * dim**0.5, key, value)], dim=1)
        a, b = gates.float().transpose(0, 1).flatten(1), beta.double().logit().float().transpose(0, 1)
        zeros, output = torch.zeros(heads * dim, device=key.device), torch.empty(tokens, 1, heads, dim, device=key.device)
        for t in range(tokens):
            now = slice(t, t + 1)
            store.before_decode()
            store.decode(0, mixed[now].contiguous(), a[now].contiguous(), b[now].contiguous(), zeros[:heads], zeros, slots, output[t])
            store.after_decode(slots)
        return output[:, 0].transpose(0, 1)

    return rule


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configurations", nargs="+")
    parser.add_argument("--count", type=int, default=6, help="texts of each kind")
    parser.add_argument("--length", type=int, default=1024)
    args = parser.parse_args()

    model, tokenizer = kda_reference.load_model()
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
        if name.startswith("transformers"):
            rule = None
        elif name.startswith("exact:"):
            config, columns, weights = layout_of(name.removeprefix("exact:"), model)
            rule = kda_reference.cut_every(config.period, columns, weights)
        else:
            rule = through_store(*layout_of(name, model))
        line = []
        for kind, some in texts.items():
            drifts = []
            for tokens, expected in zip(some, reference[kind], strict=True):
                expected = expected.cuda()
                drifts.append((expected.exp() * (expected - log_p(rule, tokens))).sum(-1).mean())
            drifts = torch.stack(drifts)
            line.append(f"{kind} {drifts.mean():.4f} ± {drifts.std() / len(drifts) ** 0.5:.4f}")
        print(f"{name:42s} KL {'   '.join(line)}   ({time.time() - started:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
