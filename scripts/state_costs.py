"""How low-rank are the recurrent states of a model, and what does every state lose at every rank? (needs one GPU)

    sbatch -p background --time=00:20:00 slurm/python.sbatch scripts/state_costs.py --save  # Kimi Linear
    sbatch -p background --time=00:06:00 slurm/python.sbatch scripts/state_costs.py --model Qwen/Qwen3.5-4B

Runs the dense model on three kinds of text that no benchmark uses: long chats, worked GSM8K answers (from the training
split) and chats of 12,288 tokens. Every `--every` tokens it takes the states of all layers and measures the costs of
`scripts/calibrate_ranks.py`, which works on Qwen3.5 only:

* `energy`: the share of the state's energy outside its strongest directions;
* `readout`: the error that this makes in what the next token reads, relative to the head's output;
* `output` (Kimi Linear, not for the longest texts): the change of the model's next-token distribution that follows, to
  second order;
* `weighted` (likewise): the estimated change over *all* later tokens, if the cut keeps what is read most later on.

For the last one every state gets two sets of weights, one number per coordinate, as in `scripts/cut_lab.py`: how much
the later tokens will read from each key coordinate, after all they forget, and how much each value coordinate moves the model's
output. In KDA the channels of one head forget at very different speeds, so much of a state's energy is
gone before it is read again. Every text counts the same.

`--save` writes costs and weights to `artifacts/ranks/<model>.pt`, where `lowrank_qwen.uneven` finds them. The gates are
summed up as well: how fast channels forget, and how different the channels of one head are.
"""

import argparse
import functools
import time

import torch
from torch.utils.checkpoint import checkpoint

from lowrank_qwen import hf_reference, kda, kda_reference, uneven
from lowrank_qwen.data import text_sequences

# Name, source of the texts, number of texts, tokens per text, whether to measure `output`.
KINDS = [("chats", "longchat", 10, 4096, True), ("gsm8k", "gsm8k", 12, 2048, True), ("long", "longchat", 2, 12288, False)]
RANKS = (4, 8, 16, 32)


def recorder(seen: dict, every: int):
    """A rule that computes dense states and keeps, for each measured position, the state and the next token's query."""

    def rule(layer, query, key, value, log_decay, beta):
        if layer in seen:  # run again by the backward pass; only the first output gets a gradient
            return kda.run(query, key, value, log_decay, beta)[0].to(value.dtype)
        states = []

        def keep(tokens, state):
            if tokens % every == 0 and tokens < query.shape[-2]:
                states.append(state.detach().float())

        output = kda.run(query, key, value, log_decay, beta, after_chunk=keep)[0].to(value.dtype)
        if output.requires_grad:
            output.retain_grad()
        after = slice(every, None, every)
        seen[layer] = {
            "state": torch.stack(states, dim=1),  # [heads, positions, value_dim, key_dim]
            # What the next token multiplies the state with.
            "reader": (query.detach() * log_decay.detach().exp())[:, after].double(),
            "output": output,
            "after": after,
            "token": [x.detach().float() for x in (query, key, log_decay, beta)],
        }
        return output

    return rule


def suffix_sums(x: torch.Tensor) -> torch.Tensor:
    """What is left from every position on: `[..., n]` to `[..., n + 1]`, the last being 0."""
    return torch.nn.functional.pad(x.flip(-1).cumsum(-1).flip(-1), (0, 1))


def layer_costs(state, reader, output, after, token) -> dict[str, torch.Tensor]:
    """The costs of one layer `[heads, key_dim + 1]`, summed over the positions."""
    state = state.double()
    energy, directions = torch.linalg.eigh(state.mT @ state)
    energy, directions = energy.flip(-1).clamp_min(0), directions.flip(-1)
    read = (directions.mT @ reader[..., None])[..., 0]
    costs = {
        "energy": suffix_sums(energy) / energy.sum(-1, keepdim=True).clamp_min(1e-30),
        "readout": suffix_sums(energy * read.square()),
        "size": output.detach()[:, after].double().square().sum(-1),
    }
    if output.grad is not None:
        pull = ((state @ directions).mT @ output.grad[:, after, :, None].double())[..., 0]
        costs["output"] = suffix_sums(pull * read).square() / 2
    return {name: cost.sum(1).cpu() for name, cost in costs.items()}


def layer_weights(state, reader, output, after, token) -> tuple[torch.Tensor, torch.Tensor]:
    """What an error in the states of one layer does later: per value coordinate `[heads, value_dim]` and key coordinate.

    An error `E` of a state is `E diag(decay) (I - beta key key^T)` after the next token, whose write takes a part of it
    away, and so on: `future` adds up what all later tokens read, as a matrix on the key side. With the gradient `g` of
    the output, `(g . E q)^2 / 2` is the change of the model's output. Only the diagonals are kept.
    """
    query, key, log_decay, beta = token
    decay, size = log_decay.exp(), output.grad.square().sum(-1)  # [heads, tokens]
    heads, tokens, dim = key.shape
    future = torch.zeros(heads, dim, dim, device=key.device)
    keys = torch.zeros(heads, dim, device=key.device)
    for t in reversed(range(tokens)):  # `future` is what is read from the state before token t
        future += (size[:, t, None] * query[:, t])[..., None] * query[:, t, None]
        k, b = key[:, t], beta[:, t, None]
        along = (future @ k[..., None])[..., 0]
        across = (k * along).sum(-1, keepdim=True)
        future -= (b * along)[..., None] * k[:, None] + (b * k)[..., None] * along[:, None]
        future += (b * b * across * k)[..., None] * k[:, None]
        future *= decay[:, t, :, None] * decay[:, t, None]
        keys += future.diagonal(dim1=-2, dim2=-1)
    values = output.grad.square().sum(1)
    return values / values.sum(-1, keepdim=True).clamp_min(1e-30), keys / tokens


RIDGE = 1e-4  # of a head's largest weight: no coordinate counts for nothing


def weighted_costs(states: torch.Tensor, values: torch.Tensor, keys: torch.Tensor) -> torch.Tensor:
    """What is lost at every rank `[heads, key_dim + 1]` of `states` `[heads, positions, ...]`, summed over the positions."""
    weighted = states.double() * values.double().sqrt()[:, None, :, None] * keys.double().sqrt()[:, None, None]
    energy = torch.linalg.eigvalsh(weighted.mT @ weighted).flip(-1).clamp_min(0)
    return suffix_sums(energy).sum(1) / 2


def gate_summary(log_decay: torch.Tensor) -> dict[str, torch.Tensor]:
    """`log_decay` `[layers, heads, tokens, channels]`."""
    in_8 = log_decay[:, :, : log_decay.shape[2] // 8 * 8].unflatten(2, (-1, 8)).sum(3)
    return {
        "mean": log_decay.mean(2).cpu(),  # [layers, heads, channels]
        "lowest": log_decay.amin((1, 2, 3)).cpu(),
        "lowest_8": in_8.amin((1, 2, 3)).cpu(),
        "below": torch.stack([(log_decay < -x).float().mean((1, 2, 3)) for x in (1, 5, 10)], dim=-1).cpu(),
    }


def measure(model, set_rule, tokens: torch.Tensor, every: int, gradients: bool):
    """The costs `[states, key_dim + 1]` on one text, the gates, the model's loss, and with `gradients` weights and states."""
    seen = {}
    set_rule(recorder(seen, every))
    with torch.set_grad_enabled(gradients):
        embedded = model.model.embed_tokens(tokens[None]).detach().requires_grad_(gradients)
        # All logits of the longest texts would not fit; there they only serve as a check of the model.
        logits = model(inputs_embeds=embedded, use_cache=False, logits_to_keep=0 if gradients else 2048).logits
        log_p = logits[0].float().log_softmax(-1)
        del logits
        loss = -log_p[:-1].detach().gather(-1, tokens[1 - len(log_p) :, None]).mean().item()
        if gradients:  # of the log-probability of tokens drawn from the model itself
            drawn = torch.multinomial(log_p.detach().exp(), 1)
            log_p.gather(-1, drawn).sum().backward()
    del log_p
    layers = [seen[i] for i in range(len(seen))]
    costs = [layer_costs(**layer) for layer in layers]
    gates = gate_summary(torch.stack([layer["token"][2] for layer in layers]))
    count, kept = layers[0]["state"].shape[1], None
    if gradients:
        values, keys = (torch.stack(x).cpu() for x in zip(*(layer_weights(**layer) for layer in layers)))
        kept = values, keys, [layer["state"][:, 1::2].cpu() for layer in layers]  # half of them are enough
    return {name: torch.cat([c[name] for c in costs]) for name in costs[0]} | {"count": count}, gates, loss, kept


def load(name: str):
    if "Kimi" in name:
        model, tokenizer = kda_reference.load_model(name)
        return model, tokenizer, functools.partial(kda_reference.set_rule, model)

    model, tokenizer = hf_reference.load_model(name)

    def set_rule(rule):
        """The same rule for Gated DeltaNet, whose gate is one number for all channels."""

        def of_layer(i, query, key, value, *, g, beta, **_):
            q, k, v, g, b = (x[0].transpose(0, 1).float() for x in (query, key, value, g, beta))
            q, k = hf_reference.l2norm(q) * q.shape[-1] ** -0.5, hf_reference.l2norm(k)
            output = rule(i, q, k, v, g[..., None].expand_as(k), b)
            return output.transpose(0, 1)[None].to(query.dtype), None

        for i, layer in enumerate(hf_reference.linear_attention_layers(model).values()):
            layer.chunk_gated_delta_rule = functools.partial(of_layer, i)

    return model, tokenizer, set_rule


def report(costs: dict[str, torch.Tensor], layers: int) -> None:
    lost = (costs["energy"] / costs["count"]).view(layers, -1, costs["energy"].shape[-1])
    kept = 100 * (1 - lost[..., list(RANKS)])  # [layers, heads, ranks]
    print("share of the energy kept, %, mean over heads (worst head) at rank " + ", ".join(map(str, RANKS)))
    for i, layer in enumerate(kept):
        print(f"  layer {i:2d}: " + "  ".join(f"{x.mean():6.2f} ({x.min():6.2f})" for x in layer.unbind(-1)))
    print("  all     : " + "  ".join(f"{x.mean():6.2f} ({x.min():6.2f})" for x in kept.unbind(-1)))
    needed = (lost > 0.05).sum(-1).float()
    print(f"  directions for 95% of the energy: median {needed.median():.0f}, 90% of heads {needed.quantile(0.9):.0f}")
    readout = (costs["readout"].sum(0) / costs["size"].sum(0))[list(RANKS)]
    print("  readout error, share of the output's energy: " + "  ".join(f"{x:.4f}" for x in readout), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=kda_reference.MODEL_NAME)
    parser.add_argument("--every", type=int, default=64)
    parser.add_argument("--texts", type=int, help="at most so many of each kind")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(0)
    started = time.time()
    model, tokenizer, set_rule = load(args.model)
    model.requires_grad_(False)
    for layer in model.model.layers:  # the backward pass computes every layer again, instead of keeping all numbers
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)
    print(f"loaded in {time.time() - started:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    everything, all_gates, all_kept = [], [], []
    for kind, source, count, length, gradients in KINDS:
        texts = text_sequences(tokenizer, source, min(count, args.texts or count), length, seed=0, split="train")
        results, losses, started = [], [], time.time()
        for tokens in texts:
            result, gates, loss, kept = measure(model, set_rule, tokens.cuda(), args.every, gradients and "Kimi" in args.model)
            results.append(result)
            all_gates.append(gates)
            if kept is not None:
                all_kept.append(kept)
            losses.append(loss)
        layers = len(gates["lowest"])
        mean_loss, seconds = sum(losses) / len(losses), (time.time() - started) / len(losses)
        print(f"\n{kind}: {len(texts)} texts of {length} tokens, loss {mean_loss:.3f} nats, {seconds:.1f} s per text, "
              f"at most {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB")
        report({k: sum(torch.as_tensor(r[k]) for r in results) for k in ("energy", "readout", "size", "count")}, layers)
        everything += [(kind, r) for r in results]

    print("\ngates, by layer: lowest log gate, lowest sum over 8 tokens, share below -1 / -5 / -10; "
          "tokens until a channel has forgotten 1 - 1/e (10%, 50%, 90% of the channels), and the ratio of the "
          "90% to the 10% channel within a head (median head)")
    mean = torch.stack([g["mean"] for g in all_gates]).mean(0)
    for i in range(layers):
        memory = -1 / mean[i].clamp_max(-1e-9)
        within = (memory.quantile(0.9, dim=-1) / memory.quantile(0.1, dim=-1)).median()
        spread = " / ".join(f"{memory.quantile(q):.1f}" for q in (0.1, 0.5, 0.9))
        below = " / ".join(f"{100 * x:.3f}%" for x in torch.stack([g["below"][i] for g in all_gates]).mean(0))
        lowest, lowest_8 = (min(g[name][i].item() for g in all_gates) for name in ("lowest", "lowest_8"))
        print(f"  layer {i:2d}: {lowest:8.1f} {lowest_8:8.1f}   {below}   {spread}   {within:.1f}x")

    if args.save:
        save(args.model, [r for _, r in everything if "output" in r], all_kept, all_gates)


def save(model: str, measured: list[dict], kept: list[tuple], gates: list[dict]) -> None:
    # A text with large gradients must not decide alone. The scale of all together stays, so that costs are in nats.
    scales = torch.stack([keys.mean() for _, keys, _ in kept])
    values = torch.stack([v for v, *_ in kept]).mean(0)  # [layers, heads, value_dim]
    keys = torch.stack([k * scales.mean() / scale for (_, k, _), scale in zip(kept, scales, strict=True)]).mean(0)
    values, keys = (x.maximum(RIDGE * x.amax(-1, keepdim=True)) for x in (values, keys))
    lost = torch.zeros(*keys.shape[:2], keys.shape[-1] + 1, dtype=torch.float64)
    for *_, states in kept:
        for i, some in enumerate(states):
            lost[i] += weighted_costs(some.cuda(), values[i].cuda(), keys[i].cuda()).cpu() / some.shape[1] / len(kept)

    total = {k: torch.stack([torch.as_tensor(r[k]) for r in measured]) for k in measured[0]}
    size, count = total["size"].sum(0).clamp_min(1e-30)[:, None], total["count"].sum()
    costs = {k: total[k].sum(0) / (size if k == "readout" else count) for k in ("energy", "readout", "output")}
    costs["weighted"] = lost.flatten(0, 1)
    assert all(x.isfinite().all() for x in costs.values())
    path = uneven.calibrated_file(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    weights = {"values": values, "keys": keys}
    torch.save({"costs": costs, "weights": weights, "per_text": total, "gates": gates}, path)
    print(f"\nwrote {path}: {len(measured)} texts, {count} positions")
    for rank in (4, 8, 16):
        print(f"rank {rank} everywhere: KL {costs['output'][:, rank].sum():.4f} nats at the next token, "
              f"{costs['weighted'][:, rank].sum():.4f} over all later tokens for a weighted cut")
    spread = (keys.quantile(0.9, dim=-1) / keys.quantile(0.1, dim=-1)).median()
    print(f"weights of the keys: the 90% coordinate counts {spread:.0f}x the 10% one (median head)")
    for average in (8, 12, 16):
        for name in ("energy", "output", "weighted"):
            columns = uneven.allocate(costs[name], average, uneven.RANKS)
            rank = torch.where(columns == uneven.DENSE, costs[name].shape[-1] - 1, columns)[:, None]
            sizes = {int(s): int((columns == s).sum()) for s in columns.unique()}
            next_token, later = (costs[k].gather(1, rank).sum() for k in ("output", "weighted"))
            print(f"average {average} by {name:8s}: next token {next_token:.4f}, later {later:.4f}, states per size {sizes}")


if __name__ == "__main__":
    main()
