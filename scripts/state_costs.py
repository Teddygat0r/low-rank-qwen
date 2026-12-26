"""How low-rank are the recurrent states of a model, and what does every state lose at every rank? (needs one GPU)

    sbatch -p background --time=00:20:00 slurm/python.sbatch scripts/state_costs.py --save  # Kimi Linear
    sbatch -p background --time=00:06:00 slurm/python.sbatch scripts/state_costs.py --model Qwen/Qwen3.5-4B

Runs the dense model on three kinds of text that no benchmark uses: long chats, worked GSM8K answers (from the training
split) and chats of 12,288 tokens. Every `--every` tokens it takes the states of all layers and measures the costs of
`scripts/calibrate_ranks.py`, which works on Qwen3.5 only:

* `energy`: the share of the state's energy outside its strongest directions;
* `readout`: the error that this makes in what the next token reads, relative to the head's output;
* `output` (Kimi Linear, not for the longest texts): the change of the model's next-token distribution that follows, to
  second order.

`--save` writes them to `artifacts/ranks/<model>.pt`, where `lowrank_qwen.uneven` finds them. The gates are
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
            "log_decay": log_decay.detach(),
        }
        return output

    return rule


def suffix_sums(x: torch.Tensor) -> torch.Tensor:
    """What is left from every position on: `[..., n]` to `[..., n + 1]`, the last being 0."""
    return torch.nn.functional.pad(x.flip(-1).cumsum(-1).flip(-1), (0, 1))


def layer_costs(state, reader, output, after, log_decay) -> dict[str, torch.Tensor]:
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
    """The costs `[states, key_dim + 1]` on one text, the gates, and the model's loss."""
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
    gates = gate_summary(torch.stack([layer["log_decay"] for layer in layers]))
    count = layers[0]["state"].shape[1]
    return {name: torch.cat([c[name] for c in costs]) for name in costs[0]} | {"count": count}, gates, loss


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

    everything, all_gates = [], []
    for kind, source, count, length, gradients in KINDS:
        texts = text_sequences(tokenizer, source, min(count, args.texts or count), length, seed=0, split="train")
        results, losses, started = [], [], time.time()
        for tokens in texts:
            result, gates, loss = measure(model, set_rule, tokens.cuda(), args.every, gradients and "Kimi" in args.model)
            results.append(result)
            all_gates.append(gates)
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
        measured = [r for _, r in everything if "output" in r]
        total = {k: torch.stack([torch.as_tensor(r[k]) for r in measured]) for k in measured[0]}
        size, count = total["size"].sum(0).clamp_min(1e-30)[:, None], total["count"].sum()
        costs = {k: total[k].sum(0) / (size if k == "readout" else count) for k in ("energy", "readout", "output")}
        path = uneven.cost_file(args.model)
        torch.save({"costs": costs, "per_text": total, "gates": all_gates}, path)
        print(f"wrote {path}: {len(measured)} texts, {count} positions")
        for rank in (4, 8, 16):
            print(f"predicted KL at rank {rank} everywhere: {costs['output'][:, rank].sum():.4f} nats per token")
        for average in (8, 12, 16):
            chosen = uneven.allocate(costs["output"], average, uneven.RANKS)
            by_energy = uneven.allocate(costs["energy"], average, uneven.RANKS)
            for name, columns in (("output", chosen), ("energy", by_energy)):
                rank = torch.where(columns == uneven.DENSE, costs["output"].shape[-1] - 1, columns)
                sizes = {int(s): int((columns == s).sum()) for s in columns.unique()}
                kl = costs["output"].gather(1, rank[:, None]).sum()
                print(f"average {average}, chosen by {name}: predicted KL {kl:.4f}, states per size {sizes}")


if __name__ == "__main__":
    main()
