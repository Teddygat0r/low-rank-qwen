"""Where along a text, and from which states, does the drift from full-size states come? (needs one GPU)

    sbatch -p background --time=00:10:00 slurm/python.sbatch scripts/drift_where.py --save FOLDER \\
        adaptive-u16-rebasis-bf16-w8 adaptive-u16-rebasis-bf16-w8+full:size=8 adaptive-u16-rebasis-bf16+sizes:w8

Like `scripts/kernel_fidelity.py`, but it keeps the numbers of every single token. The texts are HMMT answers of the
dense model: `--whole` of them end before `--length` tokens, the others are the start of longer ones. Behind
the name of a configuration may stand changes, each after a `+`:

* `cuda`: the kernels in plain CUDA;
* `equal:R`: rank R for every state; `avg:N`: another average; `sizes:w8`, `sizes:w8r16` or `sizes:w1`: the sizes that
  are chosen when states are cut back every 8 tokens (without and with rank 16) or every token;
* `full:WHICH`: full size for some of the states, and `only:WHICH`: full size for all others. WHICH is `size=4`,
  `layers=0-5` (of the linear-attention layers), or `top=32`, the most costly ones at the size they have;
* `weighted`: a cut counts every coordinate of the values and of the keys with a weight per head, from `--weights`
  (`scripts/cut_lab.py`). Simulated around the kernels, by scaling the rows before a cut and back after it;
* `int8`: also round as the int8 kernels do, for a configuration in fp32. `int8scaled`: round the scaled rows instead;
* `costs:WAY`: sizes from the costs that `scripts/cut_lab.py` measured in `--weights` for a WAY to cut. With `costs:WAY:even`
  every text counts the same; otherwise a few tokens of one chat, where the model is very sensitive, can decide alone.

Per token it saves the KL divergence, how likely each model finds the token that follows, the first choice of each and
its probability, the entropy of the dense model, and how much the two distributions that a server samples from
(presence penalty, top 20, top 95%) differ: the probability that the two pick a different token at best.
"""

import argparse
import functools
import json
import os
import time

import torch
import torch.nn.functional as F

os.environ.setdefault("LOWRANK_QWEN_ADAPTIVE", "adaptive-u16-rebasis-bf16")

from kernel_fidelity import SLICE, parse, use_store
from lowrank_qwen import adaptive, uneven
from lowrank_qwen.data import BENCHMARKS, REASONING_SAMPLING, text_sequences
from lowrank_qwen.hf_reference import linear_attention_layers, load_model, set_state_basis
from lowrank_qwen.sglang_adaptive import cuda
from lowrank_qwen.sglang_adaptive.delayed import SHARED


def answers(tokenizer, paths: list[str], count: int, length: int, complete: int):
    """`count` texts of at most `length` tokens, `complete` of them whole answers: ids `[count, length]`, where each ends and its answer starts, names."""
    prompts = {problem.id: problem.prompt for problem in BENCHMARKS["hmmt"](10**6).problems}
    texts, whole, seen = [], [], set()
    for path in paths:
        with open(path) as file:
            for answer in json.load(file)["problems"]:
                problem, size = answer["id"].split("/")[0], answer["prompt_tokens"] + answer["completion_tokens"]
                ended = answer["finish_reason"] == "stop" and size < length - 64
                room = sum(whole) < complete if ended else len(whole) - sum(whole) < count - complete
                if problem in seen or not room or size < (length // 2 if ended else length + 64):
                    continue
                chat = [{"role": "user", "content": prompts[answer["id"]]}]
                start = tokenizer.apply_chat_template(
                    chat, tokenize=False, add_generation_prompt=True, enable_thinking=True
                )
                ids = tokenizer(start + answer["response"] + "<|im_end|>", add_special_tokens=False).input_ids[:length]
                seen.add(problem)
                whole.append(ended)
                texts.append((ids, answer["prompt_tokens"], f"{os.path.basename(path)}:{answer['id']}"))
                if len(texts) == count:
                    break
        if len(texts) == count:
            break
    assert len(texts) == count, f"only {len(texts)} texts"
    tokens = torch.zeros(count, length, dtype=torch.long)
    for row, (ids, *_) in zip(tokens, texts, strict=True):
        row[: len(ids)] = torch.tensor(ids)
    return tokens, [len(x[0]) for x in texts], [x[1] for x in texts], [x[2] for x in texts]


def choose(text: str, columns: torch.Tensor, cost: torch.Tensor) -> torch.Tensor:
    """Which states `[layers, heads]` a WHICH of the docstring means."""
    kind, value = text.split("=")
    if kind == "size":
        return columns == int(value)
    if kind == "layers":
        first, last = map(int, value.split("-"))
        return ((index := torch.arange(len(columns))) >= first).logical_and(index <= last)[:, None].expand_as(columns)
    assert kind == "top", text
    here = cost.gather(1, columns.flatten()[:, None].clamp_max(128))[:, 0].where(columns.flatten() < uneven.DENSE, 0.0)
    return (here.argsort(descending=True).argsort() < int(value)).view_as(columns)


def costs_from_lab(lab: dict, way: str) -> torch.Tensor:
    """The predicted KL divergence `[states, 129]` at ranks 4, 8 and 16, averaged over the texts; elsewhere it is 0.

    With `way` as `WAY:even`, each text is scaled to a total of 1 at rank 8 first.
    """
    way, _, even = way.partition(":")
    assert even in ("", "even"), even
    means = {(text, rank): run["cost"][64:].mean(0) for (text, kind, rank), run in lab["runs"].items() if kind == way}
    texts = dict.fromkeys(text for text, _ in means)
    cost = torch.zeros(len(means[next(iter(means))]), 129)
    for text in texts:
        for rank in (4, 8, 16):
            cost[:, rank] += means[text, rank] / (means[text, 8].sum() if even else 1) / len(texts)
    return cost


def weights_from_lab(lab: dict, shape: tuple[int, int], ridge: float = 0.03) -> torch.Tensor:
    """What to scale the rows `left | right` with, `[layers, heads, 256]`."""
    squared = []
    for x in lab["weights"]:
        x = x.diagonal(dim1=-2, dim2=-1)
        squared.append(x / x.mean(-1, keepdim=True).clamp_min(1e-30) + ridge)
    return torch.cat(squared, dim=-1).sqrt().view(*shape, -1).float()


def round_int8(x: torch.Tensor) -> torch.Tensor:
    """`unpack_int8(pack_int8(x))` of `sglang_adaptive.delayed`, in fewer steps."""
    groups = x.unflatten(-1, (-1, SHARED))
    scale = (groups.abs().amax(-1, keepdim=True) / 126.5).clamp_min(1e-30).bfloat16().float()
    return ((groups / scale + torch.rand_like(groups)).floor() * scale).flatten(-2)


def strongest_first(rows: torch.Tensor) -> torch.Tensor:
    """Reflect rows `left | right` `[..., rank, 256]` so that the first holds the strongest direction, as the int8 fold does.

    The state `left^T right` stays the same, and so does a `right` that is a basis.
    """
    left = rows[..., :128]
    gram = left @ left.mT
    strongest = F.one_hot(gram.diagonal(dim1=-2, dim2=-1).argmax(-1), rows.shape[-2]).to(rows)[..., None]
    for _ in range(4):
        strongest = F.normalize(gram @ strongest, dim=-2, eps=1e-15)
    normal = strongest.clone()
    normal[..., 0, :] += torch.where(strongest[..., 0, :] >= 0, 1.0, -1.0)
    normal = normal / normal.norm(dim=-2, keepdim=True)
    return rows - 2 * normal @ (normal.mT @ rows)


def change_store(store, weights: torch.Tensor, int8: str | None = None) -> None:
    """Make the folds of `store` (one layer, not in int8) weight the coordinates with `weights` `[heads, 256]`.

    The rows are scaled before a fold and scaled back after it. A kernel would not need to: the rows it keeps are sums of
    the old ones, so it is enough to put the weights into the overlaps from which it chooses.

    With `int8` the rows are also rounded as the int8 kernels do it: every new one at once, and the stored ones after a
    fold, the strongest direction in bfloat16. `"int8"` rounds the rows as they are, `"int8scaled"` the scaled ones, for a
    kernel that stores those. Full-size states are rounded but never scaled.
    """
    assert int8 in (None, "int8", "int8scaled"), int8
    assert not store.int8 and (not int8 or store.pool.dtype == torch.float32)
    device, slots = store.pool.device, torch.arange(store.pool.shape[1], device=store.pool.device)
    columns, rows = store.columns[0].to(device), store.pool.view(-1, store.row)
    weights = weights.where(columns[:, None] != uneven.DENSE, 1.0)
    buffers = store.pool.view(len(slots), store.slot_rows, store.row)[:, -store.heads * store.period :]
    buffer_weights = weights.repeat_interleave(store.period, dim=0)
    # The stored rows of all low-rank states, first in the pool and then in a tensor `[states, requests, rank]`.
    low = (columns != uneven.DENSE).nonzero()[:, 0]
    most = int(columns[low].max())
    places = store._rows(store.first_rows[0, low], most, slots)
    here = (torch.arange(most, device=device) < columns[low, None, None]).expand_as(places).flatten().nonzero()[:, 0]
    in_pool, low_weights = places.flatten()[here], weights[low][:, None, None]
    row_weights = low_weights.expand(*places.shape, -1).flatten(0, 2)[here]
    dense = store._rows(store.first_rows[0, columns == uneven.DENSE], uneven.DENSE, slots).flatten()
    fold, after_decode = store.fold, store.after_decode

    def rounded(x: torch.Tensor, scale) -> torch.Tensor:
        return round_int8(x) if int8 == "int8" else round_int8(x * scale) / scale

    def after_decode_rounded(slots):
        new = buffers[:, store.steps % store.period :: store.period]  # [requests, heads, 256]
        new.copy_(rounded(new, weights))
        after_decode(slots)

    def fold_scaled(slots):
        rows[in_pool] = (rows[in_pool].float() * row_weights).to(rows.dtype)
        buffers.copy_(buffers.float() * buffer_weights)
        fold(slots)  # empties the buffers
        kept = rows[in_pool].float()
        if int8:
            padded = kept.new_zeros(places.numel(), store.row).index_copy_(0, here, kept)
            padded = strongest_first(padded.view(*places.shape, -1)) / low_weights
            first = adaptive.round_factors(padded[..., :1, :], torch.bfloat16).float()
            padded = torch.cat([first, rounded(padded[..., 1:, :], low_weights)], dim=-2)
            rows[in_pool] = padded.flatten(0, 2)[here]
            rows[dense] = round_int8(rows[dense])
        else:
            rows[in_pool] = (kept / row_weights).to(rows.dtype)

    store.fold = fold_scaled
    if int8:
        store.after_decode = after_decode_rounded


def setup(text: str, model: str, shape: tuple[int, int], lab: dict | None = None):
    """The configuration, its columns `[layers, heads]`, the kernels to take from `cuda`, the weights of the cut, and `int8`."""
    name, *changes = text.split("+")
    config, full = parse(name)
    cost, average = torch.load(uneven.cost_file(model), weights_only=True)["costs"]["output"], config.rank
    ranks = uneven.ranks_for(config.period, config.rank_16)
    kernels, final, weights, int8 = frozenset(), [], None, None
    columns = torch.full(shape, uneven.DENSE) if full else None
    for change in changes:
        kind, _, value = change.partition(":")
        if kind == "cuda":
            kernels = frozenset(["decode", "fold"])
        elif kind == "equal":
            columns = torch.full(shape, int(value))
        elif kind == "avg":
            average = int(value)
        elif kind == "weighted":
            weights = weights_from_lab(lab, shape)
        elif kind in ("int8", "int8scaled"):
            int8 = kind
        elif kind == "costs":
            cost = costs_from_lab(lab, value)
        elif kind == "sizes":
            ranks = {"w8": (4, 8), "w8r16": (4, 8, 16), "w1": (4, 8, 16)}[value]
        else:
            final.append((kind, value))
    if columns is None:
        columns = uneven.allocate(cost, average, ranks).view(shape)
    for kind, value in final:
        chosen = choose(value, columns, cost)
        columns = columns.where(chosen if kind == "only" else ~chosen, uneven.DENSE)
    if int8 and weights is None:
        weights = torch.ones(*shape, 256)
    return config, columns, kernels, weights, int8


def sampled(logits: torch.Tensor, seen: torch.Tensor) -> torch.Tensor:
    """The distribution that the server draws from. `seen` marks the tokens that the answer already has."""
    logits = logits - REASONING_SAMPLING["presence_penalty"] * seen
    p, order = logits.softmax(-1).topk(REASONING_SAMPLING["top_k"], dim=-1)
    p = p * (p.cumsum(-1) - p < REASONING_SAMPLING["top_p"] * p.sum(-1, keepdim=True))
    return torch.zeros_like(logits).scatter(-1, order, p / p.sum(-1, keepdim=True))


def compare(model, ours: torch.Tensor, dense: torch.Tensor, tokens: torch.Tensor, first_seen: torch.Tensor) -> dict:
    """The numbers `[tokens - 1]` of one text, from the last hidden states of both models."""
    result = {}
    for start in range(0, len(tokens) - 1, SLICE):
        part = slice(start, min(start + SLICE, len(tokens) - 1))
        a, b = (model.lm_head(x[part]).float() for x in (ours, dense))
        seen = first_seen <= torch.arange(part.start, part.stop, device=tokens.device)[:, None]
        overlap = torch.minimum(sampled(a, seen), sampled(b, seen)).sum(-1)
        a, b = a.log_softmax(-1), b.log_softmax(-1)
        following = tokens[part.start + 1 : part.stop + 1, None]
        numbers = {
            "kl": (b.exp() * (b - a)).sum(-1),
            "entropy": -(b.exp() * b).sum(-1),
            "differ": 1 - overlap,
            "ours": a.gather(-1, following)[:, 0],  # log-probability of the token that follows
            "dense": b.gather(-1, following)[:, 0],
            "dense_top_p": b.amax(-1).exp(),
            "ours_top_p": a.amax(-1).exp(),
            "ours_of_dense_top": a.gather(-1, b.argmax(-1, keepdim=True))[:, 0].exp(),
            "dense_top": b.argmax(-1).int(),
            "ours_top": a.argmax(-1).int(),
        }
        for name, x in numbers.items():
            result.setdefault(name, []).append(x.cpu())
    return {name: torch.cat(x) for name, x in result.items()}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configurations", nargs="+")
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--transcripts", nargs="+", help="HMMT results; without it, long chats")
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--length", type=int, default=32768)
    parser.add_argument("--whole", type=int, default=8, help="how many of the texts are answers up to their end")
    parser.add_argument("--save", required=True)
    parser.add_argument("--weights", help="a file of scripts/cut_lab.py, for `weighted` and `costs`")
    args = parser.parse_args()

    model, tokenizer = load_model(args.model)
    if args.transcripts:
        tokens, ends, starts, names = answers(tokenizer, args.transcripts, args.count, args.length, args.whole)
    else:
        tokens = text_sequences(tokenizer, "longchat", args.count, args.length, seed=1, split="test")
        ends, starts, names = [args.length] * args.count, [1] * args.count, [f"chat {n}" for n in range(args.count)]
    tokens = tokens.cuda()
    layers = list(linear_attention_layers(model).values())
    os.makedirs(args.save, exist_ok=True)
    torch.save({"tokens": tokens.cpu(), "ends": ends, "starts": starts, "names": names}, f"{args.save}/texts.pt")
    print(args.model, list(zip(names, ends, strict=True)), flush=True)
    dense = torch.cat([model.model(part, use_cache=False).last_hidden_state for part in tokens.split(4)])
    vocabulary = model.lm_head.weight.shape[0]
    first_seen = torch.full((args.count, vocabulary), 10**9, device="cuda")
    for row, text, start, end in zip(first_seen, tokens, starts, ends, strict=True):
        places = torch.arange(start, end, device="cuda")
        row.scatter_reduce_(0, text[start:end], places, "amin")
    lab = torch.load(args.weights, weights_only=False) if args.weights else None
    for name in args.configurations:
        torch.manual_seed(0)
        started = time.time()
        config, columns, cuda.ENABLED, weights, int8 = setup(name, args.model, (len(layers), layers[0].num_v_heads), lab)
        change = [None] * len(layers)
        if weights is not None:
            change = [functools.partial(change_store, weights=x, int8=int8) for x in weights.cuda()]
        hooks = [hook for x in zip(layers, columns, change) for hook in use_store(x[0], x[1], config, x[2])]
        hidden = model.model(tokens, use_cache=False).last_hidden_state
        for hook in hooks:
            hook.remove()
        set_state_basis(model, None)
        result = [
            compare(model, hidden[i, :end], dense[i, :end], tokens[i, :end], first_seen[i])
            for i, end in enumerate(ends)
        ]
        torch.save({"columns": columns, "texts": result}, f"{args.save}/{name}.pt")
        kl = torch.stack([x["kl"][start:].mean() for x, start in zip(result, starts, strict=True)])
        differ = torch.stack([x["differ"][start:].mean() for x, start in zip(result, starts, strict=True)])
        sizes = {size: int((columns == size).sum()) for size in columns.unique().tolist()}
        print(
            f"{name:55} KL {kl.mean():.5f} +- {kl.std() / len(kl) ** 0.5:.5f} | another token {100 * differ.mean():.2f}% | "
            f"average {columns.float().mean():.1f} {sizes} | {time.time() - started:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
