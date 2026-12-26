"""What does a cut throw away, is it read later, and would another choice of directions lose less? (needs one GPU)

    sbatch -p background --time=00:15:00 slurm/python.sbatch scripts/cut_lab.py --transcripts HMMT_RESULT --save FILE

The dense model reads a text once, and all its recurrent states are then replayed outside the model from what it fed
them (queries, keys, values, gates), next to low-rank copies that are cut in different ways. So the copies differ only
by their cuts, not by what other layers do with the errors (`scripts/drift_where.py` measures that).

The cost of an error `d` in a head's output is `(g . d)^2 / 2`, with `g` the gradient of the log-probability of tokens
that the model draws itself: the KL divergence it causes, to second order (as in `scripts/calibrate_ranks.py`).

An error `D` in a state is read by the next tokens as `D P q`: every token multiplies it by its decay and by
`I - beta k k^T`, because the write `beta (value - decay S k)` answers to the state it finds. So an error never grows by
itself; the write takes a part of it away. `F_t`, the sum of `P q q^T P^T` over all later tokens, says what will be
read of a state after token t. The best cut for the output would weight the key side by `F` and the value side by the
gradients. The ways to cut:

* `energy`: the best low-rank approximation of the state, what the kernels do (nearly);
* `keys`, `values`, `both`: the best one after weighting with the means of `|g|^2 F` and of `g g^T` for each head, measured on
  other texts; `both-diagonal` with their diagonals only, so with one number per coordinate;
* `future`: weighted with the true `F_t` of this very text, which no real method can know: the most there is to gain.
"""

import argparse
import json
import time

import torch

from drift_where import answers
from lowrank_qwen import uneven
from lowrank_qwen.data import text_sequences
from lowrank_qwen.hf_reference import l2norm, linear_attention_layers, load_model

RANKS = (4, 8, 16)


def record(model, tokens: torch.Tensor, draws: int) -> dict[str, torch.Tensor]:
    """What the dense model feeds its states, `[tokens, states, ...]`, and `draws` samples of the gradient."""
    layers = linear_attention_layers(model)
    seen, originals = {}, {i: layer.chunk_gated_delta_rule for i, layer in layers.items()}

    def recording(i):
        def rule(query, key, value, *, g, beta, **kwargs):
            output, state = originals[i](query, key, value, g=g, beta=beta, **kwargs)
            seen[i] = [x[0].detach() for x in (query, key, value, g, beta)] + [output]
            return output, state

        return rule

    for i, layer in layers.items():
        layer.chunk_gated_delta_rule = recording(i)
    try:
        embedded = model.model.embed_tokens(tokens[None]).detach().requires_grad_()
        logits = model(inputs_embeds=embedded, use_cache=False).logits[0].float()
        log_p = logits.log_softmax(-1)
        outputs, gradients = [seen[i][5] for i in layers], []
        for draw in range(draws):
            drawn = torch.multinomial(log_p.detach().exp(), 1)
            found = torch.autograd.grad(log_p.gather(-1, drawn).sum(), outputs, retain_graph=draw + 1 < draws)
            gradients.append(torch.stack([x[0] for x in found], dim=1).flatten(1, 2).float())
    finally:
        for i, layer in layers.items():
            layer.chunk_gated_delta_rule = originals[i]
    query, key, value, log_decay, beta = (
        torch.stack([seen[i][n] for i in layers], dim=1).flatten(1, 2).float() for n in range(5)
    )
    query, key = l2norm(query) * query.shape[-1] ** -0.5, l2norm(key)
    return dict(q=query, k=key, v=value, log_decay=log_decay, beta=beta, g=torch.stack(gradients))


def block(read, r: dict, part: slice):
    """The tokens `part` on states that `read` multiplies with vectors `[states, 128, n]`.

    Returns outputs `[states, 128, n]`, the weight of the old states at the end, and the new rows `write`, `key`.
    """
    q, k, v = (r[x][part].permute(1, 2, 0) for x in "qkv")
    beta, total = r["beta"][part].T, r["log_decay"][part].cumsum(0).T
    size = total.shape[1]
    since = (total[:, None, :] - total[:, :, None]).exp().triu()  # [i, j]: what is left of token i at token j
    now = total.exp()[:, None, :]
    at = read(torch.cat([k, q], dim=-1))
    first = beta[:, None] * (v - now * at[..., :size])
    against = beta[:, None] * (since * (k.mT @ k)).triu(1) + torch.eye(size, device=q.device)
    write = torch.linalg.solve_triangular(against, first, upper=True, left=False, unitriangular=True)
    output = now * at[..., size:] + write @ (since * (k.mT @ q))
    return output, now[..., -1:], write * since[:, None, :, -1], k


batched_eigh = torch.linalg.eigh
eigh_failures: list[tuple[str, torch.Tensor]] = []  # what the solver said, and the matrices it could not do


def eigh(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`torch.linalg.eigh` for `[states, n, n]`. Its batched GPU solver fails on some real states: LAPACK on the CPU does those.

    Matrices with NaN or infinity are an error, for they come from a mistake elsewhere. A wrong answer without an error
    counts as a failure too.
    """
    finite = x.isfinite().flatten(1).all(1)
    if not finite.all():
        raise ValueError(f"not finite: the matrices of states {(~finite).nonzero()[:, 0].tolist()}")
    try:
        values, vectors = batched_eigh(x)
        off = (x @ vectors - vectors * values[:, None]).flatten(1).norm(dim=1)
        failed = ~(off <= 1e-10 * x.flatten(1).norm(dim=1))  # also true for NaN
        message = f"wrong answers for states {failed.nonzero()[:, 0].tolist()}"
    except torch.linalg.LinAlgError as error:
        # One matrix that fails takes the answers for all others with it.
        values, vectors = x.new_empty(x.shape[:2]), torch.empty_like(x)
        failed, message = torch.ones(len(x), dtype=torch.bool, device=x.device), str(error)
    if failed.any():
        eigh_failures.append((message, x[failed].cpu()))
        values[failed], vectors[failed] = (y.to(x) for y in torch.linalg.eigh(x[failed].cpu()))
    return values, vectors


def cut(left, right, rank: int, on_values=None, on_keys=None):
    """The best factors of rank `rank` for `left right^T` `[states, 128, n]`, in the given metrics `[states, 128, 128]`."""
    left, right = left.double(), right.double()
    left_gram = left.mT @ (left if on_values is None else on_values.double() @ left)
    right_gram = right.mT @ (right if on_keys is None else on_keys.double() @ right)
    # `right = basis @ to_right^-1` with an orthonormal basis; directions of (almost) no length are left out.
    length, turn = eigh((right_gram + right_gram.mT) / 2)
    present = length > 1e-12 * length[:, -1:]
    length = length.where(present, 1.0).sqrt()[:, None]
    to_left, to_right = turn * length * present[:, None], turn / length * present[:, None]
    gram = to_left.mT @ left_gram @ to_left
    scale = gram.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None].clamp_min(1e-300)
    kept = eigh((gram + gram.mT) / (2 * scale))[1][..., -rank:]
    return (left @ (to_left @ kept)).float(), (right @ (to_right @ kept)).float()


def later_reads(r: dict, weighted: bool, every: int, horizon: int | None = None):
    """`F_t` after every `every`-th token, from the last to the first; `weighted`: with |g|^2 for every read."""
    length = len(r["q"])
    weight = r["g"].square().sum(-1).mean(0) if weighted else torch.ones_like(r["beta"])
    future = torch.zeros(r["q"].shape[1], 128, 128, device=r["q"].device)
    for t in reversed(range(length)):
        if (t + 1) % every == 0:
            yield t, future
        q, k, beta = r["q"][t], r["k"][t], r["beta"][t]
        future = future + (weight[t, :, None] * q)[..., None] * q[:, None]
        # M F M with M = decay (1 - beta k k^T)
        along = (future @ k[..., None])[..., 0]
        inner = (along * k).sum(-1, keepdim=True)
        side = beta[:, None] * (along - beta[:, None] * inner * k / 2)
        future = future - side[..., None] * k[:, None] - k[..., None] * side[:, None]
        future = future * (2 * r["log_decay"][t]).exp()[:, None, None]


def metric(x: torch.Tensor, ridge: float) -> torch.Tensor:
    """`x` `[states, 128, 128]` scaled to a mean diagonal of 1, plus a little of the identity."""
    assert x.isfinite().all()
    x = (x + x.mT) / 2
    mean = x.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None].clamp_min(1e-30)
    return x / mean + ridge * torch.eye(128, device=x.device)


def measure_metrics(records: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    keys = values = 0.0
    for r in records:
        found = [future.clone() for _, future in later_reads(r, True, 64)]
        keys = keys + torch.stack(found).mean(0)
        g = r["g"].permute(2, 0, 1, 3).flatten(1, 2)
        values = values + g.mT @ g / g.shape[1]
    return values, keys


def replay(r: dict, exact: torch.Tensor, rank: int, period: int, on_values=None, on_keys=None, futures=None) -> dict:
    """Run all states at rank `rank`, cut every `period` tokens.

    Returns the predicted KL divergence `[tokens, states]`, `g . d` summed over the states `[draws, tokens]`, and the
    squared error of the outputs `[states]`.
    """
    length, states = r["q"].shape[:2]
    left = right = torch.zeros(states, 128, rank, device="cuda")
    pieces, error = [], torch.zeros(states, device="cuda")
    for start in range(0, length, period):
        part = slice(start, start + period)
        output, old, write, key = block(lambda x: left @ (right.mT @ x), r, part)
        wrong = output.permute(2, 0, 1) - exact[part]
        pull = (r["g"][:, part] * wrong).sum(-1)  # [draws, tokens, states]
        pieces.append((pull.square().mean(0) / 2, pull.sum(-1)))
        error += wrong.square().sum((0, 2))
        if futures is not None:
            on_keys = futures[start + period - 1]
        left, right = torch.cat([left * old, write], dim=-1), torch.cat([right, key], dim=-1)
        left, right = cut(left, right, rank, on_values, on_keys)
    cost = torch.cat([x[0] for x in pieces])
    total = torch.cat([x[1] for x in pieces], dim=1)  # [draws, tokens]
    return dict(cost=cost.cpu(), pull=total.cpu(), error=error.cpu())


@torch.no_grad()
def single_cuts(r: dict, length: int, starts: list[int], on_values, on_keys) -> dict:
    """One cut of the exact state at each of `starts`; how much of what is read later is lost, by distance."""
    states = r["q"].shape[1]
    exact, kept, now = {}, {}, torch.zeros(states, 128, 128, device="cuda")
    for t in range(max(starts) + 1):
        now = now * r["log_decay"][t].exp()[:, None, None]
        write = r["beta"][t][:, None] * (r["v"][t] - (now @ r["k"][t][..., None])[..., 0])
        now = now + write[..., None] * r["k"][t][:, None]
        if t in starts:
            exact[t] = now.clone()
    result = {}
    ends = [1, 8, 64, 512, 4096]  # the last token of each stretch
    for name, metrics in (("energy", (None, None)), ("both", (on_values, on_keys))):
        for rank in RANKS:
            for t in starts:
                u, s, vh = torch.linalg.svd(exact[t].double())
                full = (u * s[:, None], vh.mT)
                left, right = cut(*full, rank, *metrics)
                lost = exact[t] - left @ right.mT
                whole = exact[t].clone()
                numbers = [torch.stack([lost.square().sum((1, 2)), whole.square().sum((1, 2))])]
                sums = torch.zeros(4, states, device="cuda")
                for step in range(1, min(ends[-1], length - 1 - t) + 1):
                    q, k, beta = r["q"][t + step], r["k"][t + step], r["beta"][t + step]
                    decay, g = r["log_decay"][t + step].exp()[:, None, None], r["g"][:, t + step]
                    out = []
                    for x in (lost, whole):
                        x -= (x @ (beta[:, None] * k)[..., None]) * k[:, None]
                        x *= decay
                        out.append((x @ q[..., None])[..., 0])
                    sums += torch.stack(
                        [out[0].square().sum(-1), out[1].square().sum(-1)]
                        + [(g * o).sum(-1).square().mean(0) / 2 for o in out]
                    )
                    if step in ends:
                        numbers.append(sums.clone())
                        sums.zero_()
                result[name, rank, t] = [x.cpu() for x in numbers]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--transcripts", nargs="+", help="HMMT results; without it, the texts for the weights are replayed")
    parser.add_argument("--others", type=int, nargs=2, default=(2, 4), help="chats and GSM8K texts for the weights")
    parser.add_argument("--reasoning", required=True, help="GSM8K answers in reasoning mode, to measure the weights on")
    parser.add_argument("--texts", type=int, default=2)
    parser.add_argument("--length", type=int, default=8192)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--ridge", type=float, default=0.03)
    parser.add_argument("--save", required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    model, tokenizer = load_model(args.model)
    model.requires_grad_(False)

    chats, count = args.others
    others, ids = list(text_sequences(tokenizer, "longchat", chats, 4096, seed=0, split="train")), []
    with open(args.reasoning) as file:
        for answer in json.load(file)["problems"]:
            ids += tokenizer(answer["response"] + "<|im_end|>\n", add_special_tokens=False).input_ids
            if len(ids) >= 4096:
                others.append(torch.tensor(ids[:4096]))
                ids = []
            if len(others) == chats + count:
                break
    started = time.time()
    values = keys = 0.0
    for text in others:
        r = record(model, text.cuda(), args.draws)
        with torch.no_grad():
            v, k = measure_metrics([r])
        values, keys = values + v / len(others), keys + k / len(others)
        del r
    print(f"weights from {len(others)} texts, {time.time() - started:.0f} s", flush=True)
    on_values, on_keys = metric(values, args.ridge), metric(keys, args.ridge)
    diagonal = [torch.diag_embed(x.diagonal(dim1=-2, dim2=-1)) for x in (on_values, on_keys)]

    if args.transcripts:
        tokens, _, _, names = answers(tokenizer, args.transcripts, args.texts, args.length, 0)
    else:
        tokens, names = [x[: args.length] for x in others], [f"other text {n}" for n in range(len(others))]
    file_cost = torch.load(uneven.cost_file(args.model), weights_only=True)["costs"]["output"]
    saved = {"names": names, "tokens": tokens, "runs": {}, "single": {}, "weights": (values.cpu(), keys.cpu())}
    for text, name in zip(tokens, names, strict=True):
        started = time.time()
        r = record(model, text.cuda(), args.draws)
        torch.cuda.empty_cache()
        print(f"{name}: recorded, {time.time() - started:.0f} s, {torch.cuda.max_memory_allocated() / 2**30:.0f} GiB", flush=True)
        with torch.no_grad():
            state = torch.zeros(r["q"].shape[1], 128, 128, device="cuda")
            exact = []
            for start in range(0, args.length, 8):
                output, old, write, key = block(lambda x: state @ x, r, slice(start, start + 8))
                state = state * old + write @ key.mT
                exact.append(output.permute(2, 0, 1))
            exact = torch.cat(exact)
            size = exact.square().sum((0, 2)).cpu()
            futures = {t: metric(f, args.ridge).half() for t, f in later_reads(r, True, 8)} if args.transcripts else None
            ways = {
                "energy": (8, None, None, None),
                "energy-every-token": (1, None, None, None),
                "keys": (8, None, on_keys, None),
                "values": (8, on_values, None, None),
                "both": (8, on_values, on_keys, None),
                "both-diagonal": (8, *diagonal, None),
                "future": (8, on_values, None, futures),
            }
            if not args.transcripts:
                ways = {way: ways[way] for way in ("energy", "both-diagonal")}
            for way, (period, a, b, f) in ways.items():
                for rank in RANKS:
                    started = time.time()
                    run = replay(r, exact, rank, period, a, b, f)
                    saved["runs"][name, way, rank] = run | {"size": size}
                    print(
                        f"  {way:20} rank {rank:2}: predicted KL {run['cost'][64:].sum(1).mean():.5f}, "
                        f"read error {(run['error'] / size).mean():.4f}, {time.time() - started:.0f} s",
                        flush=True,
                    )
            if args.transcripts:
                saved["single"][name] = single_cuts(r, args.length, [1023, 2047], on_values, on_keys)
        torch.save(saved, args.save)
        if eigh_failures:
            torch.save(eigh_failures, args.save + ".eigh")
            print(f"  the GPU eigensolver failed {len(eigh_failures)} times so far, first: {eigh_failures[0][0]}", flush=True)
        del r, exact, futures
    levels = {w8: uneven.allocate(file_cost, 16, uneven.ranks_for(8, w8)) for w8 in (False, True)}
    for (name, way, rank), run in saved["runs"].items():
        if rank == RANKS[0]:
            by_rank = [saved["runs"][name, way, x]["cost"][64:].mean(0) for x in RANKS]
            by_rank = torch.stack([*by_rank, torch.zeros(len(file_cost))])
            places = [torch.tensor([[*RANKS, uneven.DENSE].index(c) for c in x.tolist()]) for x in levels.values()]
            print(
                f"{name} {way:20} predicted KL at average 16: sizes 4, 8, full "
                + ", with 16 ".join(f"{by_rank.gather(0, i[None]).sum():.5f}" for i in places),
                flush=True,
            )


if __name__ == "__main__":
    main()
