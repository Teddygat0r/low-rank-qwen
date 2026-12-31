"""Measure what every recurrent state of a model loses at every rank, so that states can get uneven ranks.

    python -m lowrank_qwen.calibrate --model-path my-org/my-qwen3.5 --out my-ranks.pt
    python -m lowrank_qwen.calibrate --model-path my-org/my-qwen3.5 --texts my-texts.jsonl --out my-ranks.pt
    python -m lowrank_qwen.calibrate --model-path zai-org/GLM-5.3-Flash --check
    python -m lowrank_qwen.serve --model-path my-org/my-qwen3.5 --ranks my-ranks.pt

Qwen3.5 needs one GPU that holds the model, and 4 to 12 minutes. Kimi K3 and K3.1, Kimi Linear and GLM-5.3-Flash are read from disk one
layer at a time (`lowrank_qwen.layerwise`): one GPU is enough, whatever their size. `--check` then measures how far the
ranks move the output on other texts, and `--layers 5` does everything on the first 5 layers only, as a quick trial.
From Python: `calibrate(model_path, texts)`.

The file holds the cost of every state at every rank, not the ranks themselves: `uneven.allocate` picks
those when the server starts. So one calibration serves every average rank and every write-back period.
It has three costs `[states, 129]`, by state and rank, averaged over positions of the texts
(`output`: the geometric mean over the texts, see `average`):

* `output`: the change of the model's next-token distribution (KL divergence, in nats per token of
  text) that this error causes, to second order. The ranks are chosen by it. For a small error `d` of
  a head's output the divergence is half the mean of `(g . d)^2`, where `g` is the gradient of the
  log-probability of tokens drawn from the model itself (the Fisher information).
* `energy`: the share of the state's energy outside its strongest `rank` directions.
* `readout`: the error that this makes in the head's output, relative to that output.

A state is cut after token t and read by token t + 1, so that is how the errors are measured.

The texts decide which states count as important, so they should look like what the model will serve.
On Qwen3.5-4B, 9B and 27B, ranks chosen on chats alone do clearly worse on worked math, and the other way round.
"""

from __future__ import annotations

import argparse
import functools
import json
from collections.abc import Iterable
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig

from lowrank_qwen import layerwise, uneven
from lowrank_qwen.data import text_sequences
from lowrank_qwen.hf_reference import l2norm, linear_attention_layers, load_model
from lowrank_qwen.layerwise import suffix_sums

REASONING = Path(__file__).parent / "calibration" / "gsm8k_reasoning.jsonl"
"""Answers of the dense Qwen3.5-4B, in reasoning mode, to problems of the GSM8K test set: `prompt` and `response`."""


def check_model(config) -> None:
    """Raise if the model with this `transformers` configuration cannot be calibrated."""
    text = config.get_text_config()
    if text.model_type != "qwen3_5_text":
        raise ValueError(
            f"only dense models with the architecture of Qwen3.5 (qwen3_5_text) can be calibrated, not {text.model_type}"
        )
    if (text.linear_key_head_dim, text.linear_value_head_dim) != (128, 128):
        raise ValueError("uneven ranks need states of 128 x 128 numbers per head")


def reasoning_texts(
    tokenizer, count: int, length: int, qwen: bool = True, answers: Path = REASONING
) -> list[torch.Tensor]:
    """The answers in the file `answers` with their questions, joined to `count` texts of `length` tokens."""
    texts, ids = [], []
    for line in answers.read_text().splitlines():
        if len(texts) == count:
            break
        answer = json.loads(line)
        chat = [{"role": "user", "content": answer["prompt"]}]
        if qwen:
            text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            text += answer["response"] + "<|im_end|>\n"
        else:  # other models mark their thoughts in other ways, or leave them out of a finished answer
            said = answer["response"].replace("<think>", "").replace("</think>", "").strip()
            chat += [{"role": "assistant", "content": said}]
            text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=False)
        ids += tokenizer(text, add_special_tokens=False).input_ids
        while len(ids) >= length and len(texts) < count:
            texts.append(torch.tensor(ids[:length]))
            ids = [] if qwen else ids[length:]  # the shipped ranks for Qwen come from the starts of answers only
    if len(texts) < count:
        raise ValueError(f"the answers in {answers} only fill {len(texts)} texts of {length} tokens, not {count}")
    return texts


def default_texts(
    tokenizer, count: int, length: int, qwen: bool = True, answers: Path = REASONING
) -> list[torch.Tensor]:
    """What the shipped ranks were measured on: half long chats (UltraChat, downloaded), half worked math problems.

    `answers` replaces the shipped math answers, which are to problems of the GSM8K test set.
    """
    chats = text_sequences(tokenizer, "longchat", count - count // 2, length, seed=0, split="train")
    return [*chats, *reasoning_texts(tokenizer, count // 2, length, qwen, answers)]


def own_texts(tokenizer, texts: Iterable[str], count: int, length: int) -> list[torch.Tensor]:
    """The first `count` pieces of `length` tokens of `texts`, joined in order with an end-of-text token in between."""
    pieces, ids = [], []
    for text in texts:
        ids += [*tokenizer(text, add_special_tokens=False).input_ids, tokenizer.eos_token_id]
        while len(ids) >= length:
            pieces.append(torch.tensor(ids[:length]))
            ids = ids[length:]
            if len(pieces) == count:
                return pieces
    if not pieces:
        raise ValueError(f"the texts have {len(ids)} tokens together, at least {length} are needed")
    return pieces


def save_memory(model) -> None:
    """Have the backward pass compute every layer again instead of keeping all its numbers (146 GB for a text on the 27B)."""
    for layer in model.model.layers:
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)


def costs_of(model, tokens: torch.Tensor, every: int, draws: int = 1) -> dict[str, torch.Tensor]:
    """The three costs `[layers, heads, 129]` on one text, summed over the measured positions, and their number.

    `size` is what `readout` is relative to. `output` is estimated from `draws` random next tokens at every
    position. Only that part is random, and unlikely tokens with a large effect make it noisy.
    """
    layers = linear_attention_layers(model)
    seen, originals = {}, {i: layer.chunk_gated_delta_rule for i, layer in layers.items()}

    def recording(i):
        def rule(query, key, value, *, g, beta, **kwargs):
            output, state = originals[i](query, key, value, g=g, beta=beta, **kwargs)
            if i in seen:  # run again by the backward pass (`save_memory`); only the first output gets a gradient
                return output, state
            seen[i] = [x[0].detach() for x in (query, key, value, g, beta)] + [output]
            return output, state

        return rule

    for i, layer in layers.items():
        layer.chunk_gated_delta_rule = recording(i)
    # The weights need no gradient, so it has to start behind them.
    start = model.model.embed_tokens.register_forward_hook(lambda module, args, output: output.requires_grad_())
    try:
        logits = model(tokens[None], use_cache=False).logits[0].float()
        log_p = logits.log_softmax(-1)
        drawn = torch.multinomial(log_p.detach().exp(), draws, replacement=True)
        outputs = [seen[i][5] for i in layers]
        read_at = slice(every, len(tokens), every)  # the positions after the measured ones
        gradients = []  # of every draw: [positions, layers, heads, value]
        for draw in range(draws):
            score = log_p.gather(-1, drawn[:, draw, None]).sum()
            per_layer = torch.autograd.grad(score, outputs, retain_graph=draw < draws - 1)
            gradients.append(torch.stack([g[0, read_at] for g in per_layer], dim=1).double())
    finally:
        start.remove()
        for i, layer in layers.items():
            layer.chunk_gated_delta_rule = originals[i]
    del logits, log_p, outputs, per_layer, score
    gradients = torch.stack(gradients)

    with torch.no_grad():
        # All layers side by side: [tokens, layers, heads, ...].
        query, key, value, g, beta = (torch.stack([seen[i][n] for i in layers], dim=1).float() for n in range(5))
        output = torch.stack([seen[i][5][0].detach() for i in layers], dim=1).float()
        seen.clear()
        query, key, decay = l2norm(query) * query.shape[-1] ** -0.5, l2norm(key), g.exp()
        state = torch.zeros(*value.shape[1:], key.shape[-1], device=value.device)
        total = {name: 0.0 for name in ("energy", "readout", "output", "size")}
        count = 0
        for t in range(len(tokens) - 1):
            state *= decay[t, ..., None, None]
            write = beta[t, ..., None] * (value[t] - (state @ key[t, ..., None])[..., 0])
            state += write[..., None] * key[t, ..., None, :]
            if (t + 1) % every:
                continue
            energy, directions = torch.linalg.eigh(state.mT.double() @ state.double())
            energy, directions = energy.flip(-1).clamp_min(0), directions.flip(-1)
            # What the next token reads from each direction, and how that moves the model's output.
            read = (directions.mT @ query[t + 1, ..., None].double())[..., 0] * decay[t + 1, ..., None]
            pull = ((state.double() @ directions).mT @ gradients[:, count, ..., None])[..., 0]  # [draws, ...]
            total["energy"] += suffix_sums(energy) / energy.sum(-1, keepdim=True).clamp_min(1e-30)
            total["readout"] += suffix_sums(energy * read.square())
            total["output"] += suffix_sums(pull * read).square().mean(0) / 2
            total["size"] += output[t + 1].double().square().sum(-1)
            count += 1
    return total | {"count": count}


def average(results: list[dict]) -> dict[str, torch.Tensor]:
    """The three costs `[states, 129]` over all texts, from what `costs_of` returned for each.

    `output` is the geometric mean over the texts. It is a second-order estimate, which can be absurdly large at
    single positions (31,000 nats once on the 4B, 99% of the sum over 24 texts), and an ordinary mean would then
    choose the ranks for that position alone: on held-out text the 4B drifted 2 to 3 times as far from dense.
    """
    total = {k: torch.stack([torch.as_tensor(r[k]) for r in results]).sum(0) for k in results[0]}
    costs = {
        "energy": total["energy"] / total["count"],
        "readout": total["readout"] / total["size"].clamp_min(1e-30)[..., None],
        "output": torch.stack([r["output"] / r["count"] + 1e-12 for r in results]).log().mean(0).exp(),
    }
    return {k: v.reshape(-1, v.shape[-1]) for k, v in costs.items()}


def calibrate(
    model_path: str,
    texts: Iterable[str] | None = None,
    out: str | Path | None = None,
    *,
    count: int = 24,
    length: int = 4096,
    every: int = 64,
    draws: int = 4,
    seed: int = 0,
    layers: int | None = None,
    trust_remote_code: bool = False,
) -> Path:
    """Measure the costs of the model at `model_path` (a folder or a Hugging Face name) and return the file they are in.

    `texts` should resemble what the model will serve; without them, `default_texts` are used. At most
    `count` pieces of `length` tokens are read, and the states are looked at after every `every` tokens.
    More `draws` (see `costs_of`) make the result depend less on `seed` and take longer.
    `out` is `artifacts/ranks/<model>.pt` unless given, where `lowrank_qwen.serve` finds it by itself.
    `layers` cuts a model with KDA states after so many layers. Such ranks only fit a checkpoint that was cut the same way
    (`scripts/cut_model.py`). `trust_remote_code` lets Kimi's tokenizer run, which is Python code in the model's repository.
    """
    if length <= every:
        raise ValueError(f"texts of {length} tokens have no position to measure every {every} tokens")
    out = Path(out) if out else uneven.calibrated_file(model_path)
    kda = layerwise.read_config(model_path).get("model_type") in layerwise.KDA_MODELS
    if kda:
        tokenizer, model = (
            layerwise.load_tokenizer(model_path, trust_remote_code),
            layerwise.open_model(model_path, layers),
        )
    else:
        if layers:
            raise ValueError("only models with KDA states can be cut after some layers")
        check_model(AutoConfig.from_pretrained(model_path))
        model, tokenizer = load_model(model_path)
        model.requires_grad_(False)
        save_memory(model)
    pieces = own_texts(tokenizer, texts, count, length) if texts else default_texts(tokenizer, count, length, not kda)
    if kda:
        results = layerwise.measure(model, pieces, every, draws, seed)
    else:
        results = []
        for n, piece in enumerate(pieces):
            torch.manual_seed(1000 * seed + n)  # for the tokens that `costs_of` draws
            result = costs_of(model, piece.to(model.device), every, draws)
            results.append({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in result.items()})
            print(f"text {n + 1} of {len(pieces)} done", flush=True)
    costs = {k: v.float() for k, v in average(results).items()}
    out.parent.mkdir(parents=True, exist_ok=True)
    saved = {"costs": costs, "model": str(model_path), "texts": len(pieces), "length": length}
    torch.save(saved | ({"layers": model.layers} if kda else {}), out)
    return out


def check(
    model_path: str,
    ranks: str | Path,
    *,
    count: int = 4,
    length: int = 2048,
    period: int = 8,
    trust_remote_code: bool = False,
) -> dict[str, torch.Tensor]:
    """How far low-rank states move the output of a model with KDA states: KL divergence in nats per token.

    Returns `[texts]` for the ranks in the file `ranks` at averages of 16 and 12, and for rank 16 everywhere, on
    `count` held-out chats and as many held-out math texts. States are cut back every `period` tokens from the first
    token on, by the best cut there is. The server's faster cut and its 16-bit numbers come on top of that.
    """
    from lowrank_qwen.kda_reference import cut_every

    saved = torch.load(ranks, weights_only=True)
    model, tokenizer = (
        layerwise.open_model(model_path, saved["layers"]),
        layerwise.load_tokenizer(model_path, trust_remote_code),
    )
    shape, cost = (len(model.kda_layers), model.heads), saved["costs"]["output"]
    columns = {f"average {n}": uneven.allocate(cost, n).view(shape) for n in (16, 12)}
    columns["rank 16 everywhere"] = torch.full(shape, 16)
    texts = [t for kind in ("longchat", "gsm8k") for t in text_sequences(tokenizer, kind, count, length, 1, "test")]
    return layerwise.drift(model, texts, {name: cut_every(period, ranks) for name, ranks in columns.items()})


def summary(path: str | Path) -> str:
    """What the costs in `path` lead to: the estimated change of the output, and how many states get which rank."""
    cost = torch.load(path, weights_only=True)["costs"]["output"].double()
    lines = [
        f"estimated change of the output on a typical text, in nats per token: {cost[:, 16].sum():.4f} with rank 16 everywhere"
    ]
    for columns in (16, 12):
        chosen = uneven.allocate(cost, columns)
        low = chosen != uneven.DENSE
        states = ", ".join(f"{(chosen == rank).sum()} at rank {rank}" for rank in uneven.RANKS)
        error = cost[low].gather(1, chosen[low][:, None]).sum()
        lines.append(f"  {error:.4f} at average {columns}: {states}, {(~low).sum()} dense")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-path", required=True, help="a folder or a Hugging Face name")
    parser.add_argument("--texts", type=Path, help='a file with one {"text": ...} per line; default: chats and math')
    parser.add_argument("--out", type=Path, help="default: artifacts/ranks/<model>.pt")
    parser.add_argument("--count", type=int, default=24, help="pieces of text to read, at most")
    parser.add_argument("--length", type=int, default=4096, help="tokens per piece")
    parser.add_argument("--layers", type=int, help="Kimi and GLM: use only the first layers, for a quick trial")
    parser.add_argument(
        "--trust-remote-code", action="store_true", help="Kimi: run the tokenizer that comes with the model"
    )
    parser.add_argument(
        "--check", action="store_true", help="Kimi and GLM: measure the drift from the dense model afterwards"
    )
    args = parser.parse_args()
    try:
        texts = [json.loads(line)["text"] for line in args.texts.read_text().splitlines()] if args.texts else None
        if texts == []:
            raise ValueError(f"{args.texts} is empty")
        if args.check and layerwise.read_config(args.model_path).get("model_type") not in layerwise.KDA_MODELS:
            raise ValueError("--check is only built for Kimi and GLM")
        size = {"count": args.count, "length": args.length, "layers": args.layers}
        path = calibrate(args.model_path, texts, args.out, **size, trust_remote_code=args.trust_remote_code)
    except (ValueError, KeyError, OSError) as error:
        parser.error(f"{type(error).__name__}: {error}")
    print(summary(path))
    if args.check:
        print("drift from the dense model on held-out texts, KL divergence in nats per token:")
        for name, drift in check(args.model_path, path, trust_remote_code=args.trust_remote_code).items():
            error = drift.std() / len(drift) ** 0.5
            print(f"  {drift.mean():.4f} ± {error:.4f} with {name}")
    print(f"wrote {path}; use it with: python -m lowrank_qwen.serve --model-path {args.model_path} --ranks {path}")


if __name__ == "__main__":
    main()
