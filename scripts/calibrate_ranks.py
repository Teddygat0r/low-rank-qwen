"""Measure how much each recurrent state loses at every rank, to give states uneven ranks. (needs one GPU)

    python scripts/calibrate_ranks.py --model Qwen/Qwen3.5-27B  # all texts on one GPU
    python scripts/calibrate_ranks.py --model Qwen/Qwen3.5-27B --merge  # needs no GPU

Half of the texts are answers of the uncompressed Qwen3.5-4B, for every model. If they are missing, the script stops and
says how to make them. With several GPUs, on Slurm:

    for part in 0 1 2 3; do  # side by side, a few minutes each; the 27B takes 12 seconds per text
        sbatch -p background --time=00:12:00 slurm/python.sbatch scripts/calibrate_ranks.py --part $part/4
    done
    python scripts/calibrate_ranks.py --merge  # when all have ended; needs no GPU

Writes `artifacts/ranks/<model>.pt` with three costs `[states, 129]`, by state and rank, averaged over
positions of the texts (`uneven.cost_file` takes this file before the one that the package ships):

* `energy`: the share of the state's energy outside its strongest `rank` directions.
* `readout`: the error that this makes in the head's output, relative to that output.
* `output`: the change of the model's next-token distribution (KL divergence, in nats per token of
  text) that this error causes, to second order. For a small error `d` of a head's output the
  divergence is half the mean of `(g . d)^2`, where `g` is the gradient of the log-probability of
  tokens drawn from the model itself (the Fisher information).

A state is cut after token t and read by token t + 1, so that is how the errors are measured.
"""

import argparse
import functools
import json
import random
from pathlib import Path

import torch
from torch.utils.checkpoint import checkpoint

from lowrank_qwen import uneven
from lowrank_qwen.data import text_sequences
from lowrank_qwen.hf_reference import l2norm, linear_attention_layers, load_model

ANSWERS = Path("results/gsm8k-think/dense.json")

HOW_TO_ANSWER = f"""{ANSWERS} is missing: 1,000 GSM8K answers of the uncompressed Qwen3.5-4B, in reasoning mode.
Half of the calibration texts are made of them, whichever model is calibrated. To make them, start this server:

    uv run python -m sglang.launch_server --model-path Qwen/Qwen3.5-4B --disable-radix-cache --port 30000

When it is ready, run this in another shell, in this folder. It takes about 5 minutes on an H200. Then stop the server.

    uv run python scripts/bench.py --port 30000 --label dense gsm8k-think:1000
"""


def worked_answers() -> list[dict]:
    """The dense 4B's answers to GSM8K in reasoning mode, as `scripts/bench.py` saved them."""
    if not ANSWERS.is_file():
        raise SystemExit(HOW_TO_ANSWER)
    return json.loads(ANSWERS.read_text())["problems"]


def reasoning_texts(tokenizer, answers: list[dict], count: int, length: int) -> list[torch.Tensor]:
    """Worked GSM8K answers joined to texts of `length` tokens."""
    from lowrank_qwen.data import BENCHMARKS

    prompts = {p.id: p.prompt for p in BENCHMARKS["gsm8k-think"](1000).problems}
    random.Random(0).shuffle(answers)
    texts, ids = [], []
    for answer in answers:
        chat = [{"role": "user", "content": prompts[answer["id"]]}]
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids += tokenizer(text + answer["response"] + "<|im_end|>\n", add_special_tokens=False).input_ids
        if len(ids) >= length:
            texts.append(torch.tensor(ids[:length]))
            ids = []
        if len(texts) == count:
            return texts
    raise ValueError(f"only {len(texts)} texts")


def suffix_sums(x: torch.Tensor) -> torch.Tensor:
    """What is left from every position on: `[..., n]` to `[..., n + 1]`, the last being 0."""
    return torch.nn.functional.pad(x.flip(-1).cumsum(-1).flip(-1), (0, 1))


def save_memory(model) -> None:
    """Have the backward pass compute every layer again: keeping all numbers would take 146 GB for a text on the 27B."""
    for layer in model.model.layers:
        layer.forward = functools.partial(checkpoint, layer.forward, use_reentrant=False)


def costs_of(model, tokens: torch.Tensor, every: int) -> dict[str, torch.Tensor]:
    """The three costs `[layers, heads, 129]` on one text, summed over the measured positions, and their number."""
    layers = linear_attention_layers(model)
    seen, originals = {}, {i: layer.chunk_gated_delta_rule for i, layer in layers.items()}

    def recording(i):
        def rule(query, key, value, *, g, beta, **kwargs):
            output, state = originals[i](query, key, value, g=g, beta=beta, **kwargs)
            if i in seen:  # run again by the backward pass (`save_memory`); only the first output gets a gradient
                return output, state
            output.retain_grad()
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
        drawn = torch.multinomial(log_p.detach().exp(), 1)
        log_p.gather(-1, drawn).sum().backward()
    finally:
        start.remove()
        for i, layer in layers.items():
            layer.chunk_gated_delta_rule = originals[i]
    del logits, log_p

    with torch.no_grad():
        # All layers side by side: [tokens, layers, heads, ...].
        query, key, value, g, beta = (torch.stack([seen[i][n] for i in layers], dim=1).float() for n in range(5))
        output = torch.stack([seen[i][5][0].detach() for i in layers], dim=1).float()
        gradient = torch.stack([seen[i][5].grad[0] for i in layers], dim=1).float()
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
            pull = ((state.double() @ directions).mT @ gradient[t + 1, ..., None].double())[..., 0]
            total["energy"] += suffix_sums(energy) / energy.sum(-1, keepdim=True).clamp_min(1e-30)
            total["readout"] += suffix_sums(energy * read.square())
            total["output"] += suffix_sums(pull * read).square() / 2
            total["size"] += output[t + 1].double().square().sum(-1)
            count += 1
    return total | {"count": count}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--texts", type=int, default=12, help="of each kind: long chats and worked math problems")
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--every", type=int, default=64)
    parser.add_argument("--part", default="0/1", help="K/N: only every N-th text, starting with text K")
    parser.add_argument("--merge", action="store_true", help="average the texts that all parts have measured")
    args = parser.parse_args()

    path = uneven.calibrated_file(args.model)
    if args.merge:
        merge(path)
        return
    answers = worked_answers()  # before the model, which takes long to load
    torch.manual_seed(0)
    model, tokenizer = load_model(args.model)
    model.requires_grad_(False)
    save_memory(model)
    texts = list(text_sequences(tokenizer, "longchat", args.texts, args.length, seed=0, split="train"))
    texts += reasoning_texts(tokenizer, answers, args.texts, args.length)
    part, parts = map(int, args.part.split("/"))
    path.with_suffix("").mkdir(parents=True, exist_ok=True)
    for n in range(part, len(texts), parts):
        result = costs_of(model, texts[n].cuda(), args.every)
        result = {k: v.flatten(0, 1).cpu() if isinstance(v, torch.Tensor) else v for k, v in result.items()}
        torch.save(result, path.with_suffix("") / f"text-{n:02d}.pt")
        cost = result["output"] / result["count"]
        print(
            f"text {n}: predicted KL at rank 16 everywhere {cost[:, 16].sum():.4f}, rank 8 {cost[:, 8].sum():.4f}",
            flush=True,
        )


def merge(path: Path) -> None:
    texts = [torch.load(f) for f in sorted(path.with_suffix("").glob("text-*.pt"))]
    total = {k: torch.stack([torch.as_tensor(x[k]) for x in texts]) for k in texts[0]}  # [texts, ...]
    count = total["count"].sum()
    costs = {
        "energy": total["energy"].sum(0) / count,
        "readout": total["readout"].sum(0) / total["size"].sum(0).clamp_min(1e-30)[:, None],
        "output": total["output"].sum(0) / count,
    }
    torch.save({"costs": costs, "per_text": total}, path)
    print(f"wrote {path}: {len(texts)} texts, {count} positions")
    if (uneven.SHIPPED / path.name).is_file():
        print("In this folder, lowrank_qwen.serve now takes it instead of the package's tested ranks. Delete it to go back.")


if __name__ == "__main__":
    main()
