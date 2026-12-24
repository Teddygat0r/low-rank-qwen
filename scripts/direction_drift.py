"""How a state's strongest directions change over a very long text, and where per-token tracking loses them. (needs one GPU)

    sbatch -p background --time=00:20:00 slurm/python.sbatch scripts/direction_drift.py --length 100000

The dense model reads one long text once. Its layer inputs are then replayed into

* the dense state, whose strongest directions (singular vectors) are the truth, and
* low-rank states that follow it token by token, as in the server.

Every low-rank state sees the inputs of the dense model, so its error is its own and does not come
from earlier layers. Three questions:

1. How fast do the strongest directions change? (overlap of the subspace now and D tokens ago)
2. Is the error made by single tokens, or does it build up? Some low-rank states are set back to
   the best fit of the dense state 1, 16, 256 or 4096 tokens before each measurement.
3. Which directions are missed, and were they built by one large write or by many small ones? A
   direction built by many small writes can be dropped again and again before it gets strong.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

from lowrank_qwen import adaptive
from lowrank_qwen.adaptive import AdaptiveState

AGES = (1, 16, 256, 4096)
TOP = 16  # directions followed


@dataclass
class Inputs:
    """What the recurrent states of all layers are fed: time first, then layers."""

    mixed: torch.Tensor  # [tokens, layers, (2 * key_heads + heads) * dim]: queries, keys, values
    a: torch.Tensor  # [tokens, layers, heads], decay = exp(-softplus(a))
    b: torch.Tensor  # [tokens, layers, heads], write strength = sigmoid(b)
    key_heads: int
    dim: int

    def token(self, t: int):
        """Normalised queries and keys, values, decay and write strength of one token, `[layers, heads, ...]`."""
        layers, heads = self.a.shape[1:]
        x = self.mixed[t].float().view(layers, 2 * self.key_heads + heads, self.dim)
        q, k, v = x.split([self.key_heads, self.key_heads, heads], dim=1)
        q, k = (l2norm(y).repeat_interleave(heads // self.key_heads, dim=1) for y in (q, k))
        # The formula of the kernels, so that the dense and the low-rank states forget exactly alike.
        return q * self.dim**-0.5, k, v, (-(1 + self.a[t].exp()).log()).exp(), self.b[t].sigmoid()


@torch.no_grad()
def record(model, tokens: torch.Tensor) -> Inputs:
    from lowrank_qwen.hf_reference import linear_attention_layers

    layers = linear_attention_layers(model)
    first = next(iter(layers.values()))
    key_heads, heads, dim = first.num_k_heads, first.num_v_heads, first.head_v_dim
    length = tokens.shape[1]
    mixed = torch.empty(length, len(layers), (2 * key_heads + heads) * dim, dtype=torch.bfloat16, device="cuda")
    a, b = (torch.empty(length, len(layers), heads, device="cuda") for _ in range(2))
    originals = {i: layer.chunk_gated_delta_rule for i, layer in layers.items()}

    def recording(position, original):
        def rule(query, key, value, *, g, beta, **kwargs):
            repeat = query.shape[2] // key_heads
            parts = (query[0, :, ::repeat], key[0, :, ::repeat], value[0])
            mixed[:, position] = torch.cat(parts, dim=1).flatten(1)
            a[:, position] = torch.expm1(-g[0].float()).log()
            b[:, position] = beta[0].float().logit()
            return original(query, key, value, g=g, beta=beta, **kwargs)

        return rule

    for position, (i, layer) in enumerate(layers.items()):
        layer.chunk_gated_delta_rule = recording(position, originals[i])
    model.model(tokens, use_cache=False)
    for i, layer in layers.items():
        layer.chunk_gated_delta_rule = originals[i]
    return Inputs(mixed, a, b, key_heads, dim)


class Tracker:
    """Low-rank states of all layers. With `age`, set back to the dense states `age` tokens before a measurement."""

    def __init__(self, name: str, inputs: Inputs, age: int | None = None):
        self.config, self.inputs, self.age = AdaptiveState.parse(name), inputs, age
        layers, heads = inputs.a.shape[1:]
        device = inputs.a.device
        self.pool = torch.zeros(
            layers, heads, 2 * inputs.dim, self.config.columns, device=device, dtype=self.config.dtype
        )
        self.slots = torch.arange(layers, device=device, dtype=torch.int32)
        self.zeros = torch.zeros(heads, device=device)
        self.output = torch.empty(layers, heads, inputs.dim, device=device)

    @property
    def name(self) -> str:
        return self.config.name.removeprefix("adaptive-") + ("" if self.age is None else f", reset {self.age} ago")

    def factors(self):
        rank = self.config.rank
        return self.pool[..., : self.inputs.dim, :rank].float(), self.pool[..., self.inputs.dim :, :rank].float()

    def reset(self, state: torch.Tensor, directions: torch.Tensor) -> None:
        right = directions[..., : self.config.rank]
        self._store(state @ right, right)

    def _store(self, left, right):
        factors = torch.cat([left, right], dim=-2)
        self.pool[..., : self.config.rank] = adaptive.round_factors(factors, self.config.dtype).to(self.config.dtype)

    def step(self, t: int) -> None:
        turn = t if self.config.repairs_in_turn else None
        if self.pool.is_cuda:
            from lowrank_qwen.sglang_adaptive import kernels

            x, config = self.inputs, self.config
            turn = None if turn is None else torch.tensor([t], device="cuda", dtype=torch.int32)
            kernels.step(
                *(x.mixed[t], x.a[t], x.b[t], self.zeros, self.zeros, self.pool, self.slots, self.output),
                *(x.key_heads, config.rule, turn, config.rank < config.columns),
            )
        else:
            self.output, left, right = adaptive.step(
                *self.factors(), *self.inputs.token(t), rule=self.config.rule, turn=turn
            )
            self._store(left, right)


def strongest(state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Energies (squared singular values) and key-side directions of dense states, strongest first."""
    energy, directions = torch.linalg.eigh((state.mT.double() @ state.double()))
    return energy.flip(-1).clamp_min(0).float(), directions.flip(-1).float()


def how_built(inputs: Inputs, writes: torch.Tensor, state, directions, t: int):
    """How the tokens up to `t` built each direction: `[layers, heads, directions]` each of

    the number of tokens that share the work (1 for a single write, n for n equal ones), their mean
    age in tokens, and the relative error of adding all contributions up again.
    """
    results = []
    layers, heads = inputs.a.shape[1:]
    kh, dim = inputs.key_heads, inputs.dim
    for layer in range(layers):
        keys = l2norm(inputs.mixed[: t + 1, layer, kh * dim : 2 * kh * dim].float().view(t + 1, kh, dim))
        along = torch.einsum("thk,hki->thi", keys.repeat_interleave(heads // kh, dim=1), directions[layer])
        built = state[layer] @ directions[layer]  # [heads, value_dim, i], length: the singular value
        size = built.norm(dim=-2).clamp_min(1e-30)
        log_decay = -(1 + inputs.a[: t + 1, layer].exp()).log().double()
        kept = (log_decay.sum(0) - log_decay.cumsum(0)).exp().float()  # of a write at each token, until now
        share = along * torch.einsum("thv,hvi->thi", writes[: t + 1, layer].float(), built / size[:, None])
        share *= kept[..., None]
        size_of = share.abs().sum(0).clamp_min(1e-30)
        tokens = size_of**2 / share.square().sum(0).clamp_min(1e-30)
        ago = torch.arange(t, -1, -1, device=share.device, dtype=torch.float32)
        age = torch.einsum("thi,t->hi", share.abs(), ago) / size_of
        results.append(torch.stack([tokens, age, (share.sum(0) - size).abs() / size]))
    return torch.stack(results, dim=1)


@torch.no_grad()
def study(inputs: Inputs, names: list[str], every: int = 512, window: int = 4096) -> dict:
    """Replay the inputs; measure every `every` tokens, and the reset states and histories every `window`."""
    length, layers, heads = inputs.a.shape
    device = inputs.a.device
    state = torch.zeros(layers, heads, inputs.dim, inputs.dim, device=device)
    writes = torch.empty(length, layers, heads, inputs.dim, dtype=torch.bfloat16, device=device)
    trackers = [Tracker(name, inputs) for name in names]
    trackers += [Tracker(name, inputs, age) for name in names for age in AGES if age <= window]
    out = {"positions": [], "windows": [], "directions": [], "best": {}, "error": {}, "readout": {}, "capture": {}}
    out["built"] = []

    for t in range(length):
        left_in_window = window - t % window  # tokens until the next measurement, this one included
        due = [x for x in trackers if x.age == left_in_window]
        if due:
            _, directions = strongest(state)
            for tracker in due:
                tracker.reset(state, directions)

        query, key, value, decay, beta = inputs.token(t)
        state *= decay[..., None, None]
        write = beta[..., None] * (value - (state @ key[..., None])[..., 0])
        state += write[..., None] * key[..., None, :]
        writes[t] = write
        for tracker in trackers:
            if tracker.age is None or tracker.age >= left_in_window:
                tracker.step(t)

        if (t + 1) % every:
            continue
        at_window = (t + 1) % window == 0
        energy, directions = strongest(state)
        total = energy.sum(-1).clamp_min(1e-30)
        output = (state @ query[..., None])[..., 0]
        out["positions"].append(t + 1)
        out["directions"].append(directions[..., :TOP].clone())
        for rank in {tracker.config.rank for tracker in trackers}:
            out["best"].setdefault(rank, []).append((energy[..., rank:].sum(-1) / total).sqrt())
        for tracker in trackers:
            if tracker.age is not None and not at_window:
                continue
            left, right = tracker.factors()
            error = (left @ right.mT - state).flatten(-2).norm(dim=-1) / total.sqrt()
            readout = (tracker.output.float() - output).norm(dim=-1) / output.norm(dim=-1).clamp_min(1e-30)
            capture = (right.mT @ directions[..., :TOP]).square().sum(-2)
            for kind, x in (("error", error), ("readout", readout), ("capture", capture)):
                out[kind].setdefault(tracker.name, []).append(x)
        if at_window:
            out["windows"].append(t + 1)
            out["built"].append(how_built(inputs, writes, state, directions[..., :TOP], t))
    for kind, x in out.items():
        if isinstance(x, dict):
            out[kind] = {k: torch.stack(v).cpu() for k, v in x.items()}
        elif x and isinstance(x[0], torch.Tensor):
            out[kind] = torch.stack(x).cpu()
    return out


def report(out: dict, names: list[str], every: int) -> None:
    def quantiles(x: torch.Tensor) -> str:
        x = x.flatten().double()
        x = x[torch.randperm(len(x))[:1_000_000]]
        return " / ".join(f"{q:.3g}" for q in x.quantile(torch.tensor([0.1, 0.5, 0.9], dtype=torch.double)).tolist())

    positions = torch.tensor(out["positions"])
    eighths = [c for c in torch.arange(len(positions)).chunk(8) if len(c)]
    print("\n## 1. How fast the strongest directions change\n")
    print("Share of the subspace now that was already in the subspace D tokens ago (10% / median / 90% of heads)\n")
    print("| D | " + " | ".join(f"top {r}" for r in (4, 8, 16)) + " |\n|---:|" + "---:|" * 3)
    directions = out["directions"]
    lag = 1
    while lag < len(positions):
        cells = []
        for rank in (4, 8, 16):
            now, before = directions[lag:, ..., :rank], directions[:-lag, ..., :rank]
            cells.append(quantiles((before.mT @ now).square().sum((-1, -2)) / rank))
        print(f"| {lag * every} | " + " | ".join(cells) + " |")
        lag *= 4

    print("\n## 2. State error, relative to the state (mean over heads and positions)\n")
    print("| state | " + " | ".join(f"up to {positions[c[-1]]}" for c in eighths) + " | all | readout error |")
    print("|---|" + "---:|" * (len(eighths) + 2))
    for rank, x in sorted(out["best"].items(), reverse=True):
        cells = [f"{x[c].mean():.4f}" for c in eighths]
        print(f"| best possible at rank {rank} | " + " | ".join(cells) + f" | {x.mean():.4f} | |")
    for name in names:
        name = name.removeprefix("adaptive-")
        x = out["error"][name]
        cells = [f"{x[c].mean():.4f}" for c in eighths]
        print(f"| {name} | " + " | ".join(cells) + f" | {x.mean():.4f} | {out['readout'][name].median():.4f} |")
    at_windows = torch.tensor([p in set(out["windows"]) for p in out["positions"]])
    print("\nAt the ends of the windows only, by the tokens since the state was last exact:\n")
    print(
        "| state | best possible | "
        + " | ".join(str(a) for a in AGES)
        + " | never |\n|---|"
        + "---:|" * (len(AGES) + 2)
    )
    for name in names:
        rank, name = AdaptiveState.parse(name).rank, name.removeprefix("adaptive-")
        cells = [out["best"][rank][at_windows]]
        cells += [
            out["error"][f"{name}, reset {age} ago"] for age in AGES if f"{name}, reset {age} ago" in out["error"]
        ]
        cells += [out["error"][name][at_windows]]
        print(f"| {name} | " + " | ".join(f"{x.mean():.4f}" for x in cells) + " |")

    print("\n## 3. Directions the low-rank state misses (holds less than half of), and how they were built\n")
    print("Tokens that share the work and their mean age: 10% / median / 90%\n")
    print("| state | direction | missed | tokens, held | tokens, missed | age, held | age, missed |")
    print("|---|---|---:|---:|---:|---:|---:|")
    tokens, age, check = out["built"].unbind(1)
    for name in names:
        rank, name = AdaptiveState.parse(name).rank, name.removeprefix("adaptive-")
        missed = out["capture"][name][at_windows] < 0.5
        for group in (slice(0, 1), slice(1, 4), slice(4, 8), slice(8, 16)):
            if group.start >= rank:
                continue
            m = missed[..., group]
            cells = [quantiles(x[..., group][s]) if s.any() else "" for x in (tokens, age) for s in (~m, m)]
            print(
                f"| {name} | {group.start + 1} to {min(group.stop, rank)} | {m.float().mean():.1%} | "
                + " | ".join(cells)
                + " |"
            )
    print(
        f"\n(Check: contributions of all tokens add up to the direction's strength within {check.median():.1e}, median.)"
    )


def long_text(tokenizer, answers: Path, length: int) -> torch.Tensor:
    """Real reasoning: the longest finished answer in a result file, then more of them as further chat turns."""
    from lowrank_qwen.data import BENCHMARKS

    prompts = {p.id: p.prompt for p in BENCHMARKS["hmmt"](33).problems}
    finished = [p for p in json.loads(answers.read_text())["problems"] if p["finish_reason"] == "stop"]
    finished.sort(key=lambda p: -p["completion_tokens"])
    ids, used = [], set()
    for p in finished:
        problem = p["id"].split("/")[0]
        if problem in used:
            continue
        used.add(problem)
        chat = [{"role": "user", "content": prompts[p["id"]]}]
        text = tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids += tokenizer(text + p["response"] + "<|im_end|>\n", add_special_tokens=False).input_ids
        print(f"problem {p['id']}: text up to token {len(ids)}", flush=True)
        if len(ids) >= length:
            return torch.tensor([ids[:length]])
    raise ValueError(f"only {len(ids)} tokens of finished answers")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--length", type=int, default=100_000)
    parser.add_argument("--every", type=int, default=512)
    parser.add_argument("--window", type=int, default=4096)
    parser.add_argument(
        "--formats", nargs="+", default=[f"adaptive-r{r}-rebasis{b}" for r in (16, 8) for b in ("", "-bf16")]
    )
    args = parser.parse_args()
    from lowrank_qwen.hf_reference import load_model

    name = args.model.split("/")[-1]
    model, tokenizer = load_model(args.model)
    tokens = long_text(tokenizer, Path(f"results/compare/{name}/hmmt/dense.json"), args.length).cuda()
    inputs = record(model, tokens)
    del model
    torch.cuda.empty_cache()
    out = study(inputs, args.formats, args.every, args.window)
    path = Path(f"results/direction_drift/{name}-{args.length}.pt")
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, path)
    print(f"# {name}, one text of {args.length} tokens, {inputs.a.shape[1]} layers x {inputs.a.shape[2]} heads")
    report(out, args.formats, args.every)


if __name__ == "__main__":
    main()
