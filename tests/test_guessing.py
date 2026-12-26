"""Guessed tokens on low-rank states (`sglang_adaptive.guessing`) against one token at a time. Needs a GPU."""

import pytest
import torch

from lowrank_qwen import adaptive, uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

KEY_HEADS, HEADS, DIM, LAYERS, SLOTS, TOKENS, PERIOD = 16, 32, 128, 2, 40, 4, 8
ALL_LAYERS = slice(0, LAYERS)
CUDA = {"bf16 cuda", "bf16 cuda 27B", "int8 cuda", "int8 cuda 27B", "bf16 cuda w12", "int8 cuda w12"}


@pytest.fixture(params=["fp32", "bf16", *sorted(CUDA)])
def kind(request, monkeypatch):
    """Number format, kernels and number of heads. The CUDA kernels take 16-bit inputs, as the server has them."""
    use(request.param, monkeypatch)
    return request.param


def use(kind, monkeypatch):
    from lowrank_qwen.sglang_adaptive import cuda

    monkeypatch.setattr(cuda, "ENABLED", frozenset(["decode", "fold"] if kind in CUDA else []))
    monkeypatch.setitem(globals(), "HEADS", 48 if "27B" in kind else 32)
    monkeypatch.setitem(globals(), "PERIOD", 12 if "w12" in kind else 8)


def normalised(x):  # to one per value head, as the model does it
    x = x.double().repeat_interleave(HEADS // KEY_HEADS, dim=1)
    return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()


def distance(x, y):
    return ((x.double() - y.double()).norm() / y.double().norm()).item()


def random(*shape):
    return torch.randn(*shape, device="cuda")


class Text:
    """What the layers get for random tokens. The keys of a head have `directions` directions, or any if it is None."""

    def __init__(self, directions, dtype=torch.float32):
        self.dtype = dtype
        self.basis = None if directions is None else random(LAYERS, KEY_HEADS, directions, DIM)
        # Heads that forget almost nothing, and heads that forget almost everything at every token.
        self.A_log, self.dt_bias = torch.linspace(-8, 3, HEADS, device="cuda"), torch.zeros(HEADS, device="cuda")

    def right(self, layer, *shape):
        """`[*shape, KEY_HEADS, DIM]`"""
        if self.basis is None:
            return random(*shape, KEY_HEADS, DIM)
        return torch.einsum("...hd,hdk->...hk", random(*shape, KEY_HEADS, self.basis.shape[2]), self.basis[layer])

    def prompt(self, requests):
        """Dense states `[LAYERS, requests, HEADS, DIM, DIM]`, `write key^T` summed over 6 tokens."""
        keys = torch.stack([self.right(layer, requests, 6) for layer in range(LAYERS)]) / DIM**0.5
        keys = keys.repeat_interleave(HEADS // KEY_HEADS, dim=3)
        return torch.einsum("lrthv,lrthk->lrhvk", random(LAYERS, requests, 6, HEADS, DIM), keys)

    def tokens(self, layer, count):
        """Queries, keys, values, `a` and `b` of `count` tokens. The first three are views of one tensor."""
        vectors = random(count, KEY_HEADS, DIM), self.right(layer, count), random(count, HEADS, DIM)
        mixed = torch.cat([x.flatten(1) for x in vectors], dim=1).to(self.dtype)
        vectors = mixed.view(count, -1, DIM).split([KEY_HEADS, KEY_HEADS, HEADS], dim=1)
        return *vectors, *(2 * random(2, count, HEADS)).to(self.dtype)

    def check(self, store, layer, inputs, slots):
        """`store.check` as the server calls it: the outputs `[requests, TOKENS, HEADS, DIM]`."""
        from lowrank_qwen.sglang_states import side_by_side

        mixed = side_by_side(*inputs[:3])
        assert mixed.data_ptr() == inputs[0].data_ptr()  # not a copy
        out = torch.full((len(mixed), HEADS, DIM), float("nan"), device="cuda", dtype=self.dtype)
        store.check(layer, mixed, *inputs[3:], self.A_log, self.dt_bias, slots, out)
        return out.view(len(slots), TOKENS, HEADS, DIM)

    def exact(self, state, q, k, v, a, b):
        """One token in float64 on `state` `[requests, HEADS, DIM, DIM]`: the output and the new state."""
        decay = (-self.A_log.double().exp() * torch.nn.functional.softplus(a.double() + self.dt_bias)).exp()
        output, state = adaptive.dense_step(
            state, normalised(q) * DIM**-0.5, normalised(k), v.double(), decay, b.double().sigmoid()
        )
        return output, state


def make_stores(kind="fp32"):
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore
    from lowrank_qwen.sglang_adaptive.guessing import GuessingStore

    sizes = torch.tensor([4, 8, 16, uneven.DENSE, 4, 8, 16, 4] * (HEADS // 8))
    columns = torch.stack([sizes, sizes.flip(0)])
    int8, dtype = "int8" in kind, torch.float32 if kind == "fp32" else torch.bfloat16
    table = (KEY_HEADS, DIM, DIM, columns, PERIOD, "rebasis", int8)
    shape = (INT8_ROW, 16 + PERIOD + 1) if int8 else (2 * DIM, 16 + PERIOD)
    pools = [torch.zeros(LAYERS, SLOTS, HEADS, *shape, dtype=dtype, device="cuda") for _ in range(4)]
    guessing = GuessingStore(pools[0], *table, tokens=TOKENS)
    assert (guessing.cuda is not None) == (kind in CUDA)
    return guessing, *(DelayedStore(pool, *table) for pool in pools[1:])


@pytest.mark.parametrize("directions", [3, None])
def test_guessing_is_one_token_at_a_time(kind, directions):
    """A server with requests that come, end, sit out steps, and start again from their prompt.

    With keys from 3 directions no cut loses anything, and the float64 recurrence is the truth. With random keys the
    cuts lose a lot, but the same as when only the accepted tokens are taken, one by one. What a cut drops then also
    depends on where in the buffer the tokens are, and on the last bit of the numbers. Two controls show how much. Both
    take the tokens one by one too: `nudged` changes the last bit of the inputs, `gaps` leaves the rows of wrong guesses
    empty. (16-bit inputs do not change. There the write-backs of `nudged` round with other random numbers.)
    """
    torch.manual_seed(0)
    text = Text(directions, torch.bfloat16 if kind in CUDA else torch.float32)
    guessing, single, nudged, gaps = stores = make_stores(kind)
    exact = torch.zeros(LAYERS, SLOTS, HEADS, DIM, DIM, dtype=torch.float64, device="cuda")
    slot_of, waiting = {}, [f"request {i}" for i in range(200)]
    generator = torch.Generator().manual_seed(0)
    cuts = {}  # by request, since its prompt
    events, worst = dict.fromkeys(["skipped a check", "skipped a write-back", "ended", "retracted"], 0), {}

    def chance(p):
        return torch.rand((), generator=generator).item() < p

    def start(names):
        """Give each of `names` a slot and run its prompt, as the server does."""
        free = sorted(set(range(1, SLOTS)) - set(slot_of.values()), key=lambda _: torch.rand((), generator=generator))
        slot_of.update(zip(names, free))
        slots, prompts = torch.tensor([slot_of[n] for n in names], device="cuda"), text.prompt(len(names))
        exact[:, slots] = prompts.double()
        cuts.update(dict.fromkeys(names, 0))
        for store in stores:
            store.reset(slots)
            store.compress(ALL_LAYERS, slots, prompts)
        guessing.after_prompt(names)

    def compare(what, results, truth):
        for name, x, y in (
            ("guessing to one by one", results[guessing], results[single]),
            ("nudged to one by one", results[nudged], results[single]),
            ("gaps to one by one", results[gaps], results[single]),
            ("guessing to float64", results[guessing], truth),
            ("one by one to float64", results[single], truth),
            ("gaps to float64", results[gaps], truth),
        ):
            worst[f"{what}, {name}"] = max(worst.get(f"{what}, {name}", 0.0), distance(x, y))

    start([waiting.pop() for _ in range(24)])
    for _ in range(40):
        for name in list(slot_of):
            if chance(0.06):
                events["ended"] += 1
                del slot_of[name]
            elif chance(0.03):
                events["retracted"] += 1  # it loses its slot, and starts again under the same name
                del slot_of[name]
                start([name])
        if len(slot_of) < 20:
            start([waiting.pop() for _ in range(5)])
        batch = [name for name in slot_of if chance(0.85)]
        events["skipped a check"] += len(slot_of) - len(batch)
        slots = torch.tensor([slot_of[name] for name in batch], dtype=torch.int32, device="cuda")

        rows = dict(guessing.most_rows)
        guessing.before_check(batch, lambda: slots)
        if all(guessing.most_rows[name] == TOKENS for name in batch):
            for store in single, nudged, gaps:
                store.fold(slots)  # at the same time, as every cut loses something
            cuts.update({name: cuts[name] + 1 for name in batch})
            events["skipped a write-back"] += sum(rows[name] > 0 for name in slot_of if name not in batch)
        uncut = torch.tensor([cuts[name] == 0 for name in batch], device="cuda")
        first = dict.fromkeys((single, nudged), guessing.filled[slots.long()].clone())
        first[gaps] = torch.tensor([guessing.most_rows[name] - TOKENS for name in batch], device="cuda")

        accepted = torch.randint(1, TOKENS + 1, (len(batch),), device="cuda")
        padded = torch.cat([slots, slots.new_tensor([-1, -1])])
        for layer in range(LAYERS):
            inputs = text.tokens(layer, len(padded) * TOKENS)
            out = text.check(guessing, layer, inputs, padded)
            assert (out[-2:] == 0).all()
            state = exact[layer, slots.long()]
            for t in range(TOKENS):
                token = [x.view(len(padded), TOKENS, *x.shape[1:])[:, t] for x in inputs]
                kept, outputs = t < accepted, {guessing: out[:, t]}
                for store in single, nudged, gaps:
                    q, k, v, a, b = (x * (1 + 1e-7 * torch.randn_like(x)) if store is nudged else x for x in token)
                    mixed = torch.cat([x.flatten(1) for x in (q, k, v)], dim=1)
                    outputs[store] = torch.zeros(len(padded), HEADS, DIM, device="cuda", dtype=text.dtype)
                    for begin in first[store].unique().tolist():
                        # A wrong guess, and a request at another place, is one that is missing here.
                        here, part = padded.clone(), torch.empty_like(outputs[store])
                        here[: len(batch)][~kept | (first[store] != begin)] = -1
                        store.position.fill_(begin + t)
                        store.decode(layer, mixed, a.contiguous(), b.contiguous(), text.A_log, text.dt_bias, here, part)
                        outputs[store] += part
                truth, after = text.exact(state, *(x[: len(batch)] for x in token))
                state = torch.where(kept[:, None, None, None], after, state)
                compare("output", {store: x[: len(batch)][kept] for store, x in outputs.items()}, truth[kept])
                if (kept & uncut).any():
                    early = {store: x[: len(batch)][kept & uncut] for store, x in outputs.items()}
                    compare("output before the first cut", early, truth[kept & uncut])
            exact[layer, slots.long()] = state
        guessing.accept(slots, accepted - 1)

        everybody = torch.tensor(list(slot_of.values()), device="cuda")
        assert (guessing.filled <= PERIOD).all() and guessing.counts[0].item() == 0
        states = {store: store.expand(ALL_LAYERS, everybody) for store in stores}
        compare("states", states, exact[:, everybody])
    print(f"\n{kind}, keys from {directions or 'any'} directions, {events}. Largest differences:")
    print("\n".join(f"  {what}: {value:.2g}" for what, value in worst.items()))
    assert min(events.values()) > 5, events
    to_truth = max(worst["output, guessing to float64"], worst["states, guessing to float64"])
    if kind == "fp32":
        assert worst["output before the first cut, guessing to one by one"] < 1e-5, worst
        # With random keys a cut makes a change of the last bit grow: `nudged` is 5e-4 off, and before the first cut
        # guessing is 3e-7 off.
        to_one_by_one = max(worst["output, guessing to one by one"], worst["states, guessing to one by one"])
        assert to_one_by_one < (1e-3 if directions is None else 1e-5), worst
        assert directions is None or to_truth < 1e-5, worst
    else:
        # Guessing may differ from one by one as much as that does from itself. Measured: at most 1.1 times as much.
        for what in "output", "states", "output before the first cut":
            controls = (worst[f"{what}, {name} to one by one"] for name in ("nudged", "gaps"))
            # With 12 rows the tokens one by one go through the Triton kernel. In int8, guessing is then 0.044 off and the
            # controls 0.033. With 8 rows and that kernel it is the same, and all are equally far from the truth.
            limit = 1.5 if kind == "int8 cuda w12" else 1.25
            assert worst[f"{what}, guessing to one by one"] < limit * max(controls), worst
        # Rounding every write-back to 16 or 8 bits is 0.011 or 0.033 off here with one token at a time.
        assert directions is None or to_truth < (0.04 if "int8" in kind else 0.02), worst
        one_by_one = max(worst["output, one by one to float64"], worst["states, one by one to float64"])
        assert to_truth < 1.1 * one_by_one, worst


def test_a_full_buffer_is_left_alone(kind):
    """Without `before_check` the last check has no room: nothing is written, and a later write-back raises."""
    torch.manual_seed(0)
    text, (store, *_) = Text(None, torch.bfloat16 if kind in CUDA else torch.float32), make_stores(kind)
    store.pool.normal_()
    slots = torch.tensor([3, 5], dtype=torch.int32, device="cuda")
    store.compress(ALL_LAYERS, slots, text.prompt(2))
    for last in [[3, 3]] * (PERIOD // TOKENS - 1) + [[0, 3]]:
        text.check(store, 0, text.tokens(0, 2 * TOKENS), slots)
        store.accept(slots, torch.tensor(last, device="cuda"))
    assert store.filled[slots.long()].tolist() == [PERIOD - 3, PERIOD] and store.counts[0].item() == 0
    pool, totals = store.pool.clone(), store.totals.clone()
    out = text.check(store, 0, text.tokens(0, 2 * TOKENS), slots)
    assert store.counts[0].item() > 0 and (out == 0).all()
    assert torch.equal(store.pool.view(torch.uint8), pool.view(torch.uint8)) and torch.equal(store.totals, totals)
    store.fold(slots)
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match="no room"):
        store.fold(slots)


def test_an_unknown_request_may_have_a_full_buffer():
    text, (store, *_) = Text(None), make_stores()
    slots = torch.tensor([3, 5], dtype=torch.int32, device="cuda")
    store.compress(ALL_LAYERS, slots, text.prompt(2))
    folds = []
    fold = store.fold
    store.fold = lambda s: (folds.append(s.tolist()), fold(s))

    def step(requests, slots):
        store.before_check(requests, lambda: slots)
        store.accept(slots, torch.zeros_like(slots))

    store.after_prompt(["a"])
    step(["a", "b"], slots)
    assert folds == [[3, 5]] and store.most_rows == {"a": TOKENS, "b": TOKENS}
    step(["a"], slots[:1])
    step(["b"], slots[1:])
    assert len(folds) == 1 and store.most_rows == {"a": 2 * TOKENS, "b": 2 * TOKENS}
    step(["b"], slots[1:])
    assert folds[1:] == [[5]] and store.most_rows == {"a": 2 * TOKENS, "b": TOKENS}


def test_every_check_needs_an_answer(kind):
    """Else SGLang has changed, and the states would silently miss tokens."""
    store = make_stores(kind)[0]
    slots = torch.tensor([3], dtype=torch.int32, device="cuda")

    def steps(count, answered):
        for _ in range(count):
            store.before_check(["a"], lambda: slots)
            if answered:
                store.accept(slots, torch.zeros_like(slots))
            torch.cuda.synchronize()

    steps(8, True)
    with pytest.raises(RuntimeError, match="accepted"):
        steps(8, False)
