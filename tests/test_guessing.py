"""Guessed tokens on low-rank states (`sglang_adaptive.guessing`) against one token at a time. Needs a GPU."""

import pytest
import torch

from lowrank_qwen import adaptive, uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

KEY_HEADS, HEADS, DIM, LAYERS, SLOTS, TOKENS, PERIOD = 16, 32, 128, 2, 40, 4, 8
ALL_LAYERS = slice(0, LAYERS)


def normalised(x):  # to one per value head, as the model does it
    x = x.double().repeat_interleave(HEADS // KEY_HEADS, dim=1)
    return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()


def distance(x, y):
    return ((x.double() - y.double()).norm() / y.double().norm()).item()


def random(*shape):
    return torch.randn(*shape, device="cuda")


class Text:
    """What the layers get for random tokens. The keys of a head have `directions` directions, or any if it is None."""

    def __init__(self, directions):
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
        """Queries, keys, values, `a` and `b` of `count` tokens."""
        vectors = random(count, KEY_HEADS, DIM), self.right(layer, count), random(count, HEADS, DIM)
        return *vectors, 2 * random(count, HEADS), 2 * random(count, HEADS)

    def exact(self, state, q, k, v, a, b):
        """One token in float64 on `state` `[requests, HEADS, DIM, DIM]`: the output and the new state."""
        decay = (-self.A_log.double().exp() * torch.nn.functional.softplus(a.double() + self.dt_bias)).exp()
        output, state = adaptive.dense_step(
            state, normalised(q) * DIM**-0.5, normalised(k), v.double(), decay, b.double().sigmoid()
        )
        return output, state


def make_stores(dtype=torch.float32):
    from lowrank_qwen.sglang_adaptive.delayed import DelayedStore
    from lowrank_qwen.sglang_adaptive.guessing import GuessingStore

    # All sizes, also rank 16, which no configuration with a buffer of 8 rows uses yet.
    sizes = torch.tensor([4, 8, 16, uneven.DENSE, 4, 8, 16, 4] * (HEADS // 8))
    columns = torch.stack([sizes, sizes.flip(0)])
    table = (KEY_HEADS, DIM, DIM, columns, PERIOD)
    pools = [torch.zeros(LAYERS, SLOTS, HEADS, 2 * DIM, 16 + PERIOD, dtype=dtype, device="cuda") for _ in range(4)]
    return GuessingStore(pools[0], *table, tokens=TOKENS), *(DelayedStore(pool, *table) for pool in pools[1:])


@pytest.mark.parametrize("directions", [3, None])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_guessing_is_one_token_at_a_time(dtype, directions):
    """A server with requests that come, end, sit out steps, and start again from their prompt.

    With keys from 3 directions no cut loses anything, and the float64 recurrence is the truth. With random keys the
    cuts lose a lot, but the same as when only the accepted tokens are taken, one by one. What a cut drops then also
    depends on where in the buffer the tokens are, and on the last bit of the numbers. Two controls show how much. Both
    take the tokens one by one too: `nudged` changes the last bit of the inputs, `gaps` leaves the rows of wrong guesses
    empty.
    """
    torch.manual_seed(0)
    text = Text(directions)
    guessing, single, nudged, gaps = stores = make_stores(dtype)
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
        guessing.before_check(batch, slots)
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
            out = torch.full((len(padded) * TOKENS, HEADS, DIM), float("nan"), device="cuda")
            guessing.check(layer, *inputs, text.A_log, text.dt_bias, padded, out)
            out = out.view(len(padded), TOKENS, HEADS, DIM)
            assert (out[-2:] == 0).all()
            state = exact[layer, slots.long()]
            for t in range(TOKENS):
                token = [x.view(len(padded), TOKENS, *x.shape[1:])[:, t] for x in inputs]
                kept, outputs = t < accepted, {guessing: out[:, t]}
                for store in single, nudged, gaps:
                    q, k, v, a, b = (x * (1 + 1e-7 * torch.randn_like(x)) if store is nudged else x for x in token)
                    mixed = torch.cat([x.flatten(1) for x in (q, k, v)], dim=1)
                    outputs[store] = torch.zeros(len(padded), HEADS, DIM, device="cuda")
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
        guessing.accept(slots, accepted)

        everybody = torch.tensor(list(slot_of.values()), device="cuda")
        assert (guessing.filled <= PERIOD).all() and guessing.overflows.item() == 0
        states = {store: store.expand(ALL_LAYERS, everybody) for store in stores}
        compare("states", states, exact[:, everybody])
    print(f"\n{dtype}, keys from {directions or 'any'} directions, {events}. Largest differences:")
    print("\n".join(f"  {what}: {value:.2g}" for what, value in worst.items()))
    assert min(events.values()) > 5, events
    to_one_by_one = max(worst["output, guessing to one by one"], worst["states, guessing to one by one"])
    to_truth = max(worst["output, guessing to float64"], worst["states, guessing to float64"])
    if dtype == torch.float32:
        assert worst["output before the first cut, guessing to one by one"] < 1e-5, worst
        # With random keys a cut makes a change of the last bit grow: `nudged` is 5e-4 off, and before the first cut
        # guessing is 3e-7 off.
        assert to_one_by_one < (1e-3 if directions is None else 1e-5), worst
        assert directions is None or to_truth < 1e-5, worst
    else:
        control = max(worst["output, nudged to one by one"], worst["states, nudged to one by one"])
        assert to_one_by_one < 2 * control, worst
        assert directions is None or to_truth < 0.02, worst


def test_a_full_buffer_is_left_alone():
    """Without `before_check` the third check has no room: nothing is written, and a later write-back raises."""
    torch.manual_seed(0)
    text, (store, *_) = Text(None), make_stores()
    store.pool.normal_()
    slots = torch.tensor([3, 5], dtype=torch.int32, device="cuda")
    store.compress(ALL_LAYERS, slots, text.prompt(2))
    out = torch.empty(2 * TOKENS, HEADS, DIM, device="cuda")
    for accepted in ([4, 4], [1, 4]):
        store.check(0, *text.tokens(0, 2 * TOKENS), text.A_log, text.dt_bias, slots, out)
        store.accept(slots, torch.tensor(accepted, device="cuda"))
    assert store.filled[slots.long()].tolist() == [5, 8] and store.overflows.item() == 0
    pool, totals = store.pool.clone(), store.totals.clone()
    store.check(0, *text.tokens(0, 2 * TOKENS), text.A_log, text.dt_bias, slots, out)
    assert store.overflows.item() > 0 and (out == 0).all()
    assert torch.equal(store.pool, pool) and torch.equal(store.totals, totals)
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
        store.before_check(requests, slots)
        store.accept(slots, torch.ones_like(slots))

    store.after_prompt(["a"])
    step(["a", "b"], slots)
    assert folds == [[3, 5]] and store.most_rows == {"a": TOKENS, "b": TOKENS}
    step(["a"], slots[:1])
    step(["b"], slots[1:])
    assert len(folds) == 1 and store.most_rows == {"a": 2 * TOKENS, "b": 2 * TOKENS}
    step(["b"], slots[1:])
    assert folds[1:] == [[5]] and store.most_rows == {"a": 2 * TOKENS, "b": TOKENS}


def test_every_check_needs_an_answer():
    store = make_stores()[0]
    slots = torch.tensor([3], dtype=torch.int32, device="cuda")
    store.before_check(["a"], slots)
    with pytest.raises(RuntimeError, match="accepted"):
        store.before_check(["a"], slots)
