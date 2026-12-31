"""LeapQuant's kernels for Kimi Delta Attention behind our interface, against exact arithmetic. Needs a GPU."""

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
pytest.importorskip("leapquant", reason="needs the environment of scripts/setup_leapquant.sh")

from test_sglang_kda import DIM, LAYERS, SLOTS, Tokens, size_of  # noqa: E402

from lowrank_qwen import kda  # noqa: E402


@pytest.mark.parametrize("heads", [16, 64])  # GLM on four GPUs, and with requests of its own on every GPU
def test_leapquant_follows_the_exact_states(heads):
    from lowrank_qwen.sglang_baselines.leapquant_store import LeapQuantKdaStore

    tokens = Tokens(heads, -5.0)
    pool = torch.zeros(LAYERS, SLOTS, heads, DIM, DIM, device="cuda")
    store = LeapQuantKdaStore(pool, heads, -5.0)
    order = 1 + torch.randperm(SLOTS - 1, generator=torch.Generator().manual_seed(0)).to("cuda", torch.int32)
    slots, idle, everything = order[:12], order[12:14], slice(0, LAYERS)
    slots[0] = SLOTS - 1  # where padding would land if it were not sent elsewhere
    slots = slots.unique()
    idle = idle[~torch.isin(idle, slots)]
    for some in (slots, idle):
        store.reset(some)
        store.compress(everything, some, tokens.random(LAYERS, len(some), heads, DIM, DIM))
    # Reading a state puts it, dense, in the place of its 8-bit form, so it has to be compressed again before the next use.
    before, states = (store.expand(everything, some).clone() for some in (idle, slots))
    store.compress(everything, idle, before)
    store.compress(everything, slots, states)
    largest = size_of(states)
    batch = torch.cat([slots, slots.new_tensor([-1, -1])])
    for t in range(40):  # two write-backs and a half
        for layer in range(LAYERS):
            raw, meaning = tokens.draw(len(batch))
            out = torch.full((len(batch), heads, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
            store.decode(layer, *raw, batch, out)
            expected, states[layer] = kda.dense_step(states[layer], *(x[:-2] for x in meaning))
            error = (out[:-2].float() - expected).norm(dim=-1) / (largest[layer] * DIM**-0.5 + expected.norm(dim=-1))
            assert error.max() < 0.05, f"token {t}, layer {layer}: {error.max()}"
        largest = torch.maximum(largest, size_of(states))
    lost = size_of(store.expand(everything, slots).double() - states) / largest
    print(f"states: {lost.mean():.4f} off, at most {lost.max():.4f}")
    assert lost.max() < 0.05
    assert (size_of(store.expand(everything, idle).double() - before) / size_of(before)).max() < 0.05
