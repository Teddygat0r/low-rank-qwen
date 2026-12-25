"""States that are cut back every few tokens (`sglang_adaptive.delayed`) against exact arithmetic. Needs a GPU."""

import pytest
import torch
import torch.nn.functional as F

from lowrank_qwen import adaptive, uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the fused kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

KEY_HEADS, DIM, LAYERS, SLOTS = 16, 128, 2, 40


def normalised(x, heads):  # to one per value head, as the model does it
    x = x.float().repeat_interleave(heads // KEY_HEADS, dim=1)
    return x / (x.square().sum(-1, keepdim=True) + 1e-6).sqrt()


def size_of(states):
    return states.double().flatten(-2).norm(dim=-1)


def stored_bases(store, columns, slots):
    """`left` of the stored rows of every size, `[states, requests, rank, value_dim]`."""
    rows = store.pool.view(-1, store.row)
    chosen = {
        size: (columns == size).to(store.pool.device) for size in columns.unique().tolist() if size != uneven.DENSE
    }
    return {n: rows[store._rows(store.first_rows[where], n, slots)][..., :DIM].double() for n, where in chosen.items()}


def fastrebase(M, W, loading=1e-4):
    """FastRebase's Algorithm 1 on whole states `M` and the rows `W` of their bases, in float64."""
    M_par = W @ M
    energy, eye = M_par @ M_par.mT, torch.eye(W.shape[-2], dtype=W.dtype, device=W.device)
    trace = energy.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    loading = loading * (trace / W.shape[-2]).clamp_min(1) * eye
    turned = torch.linalg.qr(torch.linalg.solve(energy + loading, M_par @ M.mT + loading @ W).mT)[0]
    return turned @ (turned.mT @ M)


@pytest.mark.parametrize("period", [4, 8, 16])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.int8])
@pytest.mark.parametrize("rule", ["rebasis", "fastrebase"])
@pytest.mark.parametrize("HEADS", [32, 48])  # of Qwen3.5-4B and 9B, and of the 27B
def test_delayed_states_against_exact_arithmetic(HEADS, rule, period, dtype):
    """Tokens from a small vocabulary, in heads that forget and write from almost nothing to almost everything.

    Many directions are then weak or empty and new keys nearly lie in the stored ones, as in real states.
    """
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore

    int8 = dtype == torch.int8  # packed into a bfloat16 pool
    if int8 and (rule == "fastrebase" or period == 16):
        pytest.skip("not built in int8")

    generator = torch.Generator("cuda").manual_seed(period)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    # All sizes that any period uses, 15.5 on average.
    sizes = torch.tensor([4, 8, 16, uneven.DENSE, 4, 8, 16, 4] * (HEADS // 8))
    if int8:
        sizes = torch.where(sizes == 16, 8, sizes)
    columns = torch.stack([sizes, sizes.flip(0)])
    shape = (INT8_ROW, 16 + period + 1) if int8 else (2 * DIM, 16 + period)
    pool = random(LAYERS, SLOTS, HEADS, *shape).to(torch.bfloat16 if int8 else dtype)
    untouched = pool.clone()
    store = DelayedStore(pool, KEY_HEADS, DIM, DIM, columns, period, rule, int8)
    slots = torch.randperm(SLOTS, generator=torch.Generator().manual_seed(0))[: SLOTS - 4].to("cuda", torch.int32)
    batch = torch.cat([slots, slots.new_tensor([-1])])  # SGLang pads its batches with slot -1
    everything = slice(0, LAYERS)
    strengths = 0.8 ** torch.arange(DIM, device="cuda")
    prompt = (random(LAYERS, len(slots), HEADS, DIM, DIM) * strengths) @ torch.linalg.qr(random(DIM, DIM))[0]
    store.compress(everything, slots, prompt)

    words = 12
    word_keys, word_values = random(words, KEY_HEADS, DIM), random(words, HEADS, DIM) * 10 ** random(words, HEADS, 1)
    A_log, dt_bias = torch.linspace(-8, 5, HEADS, device="cuda"), torch.zeros(HEADS, device="cuda")
    tolerance = 1e-3 if dtype == torch.float32 else 0.02
    # A token can wipe out most of a state. The buffer then holds rows that nearly cancel, so its rounding errors are
    # relative to the largest state since the last fold.
    largest = size_of(store.expand(everything, slots))
    for t in range(6 * period):
        store.before_decode()
        for layer in range(LAYERS):
            n = len(batch)
            word = torch.randint(0, words, (n,), generator=generator, device="cuda")
            noise = 10 ** (-1 - 5 * torch.rand(n, 1, 1, generator=generator, device="cuda"))
            q = random(n, KEY_HEADS, DIM).bfloat16()
            k = (word_keys[word] + noise * random(n, KEY_HEADS, DIM)).bfloat16()
            v = (word_values[word] + noise * random(n, HEADS, DIM)).bfloat16()
            a, b = (2 * random(n, HEADS)).bfloat16(), (6 * random(n, HEADS) + 2).bfloat16()
            old = store.expand(everything, slots)
            out = torch.full((n, HEADS, DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
            store.decode(layer, torch.cat([x.flatten(1) for x in (q, k, v)], dim=1), a, b, A_log, dt_bias, batch, out)
            assert out[-1].abs().max() == 0
            decay, beta = (-A_log.exp() * F.softplus(a.float() + dt_bias)).exp()[:-1], b.float().sigmoid()[:-1]
            query, key = normalised(q, HEADS)[:-1] * DIM**-0.5, normalised(k, HEADS)[:-1]
            expected, exact = adaptive.dense_step(old[layer], query, key, v[:-1].float(), decay, beta)
            # Tokens in the buffer are exact, up to the precision they are stored in.
            new = store.expand(everything, slots)
            assert torch.equal(new[1 - layer], old[1 - layer])
            largest[layer] = torch.maximum(largest[layer], size_of(exact))
            assert (out[:-1] - expected).norm() < 0.01 * expected.norm()
            assert (size_of(new[layer].double() - exact) / largest[layer]).max() < tolerance
        if (t + 1) % period:
            store.after_decode(slots)
            continue
        exact = store.expand(everything, slots).double()
        bases = stored_bases(store, columns, slots) if rule == "fastrebase" else None
        store.after_decode(slots)
        cut = store.expand(everything, slots)
        assert (store.totals == float("inf")).all()
        energy = torch.linalg.eigvalsh(exact.mT @ exact).flip(-1).clamp_min(0)  # squares of the singular values
        for size in columns.unique().tolist():
            chosen = (columns == size).nonzero(as_tuple=True)
            scale = largest.transpose(1, 2)[chosen].clamp_min(1e-30)
            lost = size_of(cut.double() - exact).transpose(1, 2)[chosen] / scale
            best = energy.transpose(1, 2)[chosen][..., size if size != uneven.DENSE else DIM :].sum(-1).sqrt() / scale
            extra = lost - best
            if rule == "fastrebase" and size != uneven.DENSE:
                expected = fastrebase(exact.transpose(1, 2)[chosen], bases[size])
                off = size_of(cut.double().transpose(1, 2)[chosen] - expected) / scale
                print(
                    f"token {t} size {size}: best {best.mean():.4f}, extra {extra.mean():.5f}, off {off.mean():.5f}, at most {off.max():.4f}"
                )
                assert off.mean() < 0.005 and off.max() < 0.05
                continue
            print(f"token {t} size {size}: best {best.mean():.4f}, extra {extra.mean():.5f}, at most {extra.max():.4f}")
            assert extra.mean() < (0.006 if int8 else 0.002) and extra.max() < 0.05  # of the state; false for NaN too
        largest = size_of(cut)
    free = [slot for slot in range(SLOTS) if slot not in slots.tolist()]
    assert torch.equal(pool[:, free], untouched[:, free])
