"""The SGLang kernels on per-request factored states must match the PyTorch reference. Needs a GPU."""

import itertools

import pytest
import torch
import torch.nn.functional as F

from lowrank_qwen import adaptive, uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="SGLang's GDN kernels need a GPU")

KEY_HEADS, HEADS, KEY_DIM, VALUE_DIM, RANK = 16, 32, 128, 128, 16
LENGTHS = (100, 37)  # two requests batched the way SGLang does it: concatenated along time
SLOTS = (3, 5)  # their recurrent-state slots in the pool
DECODE_STEPS = 12  # batched decode steps after the prompts, one token per request each


def packed(q, k, v) -> torch.Tensor:
    """Queries, keys and values side by side, `[requests, ...]`, as SGLang passes them when decoding."""
    return torch.cat([q.flatten(1), k.flatten(1), v.flatten(1)], dim=1)


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected).norm() / expected.norm()).item()


sglang_states = pytest.importorskip("lowrank_qwen.sglang_states")


@pytest.fixture(scope="module")
def plugin():
    patch = pytest.MonkeyPatch()
    patch.setenv("LOWRANK_QWEN_ADAPTIVE", f"adaptive-r{RANK}-greedy")
    from lowrank_qwen.sglang_adaptive import gdn_adaptive

    yield gdn_adaptive
    patch.undo()


@pytest.mark.parametrize(
    ("rule", "dtype", "rank", "flashinfer"),
    [
        *((rule, torch.float32, RANK, False) for rule in sorted(adaptive.RULES)),
        ("weakest", torch.bfloat16, RANK, False),
        ("weakest", torch.bfloat16, RANK, True),
        ("weakest", torch.float32, RANK - 1, False),
    ],
)
def test_prefill_and_decode_match_the_reference_on_factored_states(plugin, rule, dtype, rank, flashinfer):
    from sglang.kernels.ops.attention.linear.fused_gdn_gating import fused_gdn_gating
    from lowrank_qwen.hf_reference import l2norm, torch_chunk_gated_delta_rule

    generator = torch.Generator().manual_seed(1)
    prompt_tokens = sum(LENGTHS)
    tokens = prompt_tokens + DECODE_STEPS * len(LENGTHS)

    def random(*shape):
        return torch.randn(*shape, generator=generator).cuda().to(torch.bfloat16)

    # Keys that mostly live in a few directions per head, like the model's: then rank 16
    # holds nearly the whole state and the comparison does not hinge on which of many
    # equally weak directions gets dropped.
    key_space = torch.randn(KEY_HEADS, 6, KEY_DIM, generator=generator)
    k = torch.einsum("thr,hrk->thk", torch.randn(tokens, KEY_HEADS, 6, generator=generator), key_space)
    k = (k + 0.02 * torch.randn(tokens, KEY_HEADS, KEY_DIM, generator=generator)).cuda().to(torch.bfloat16)
    q = random(tokens, KEY_HEADS, KEY_DIM)
    v, a, b = random(tokens, HEADS, VALUE_DIM), random(tokens, HEADS), random(tokens, HEADS)
    A_log, dt_bias = torch.randn(HEADS, generator=generator).cuda(), torch.randn(HEADS, generator=generator).cuda()
    pool = torch.zeros(8, HEADS, VALUE_DIM + KEY_DIM, RANK, device="cuda", dtype=dtype)
    slots = torch.tensor(SLOTS, device="cuda", dtype=torch.int32)
    kernel = sglang_states.StoreGDNKernel()
    kernel.store = plugin.AdaptiveStore(pool[None], KEY_HEADS, VALUE_DIM, rule, rank)  # a model with one such layer
    if flashinfer:
        kernel.stock_kernel = sglang_states.FlashInferGDNKernel()
    prefill = slice(0, prompt_tokens)

    def decode_positions(step):  # the tokens of both requests at one decode step
        return slice(prompt_tokens + step * len(LENGTHS), prompt_tokens + (step + 1) * len(LENGTHS))

    def stored_states():  # dense [request, head, value, key]
        return adaptive.expand(*plugin.split(pool[list(SLOTS)].float(), VALUE_DIM))

    # --- SGLang: one batched prefill call, then batched decode steps.
    g, beta = fused_gdn_gating(A_log, a[prefill], b[prefill], dt_bias)
    kernel.prompt_states = sglang_states.PromptStates(kernel.store, slots, (HEADS, VALUE_DIM, KEY_DIM), [0, 0])
    prefill_out, _, _ = kernel.extend(
        q[None, prefill],
        k[None, prefill],
        v[None, prefill],
        g,
        beta,
        ssm_states=pool,
        cache_indices=slots,
        query_start_loc=torch.tensor([0, LENGTHS[0], prompt_tokens], device="cuda"),
    )
    prefill_states = stored_states()
    decode_out = []
    for step in range(DECODE_STEPS):
        kernel.store.before_decode()
        positions = decode_positions(step)
        decode_out.append(
            kernel.packed_decode(
                packed(q[positions], k[positions], v[positions]),
                a[positions],
                b[positions],
                A_log=A_log,
                dt_bias=dt_bias,
                cache_indices=slots,
                num_v_heads=HEADS,
                head_v_dim=VALUE_DIM,
            )
        )
    if dtype == torch.bfloat16:
        assert kernel.store.turn.item() == DECODE_STEPS  # each step repaired another column
    final_states = stored_states()

    # --- Reference: each request on its own, in float32.
    def gates(positions):
        decay_log = -A_log.exp() * F.softplus(a[positions].float() + dt_bias)
        return decay_log, b[positions].float().sigmoid()

    def per_value_head(x):
        return x.float().repeat_interleave(HEADS // KEY_HEADS, dim=-2)

    start = 0
    for request, length in enumerate(LENGTHS):
        positions = slice(start, start + length)
        decay_log, write_strength = gates(positions)
        expected_out, expected_state = torch_chunk_gated_delta_rule(
            per_value_head(q[None, positions]),
            per_value_head(k[None, positions]),
            v[None, positions].float(),
            decay_log[None],
            write_strength[None],
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        assert relative_error(prefill_out[0, positions], expected_out[0]) < 0.02
        left, right = adaptive.factor(expected_state[0].mT, rank)  # the reference keeps states as [key, value]
        assert relative_error(prefill_states[request], adaptive.expand(left, right)) < 0.05

        for step in range(DECODE_STEPS):
            token = prompt_tokens + step * len(LENGTHS) + request
            decay_log, write_strength = gates(token)
            query = l2norm(per_value_head(q[token])) * KEY_DIM**-0.5
            key = l2norm(per_value_head(k[token]))
            expected, left, right = adaptive.step(
                left, right, query, key, v[token].float(), decay_log.exp(), write_strength, rule
            )
            assert relative_error(decode_out[step][0, request], expected) < 0.05
        assert relative_error(final_states[request], adaptive.expand(left, right)) < 0.05
        start += length

    untouched = [slot for slot in range(pool.shape[0]) if slot not in SLOTS]
    assert pool[untouched].abs().max() == 0


@pytest.mark.parametrize("lengths", [(1,), (3000,), (1, 64, 700, 200)])
def test_flashinfer_and_triton_read_prompts_alike(lengths):
    """Also from states that are not zero, which both overwrite in place, and with a prompt alone (another kernel)."""
    generator = torch.Generator("cuda").manual_seed(5)
    tokens, starts = sum(lengths), [0, *itertools.accumulate(lengths)]

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    q, k = (random(1, tokens, KEY_HEADS, KEY_DIM).bfloat16() for _ in range(2))
    v, g = random(1, tokens, HEADS, VALUE_DIM).bfloat16(), -0.1 * random(1, tokens, HEADS).abs()
    beta, before = random(1, tokens, HEADS).sigmoid(), random(1, len(lengths) + 1, HEADS, VALUE_DIM, KEY_DIM)
    slots, results = torch.arange(1, len(lengths) + 1, device="cuda", dtype=torch.int32), []
    for stock_kernel in (None, sglang_states.FlashInferGDNKernel()):
        kernel = sglang_states.StoreGDNKernel()
        kernel.store, kernel.stock_kernel = sglang_states.DenseStore(before.clone(), KEY_HEADS), stock_kernel
        kernel.prompt_states = sglang_states.PromptStates(kernel.store, slots, before.shape[2:], [5] * len(lengths))
        location = torch.tensor(starts, device="cuda", dtype=torch.int32)
        inputs = dict(ssm_states=kernel.store.pool, cache_indices=slots, query_start_loc=location)
        output = kernel.extend(q, k, v, g, beta, output=torch.empty_like(v), **inputs)[0]
        results.append((output, kernel.store.pool))
    (output, states), (other_output, other_states) = results
    assert torch.equal(states[:, 0], before[:, 0]) and torch.equal(other_states[:, 0], before[:, 0])
    assert relative_error(states[:, 1:], before[:, 1:]) > 0.05
    assert relative_error(other_output, output) < 0.01 and relative_error(other_states, states) < 0.01


@pytest.mark.parametrize("tokens_before", [None, [7, 7], [7, 0], [0, 7], [0, 0]])
@pytest.mark.parametrize("group_size", [1, 2, 5])
def test_layers_compressed_in_groups_match_layers_compressed_alone(plugin, group_size, tokens_before, monkeypatch):
    layers, heads, value_dim, key_dim = 5, 4, 32, 32
    state_bytes = heads * value_dim * key_dim * 4
    monkeypatch.setattr(sglang_states.PromptStates, "MAX_GROUP_BYTES", group_size * len(SLOTS) * state_bytes)
    generator = torch.Generator().manual_seed(4)
    old = torch.randn(layers, 8, heads, value_dim + key_dim, 8, generator=generator).cuda()
    written = torch.randn(layers, len(SLOTS), heads, value_dim, key_dim, generator=generator).cuda()

    pool = old.clone()
    store = plugin.AdaptiveStore(pool, key_heads=heads, value_dim=value_dim, rule="rotate")
    slots = torch.tensor(SLOTS, device="cuda", dtype=torch.int32)
    prompt_states = sglang_states.PromptStates(store, slots, (heads, value_dim, key_dim), tokens_before)
    # A new prompt starts from zero, whatever its slot holds.
    has_state = torch.tensor([True, True] if tokens_before is None else [n > 0 for n in tokens_before]).cuda()
    before = adaptive.expand(*plugin.split(old[:, list(SLOTS)], value_dim)) * has_state[:, None, None, None]
    assert prompt_states.group_size == group_size
    for index in range(layers):
        states = prompt_states.layer(index)
        assert (states - before[index]).norm() <= 1e-5 * before[index].norm()
        states += written[index]  # stands in for the prompt
        prompt_states.finish_layer(index)

        left, right = adaptive.factor(before[index] + written[index], rank=8)
        if index % group_size == group_size - 1 or index == layers - 1:
            stored = adaptive.expand(*plugin.split(pool[index, list(SLOTS)], value_dim))
            assert relative_error(stored, adaptive.expand(left, right)) < 1e-2
    untouched = [slot for slot in range(pool.shape[1]) if slot not in SLOTS]
    assert torch.equal(pool[:, untouched], old[:, untouched])


@pytest.mark.parametrize(
    ("rule", "rank", "dtype"),
    [
        *itertools.product(["greedy", "rotate", "weakest"], [8, 16, 32], [torch.float32, torch.bfloat16]),
        *itertools.product(["weakest"], [7, 15], [torch.float32]),  # of the ReBasis paper: one column stays empty
    ],
)
def test_fused_step_kernel_matches_the_reference_step(plugin, rule, rank, dtype):
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    from lowrank_qwen.sglang_adaptive import kernels

    generator = torch.Generator().manual_seed(2)
    slots = torch.tensor([6, 1, -1, 2, 5], device="cuda", dtype=torch.int32)  # -1: a padding request
    live = slots >= 0
    live_slots = slots[live].long()

    def random(*shape):
        return torch.randn(*shape, generator=generator).cuda().to(torch.bfloat16)

    # Slow decay: every head keeps a state of full rank. (A head that forgets everything at each
    # token has rank one; its other columns are empty, and which empty column is overwritten
    # next is a coin toss between rounding errors.)
    A_log = (-2 + 0.3 * torch.randn(HEADS, generator=generator)).cuda()
    dt_bias = torch.randn(HEADS, generator=generator).cuda()
    columns = adaptive.AdaptiveState(rank, rule, dtype).columns
    pool = torch.zeros(8, HEADS, VALUE_DIM + KEY_DIM, columns, device="cuda", dtype=dtype)
    rounding = []  # signed relative errors of the stored numbers
    # Where the two weakest directions are almost equally weak, float32 rounding decides how this
    # rule mixes the dropped one from them, and with it the columns that stay. Replayed on the CPU,
    # the states of the reference and of this kernel's arithmetic differ by up to 6e-4, but by
    # 1.2e-3 and more with a Gram matrix in TF32, an error this test has to find.
    near_ties = rule == "weakest" and (rank > 8 or dtype == torch.bfloat16)
    repairs = adaptive.AdaptiveState(rank, rule, dtype).repairs_in_turn
    for t in range(60):  # more tokens than the rank, so columns get replaced
        q, k = random(len(slots), KEY_HEADS, KEY_DIM), random(len(slots), KEY_HEADS, KEY_DIM)
        v, a, b = random(len(slots), HEADS, VALUE_DIM), random(len(slots), HEADS), random(len(slots), HEADS)
        # Every step starts from the kernel's own factors. Compared over many steps the factors
        # would drift apart even though the states agree: where two columns are almost equally
        # strong, the rotation between them amplifies rounding differences.
        left, right = plugin.split(pool[live_slots].float()[..., :rank], VALUE_DIM)
        output = torch.empty(len(slots), HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda")
        turn = torch.tensor([t], device="cuda", dtype=torch.int32) if repairs else None
        kernels.step(packed(q, k, v), a, b, A_log, dt_bias, pool, slots, output, KEY_HEADS, rule, turn, rank < columns)

        query = l2norm(q[live].float().repeat_interleave(HEADS // KEY_HEADS, dim=1)) * KEY_DIM**-0.5
        key = l2norm(k[live].float().repeat_interleave(HEADS // KEY_HEADS, dim=1))
        decay = (-A_log.exp() * F.softplus(a[live].float() + dt_bias)).exp()
        expected, left, right = adaptive.step(
            *(left, right, query, key, v[live].float(), decay, b[live].float().sigmoid(), rule),
            turn=t if repairs else None,
        )
        assert relative_error(output[live], expected) < 0.01  # the kernel returns bfloat16
        assert output[~live].abs().max() == 0
        # The same state, and the same factors column for column (so also the same column order).
        assert pool[..., rank:].abs().sum() == 0
        stored_left, stored_right = plugin.split(pool[live_slots].float()[..., :rank], VALUE_DIM)
        state_error, factor_error = (1e-4, 1e-3) if dtype == torch.float32 else (0.01, 0.005)
        if near_ties and dtype == torch.float32:
            state_error = 1e-3
        assert relative_error(adaptive.expand(stored_left, stored_right), adaptive.expand(left, right)) < state_error
        if near_ties:
            continue
        assert relative_error(stored_left, left) < factor_error and relative_error(stored_right, right) < factor_error
        for stored, exact in ((stored_left, left), (stored_right, right)):
            sizeable = exact.abs() > 1e-3
            rounding.append(((stored - exact) / exact)[sizeable])

    if rounding:
        assert torch.cat(rounding).mean().abs() < 5e-5  # bfloat16 is rounded without a bias
    gram = stored_right.mT @ stored_right
    assert (gram - torch.eye(rank, device="cuda")).abs().max() < (1e-4 if dtype == torch.float32 else 0.05)
    assert pool[[0, 3, 4, 7]].abs().max() == 0


@pytest.mark.parametrize(
    ("rank", "dtype"),
    [*itertools.product([8, 16, 32], [torch.float32, torch.bfloat16]), (7, torch.float32), (15, torch.float32)],
)
def test_weakest_kernel_on_repeating_tokens(plugin, rank, dtype):
    """Tokens from a small vocabulary, in heads that forget and write from almost nothing to almost everything.

    Writes are then nearly mixes of what is stored, and many columns are weak or empty, as in
    real states. Finding the weakest direction is hard to do in float32 here: an earlier kernel
    passed the test on random tokens and returned NaN in this one.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    from lowrank_qwen.sglang_adaptive import kernels

    requests, words = 32, 12
    generator = torch.Generator("cuda").manual_seed(0)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    word_keys = random(words, KEY_HEADS, KEY_DIM)
    word_values = random(words, HEADS, VALUE_DIM) * 10 ** random(words, HEADS, 1)
    A_log, dt_bias = torch.linspace(-8, 5, HEADS, device="cuda"), torch.zeros(HEADS, device="cuda")
    columns = adaptive.AdaptiveState(rank, "weakest", dtype).columns
    pool = torch.zeros(requests, HEADS, VALUE_DIM + KEY_DIM, columns, device="cuda", dtype=dtype)
    slots = torch.arange(requests, device="cuda", dtype=torch.int32)
    output = torch.empty(requests, HEADS, VALUE_DIM, dtype=torch.bfloat16, device="cuda")

    for t in range(100):
        word = torch.randint(0, words, (requests,), generator=generator, device="cuda")
        noise = 10 ** (-1 - 5 * torch.rand(requests, 1, 1, generator=generator, device="cuda"))
        q = random(requests, KEY_HEADS, KEY_DIM).bfloat16()
        k = (word_keys[word] + noise * random(requests, KEY_HEADS, KEY_DIM)).bfloat16()
        v = (word_values[word] + noise * random(requests, HEADS, VALUE_DIM)).bfloat16()
        a, b = (2 * random(requests, HEADS)).bfloat16(), (6 * random(requests, HEADS) + 2).bfloat16()

        # What the update gives before anything is dropped, in float64.
        left, right = plugin.split(pool.float().clone()[..., :rank], VALUE_DIM)
        query = l2norm(q.float().repeat_interleave(HEADS // KEY_HEADS, dim=1)) * KEY_DIM**-0.5
        key = l2norm(k.float().repeat_interleave(HEADS // KEY_HEADS, dim=1))
        decay, beta = (-A_log.exp() * F.softplus(a.float() + dt_bias)).exp(), b.float().sigmoid()
        exact = adaptive.expand(left.double(), right.double()) * decay.double()[..., None, None]
        write = beta.double()[..., None] * (v.double() - (exact @ key.double()[..., None])[..., 0])
        exact = exact + write[..., None] * key.double()[..., None, :]

        def loss(left, right):
            error = (adaptive.expand(left.double(), right.double()) - exact).flatten(2).norm(dim=-1)
            return error / exact.flatten(2).norm(dim=-1).clamp_min(1e-30)

        repairs = dtype == torch.bfloat16
        _, left, right = adaptive.step(
            left, right, query, key, v.float(), decay, beta, "weakest", turn=t if repairs else None
        )
        turn = torch.tensor([t], device="cuda", dtype=torch.int32) if repairs else None
        kernels.step(
            packed(q, k, v), a, b, A_log, dt_bias, pool, slots, output, KEY_HEADS, "weakest", turn, rank < columns
        )
        assert pool[..., rank:].abs().sum() == 0
        extra = loss(*plugin.split(pool, VALUE_DIM)) - loss(left, right)
        assert extra.max() < (1e-3 if dtype == torch.float32 else 0.02)  # false for NaN too
    basis = plugin.split(pool.float(), VALUE_DIM)[1]
    projection = basis.mT @ basis  # columns are orthonormal, or empty
    assert (projection @ projection - projection).abs().max() < (1e-3 if dtype == torch.float32 else 0.05)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_uneven_store_matches_the_reference(plugin, dtype):
    """Prompts and decode steps on states of different ranks, some dense, scattered over the pool."""
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm

    layers, total_slots = 2, 8
    generator = torch.Generator().manual_seed(5)
    # 16 columns on average. The first layer needs more than its row of the pool, the second less.
    first = [64] * 11 + [16] * 3 + [8] * 4 + [4] * 14
    second = [16] * 2 + [8] * 4 + [4] * 26
    columns = torch.stack([torch.tensor(x)[torch.randperm(HEADS, generator=generator)] for x in (first, second)])
    assert columns[0].sum() > HEADS * 16 and columns.sum() <= layers * HEADS * 16
    pool = torch.randn(layers, total_slots, HEADS * 16, VALUE_DIM + KEY_DIM, generator=generator).cuda().to(dtype)
    before = pool.clone()
    store = plugin.UnevenStore(pool, KEY_HEADS, VALUE_DIM, KEY_DIM, columns)
    if dtype == torch.bfloat16:
        assert store.turn is not None

    # The end of a prompt: states of a fast-falling spectrum, so that every rank has something to cut.
    slots = torch.tensor([6, 1, 3], device="cuda", dtype=torch.int32)
    shape = (layers, len(slots), HEADS)
    strengths = 0.8 ** torch.arange(KEY_DIM).float()
    dense = torch.randn(*shape, VALUE_DIM, KEY_DIM, generator=generator) * strengths
    dense = (dense @ torch.linalg.qr(torch.randn(KEY_DIM, KEY_DIM, generator=generator))[0]).cuda()
    store.compress(slice(0, 1), slots, dense[:1])  # layer by layer, as in groups of layers
    store.compress(slice(1, 2), slots, dense[1:])
    stored = store.expand(slice(0, layers), slots)
    tolerance = 1e-3 if dtype == torch.float32 else 0.03
    for layer, head in itertools.product(range(layers), range(HEADS)):
        size, exact = columns[layer, head].item(), dense[layer, :, head]
        if size != uneven.DENSE:
            exact = adaptive.expand(*adaptive.factor(exact, size))
        assert relative_error(stored[layer, :, head], exact) < tolerance
    # Nothing else was written: not the other slots, nor what the states leave free.
    free = [slot for slot in range(total_slots) if slot not in slots.tolist()]
    assert torch.equal(pool[:, free], before[:, free])
    assert torch.equal(store.expand(slice(1, 2), slots), stored[1:])

    # Decoding, with a padding request in between.
    batch = torch.tensor([6, 1, -1, 3], device="cuda", dtype=torch.int32)
    live = batch >= 0
    A_log = (-2 + 0.3 * torch.randn(HEADS, generator=generator)).cuda()
    dt_bias = torch.randn(HEADS, generator=generator).cuda()

    def random(*shape):
        return torch.randn(*shape, generator=generator).cuda().to(torch.bfloat16)

    for t, layer in itertools.product(range(20), range(layers)):
        if layer == 0:
            store.before_decode()
        q, k = random(len(batch), KEY_HEADS, KEY_DIM), random(len(batch), KEY_HEADS, KEY_DIM)
        v, a, b = random(len(batch), HEADS, VALUE_DIM), random(len(batch), HEADS), random(len(batch), HEADS)
        output = torch.full((len(batch), HEADS, VALUE_DIM), float("nan"), dtype=torch.bfloat16, device="cuda")
        old, old_pool = store.expand(slice(0, layers), slots), pool.clone()
        store.decode(layer, packed(q, k, v), a, b, A_log, dt_bias, batch, output)
        assert output[~live].abs().max() == 0

        query = l2norm(q[live].float().repeat_interleave(HEADS // KEY_HEADS, dim=1)) * KEY_DIM**-0.5
        key = l2norm(k[live].float().repeat_interleave(HEADS // KEY_HEADS, dim=1))
        decay, beta = (-A_log.exp() * F.softplus(a[live].float() + dt_bias)).exp(), b[live].float().sigmoid()
        new = store.expand(slice(0, layers), slots)
        assert torch.equal(new[1 - layer], old[1 - layer])

        # Compared with one step of the reference from the same stored numbers, by what each loses of the exact
        # new state. (Where two directions are about equally weak, either may go, so states can differ.)
        expected, exact = adaptive.dense_step(old[layer], query, key, v[live].float(), decay, beta)
        assert relative_error(output[live], expected) < 0.01
        reference = exact.clone()
        for size, _, head, numbers in store._members(slice(layer, layer + 1), slots):
            if size == uneven.DENSE:
                continue
            factors = old_pool.view(-1)[numbers].float().view(len(head), len(slots), -1, size).transpose(0, 1)
            token = [x[:, head] for x in (query, key, v[live].float(), decay, beta)]
            turn = None if store.turn is None else store.turn.item()
            _, left, right = adaptive.step(*plugin.split(factors, VALUE_DIM), *token, "weakest", turn=turn)
            reference[:, head] = adaptive.expand(left, right)
        extra = (new[layer] - exact).flatten(2).norm(dim=-1) - (reference - exact).flatten(2).norm(dim=-1)
        assert (extra / exact.flatten(2).norm(dim=-1)).max() < (1e-3 if dtype == torch.float32 else 0.02)
    assert torch.equal(pool[:, free], before[:, free])


def test_fused_gram_schmidt_matches_the_reference():
    from lowrank_qwen.sglang_adaptive import kernels

    generator = torch.Generator().manual_seed(3)
    columns = torch.randn(3, HEADS, KEY_DIM, RANK, generator=generator)
    columns[0] *= torch.logspace(0, -6, RANK)  # strongly graded columns
    columns[1, :, :, 5] = columns[1, :, :, 2] * 0.3  # a column that adds nothing
    columns[2, 0] = 0  # an empty state
    columns = columns.cuda()

    basis = kernels.gram_schmidt(columns)
    expected = adaptive._orthonormal(columns)
    assert (basis - expected).abs().max() < 1e-4
    assert basis[1, :, :, 5].abs().max() == 0 and basis[2, 0].abs().max() == 0

    states = torch.randn(4, HEADS, VALUE_DIM, 24, generator=generator) @ torch.randn(
        4, HEADS, 24, KEY_DIM, generator=generator
    )
    left, right = adaptive.factor(states.cuda(), RANK, orthonormal=kernels.gram_schmidt)
    expected_left, expected_right = adaptive.factor(states.cuda(), RANK)
    assert relative_error(adaptive.expand(left, right), adaptive.expand(expected_left, expected_right)) < 1e-3


@pytest.mark.parametrize("family", ["qwen3_5.Qwen3_5TextConfig", "qwen4_exp.Qwen4ExpTextConfig"])
def test_state_pool_of_every_model_family(plugin, family, monkeypatch):
    """SGLang reads the shape of the recurrent states from the model's configuration."""
    import importlib

    from sglang.srt.configs import qwen3_next

    monkeypatch.setattr(qwen3_next, "linear_attn_tp_size", lambda: 1)  # otherwise from a running server
    module, name = family.split(".")
    config = getattr(importlib.import_module(f"sglang.srt.configs.{module}"), name)(
        num_hidden_layers=8,
        full_attention_interval=4,
        linear_num_key_heads=KEY_HEADS,
        linear_num_value_heads=HEADS,
        linear_key_head_dim=KEY_DIM,
        linear_value_head_dim=VALUE_DIM,
    )
    params = config.mamba2_cache_params
    assert params.shape.temporal == (HEADS, VALUE_DIM + KEY_DIM, RANK)
    assert list(params.layers) == [0, 1, 2, 4, 5, 6]
