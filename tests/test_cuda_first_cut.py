"""The first cut in plain CUDA (`sglang_adaptive.cuda.first_cut`) against the one in PyTorch. Needs a GPU."""

import pytest
import torch

from lowrank_qwen import uneven

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="the kernels need a GPU")
pytest.importorskip("lowrank_qwen.sglang_states")

DIM, LAYERS, SLOTS = 128, 5, 9


@pytest.mark.parametrize("int8", [False, True], ids=["bf16", "int8"])
# Qwen3.5-4B and 9B, and the 27B; with KDA GLM-5.3-Flash on four GPUs, and Kimi Linear
@pytest.mark.parametrize("HEADS, kda", [(32, False), (48, False), (16, True), (32, True)])
@pytest.mark.parametrize(
    "case", ["usual", "flat", "few tokens", "one token", "nothing", "huge", "tiny", "uneven lines"]
)
def test_first_cut_loses_no_more_than_the_one_in_pytorch(case, HEADS, kda, int8, monkeypatch):
    from lowrank_qwen.sglang_adaptive import cuda
    from lowrank_qwen.sglang_adaptive.delayed import INT8_ROW, DelayedStore
    from lowrank_qwen.sglang_kda.store import KdaStore

    monkeypatch.setattr(cuda, "ENABLED", frozenset(["decode"]))
    generator = torch.Generator("cuda").manual_seed(0)

    def random(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    sizes = torch.tensor([4, 8, 16, uneven.DENSE, 4, 8, 16, 4] * (HEADS // 8))
    columns = torch.stack([sizes.roll(layer) for layer in range(LAYERS)])
    kind = KdaStore if kda else DelayedStore
    rows = HEADS * (16 + kind.rows_of_buffer(8, int8)) + kind.rows_beside(columns, int8)
    pool = torch.zeros(LAYERS, SLOTS, INT8_ROW if int8 else 2 * DIM, rows, dtype=torch.bfloat16, device="cuda")
    if kda:
        store = KdaStore(pool, HEADS, DIM, DIM, columns, 8, int8=int8)
    else:
        store = DelayedStore(pool, 16, DIM, DIM, columns, 8, "weakest", int8)
    assert store.first_cut
    slots = torch.tensor([5, 0, 7, 2, 3], dtype=torch.int32, device="cuda")
    batch = (LAYERS, len(slots), HEADS)

    tokens = {"few tokens": 3, "one token": 1}.get(case, DIM)
    fall = 1 if case == "flat" else 0.8
    dense = random(*batch, DIM, tokens) * fall ** torch.arange(tokens, device="cuda") @ random(*batch, tokens, DIM)
    dense = dense * {"nothing": 0, "huge": 1e15, "tiny": 1e-15}.get(case, 1)
    if case == "uneven lines":
        dense = dense * 10 ** random(*batch, DIM, 1)  # with much more PyTorch's squares overflow

    def size_of(states):
        return states.double().flatten(-2).norm(dim=-1)

    lost, kept, size = {}, {}, size_of(dense).clamp_min(1e-30)
    # In groups of layers, as `PromptStates` calls it. The last one is smaller.
    groups = [slice(start, min(start + 2, LAYERS)) for start in range(0, LAYERS, 2)]
    for kind in ("torch", "cuda"):
        pool.fill_(float("nan"))
        if kda:  # full buffers and faded channels, which `compress` has to clear
            store.decays[:], store.marks[:] = 0.5, 255
        else:
            store.totals[:] = 0
        for layers in groups:
            if kind == "cuda":
                store.compress(layers, slots, dense[layers])
            elif case not in ("huge", "tiny"):  # PyTorch's squares are beyond float32
                store.cut(layers, slots, dense[layers])
            else:
                factor = 1e-15 if case == "huge" else 1e15
                store.cut(layers, slots, dense[layers] * factor)
        if not kda:
            store.totals[:, slots.long()] = float("inf")
        elif kind == "torch":  # `cut` leaves that to `compress`
            store.decays[:, :, slots.long()], store.marks[:, slots.long()] = 1, 0
        free = [slot for slot in range(SLOTS) if slot not in slots.tolist()]
        assert pool[:, free].isnan().all()
        states = store.expand(slice(0, LAYERS), slots).double()
        if kind == "torch" and case in ("huge", "tiny"):
            states /= factor
        lost[kind] = size_of(states - dense) / size
        kept[kind] = (states * dense).flatten(-2).sum(-1) / size**2
    for name in (4, 8, 16, uneven.DENSE):
        chosen = (columns == name).cuda()[:, None].expand(batch)
        torch_lost, cuda_lost = lost["torch"][chosen], lost["cuda"][chosen]
        print(
            f"size {name}: lost {cuda_lost.mean():.5f}, at most {cuda_lost.max():.4f}, "
            f"with PyTorch {torch_lost.mean():.5f}, at most {torch_lost.max():.4f}"
        )
        # False for NaN too.
        assert cuda_lost.mean() < 1.03 * torch_lost.mean() + 0.0002 and cuda_lost.max() < 1.2 * torch_lost.max() + 0.005
    # Rounding must not make states smaller or larger: the tensor cores cut numbers off unless they are rounded first.
    assert abs((kept["cuda"] - kept["torch"]).mean()) < 2e-4
