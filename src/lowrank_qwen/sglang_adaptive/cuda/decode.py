"""One token for the states of a layer in plain CUDA (`decode.cu`), with the interface of `DelayedStore.decode`.

`run` also launches the kernel for several tokens per request (`check.py`)."""

import ctypes
import functools
import weakref

import torch

from lowrank_qwen import uneven
from lowrank_qwen.sglang_adaptive.cuda.launch import function, launch

RANKS, PERIODS = (4, 8), (4, 8)
WARPS = 4  # per group: a full-size state, 2 states of rank 16, or 4 of the ranks in `RANKS`


class _Member(ctypes.Structure):
    _fields_ = [("first_row", ctypes.c_uint32), ("head", ctypes.c_int32), ("rank", ctypes.c_int32)]


class _MemberInTwoPieces(ctypes.Structure):  # KDA in int8
    _fields_ = [*_Member._fields_, ("second_row", ctypes.c_uint32)]


@functools.cache
def _layer_type(heads: int, kda: bool, member: type):
    copies = [("next_copy", ctypes.c_int64)] if kda else []

    class Layer(ctypes.Structure):
        _fields_ = [
            *((name, ctypes.c_uint32) for name in ("slot_rows", "buffer_row", "strongest_row")),
            *((name, ctypes.c_int32) for name in ("full", "middle", "low")),
            *copies,
            ("members", member * heads),
        ]

    return Layer


def _plan(store):
    """For every layer: the table that the kernel takes, and `append_groups` of the states it cannot read."""
    plan = []
    first_rows, kda = store.first_rows.tolist(), hasattr(store, "marks")
    second_rows = store.strongest_rows.tolist() if kda and store.int8 else None
    for layer, columns in enumerate(store.columns.tolist()):
        full = [head for head, size in enumerate(columns) if size == uneven.DENSE]
        middle = [head for head, size in enumerate(columns) if size == 16]
        low = [head for head, size in enumerate(columns) if size in RANKS]
        buffer_row = store.layer_buffers[layer]
        member = _MemberInTwoPieces if second_rows else _Member
        members = [
            member(first_rows[layer][head], head, columns[head], *([second_rows[layer][head]] if second_rows else []))
            for head in full + middle + low
        ]
        table = _layer_type(store.heads, kda, member)(
            *(store.slot_rows, buffer_row, buffer_row - store.heads),
            *(len(full), len(middle), len(low)),
            *((store.decays[layer, 0].numel(),) if kda else ()),
        )
        table.members[: len(members)] = members
        others = torch.tensor([size not in (*RANKS, 16, uneven.DENSE) for size in columns])
        plan.append((table, [(False, *store._table(layer, others))] if others.any() else []))
    return plan


_PLANS = weakref.WeakKeyDictionary()


def can_read(store) -> bool:
    return store.pool.dtype == torch.bfloat16 and store.period in PERIODS and store.key_dim == 128


def run(source, name, store, layer, mixed, a, b, A_log, dt_bias, slots, out, position, *more, tokens=1) -> list:
    """Launch a kernel that reads all states of a layer, for `tokens` tokens per request; `more` are its last arguments.

    `store` may also be a `KdaStore`, which has `decays` and `marks` instead of `totals`, and gates per key coordinate.
    Returns `append_groups` of the states it cannot read.
    """
    if store not in _PLANS:
        _PLANS[store] = _plan(store)
    table, others = _PLANS[store][layer]
    requests, (_, heads, value_dim) = len(slots), out.shape
    assert len(mixed) == len(a) == len(b) == len(out) == requests * tokens
    assert mixed.shape[1] == 2 * store.key_heads * store.key_dim + heads * value_dim
    assert all(x.is_contiguous() for x in (mixed, a, b, A_log, dt_bias, slots, out))
    assert all(x.dtype == torch.bfloat16 for x in (mixed, a, b, out))
    assert A_log.dtype == torch.float32 and dt_bias.dtype in (torch.float32, torch.bfloat16)
    assert slots.dtype == torch.int32, slots.dtype
    # Threads load 8 bytes at once, and the copy engine 16.
    assert mixed.data_ptr() % 8 == 0 and out.data_ptr() % 8 == 0 and store.pool.data_ptr() % 16 == 0
    defines = (f"INT8={int(store.int8)}", f"PERIOD={store.period}", f"HEADS={heads}", f"KEY_HEADS={store.key_heads}")
    defines += (f"BIAS_BF16={int(dt_bias.dtype == torch.bfloat16)}",)  # as the model was loaded
    if hasattr(store, "marks"):
        totals, gates = store.decays[layer], (store.marks[layer], store.gate_bound or 0.0, store.least_log_gate)
        defines += ("KDA=1",)
    else:
        totals, gates = store.totals[layer], ()
    defines += (f"RANK_16={int(table.middle > 0)}", f"TOKENS={tokens}")
    groups = table.full + -(-(2 * table.middle + table.low) // WARPS)  # per request
    if groups:
        assert store.pool.nbytes < 2**32 * 272  # it counts rows (of at least 272 bytes) in 32 bits
        launch(
            function(source, name, defines),
            (groups, requests, 1) if tokens == 1 else (requests, groups, 1),  # see `share_out` in `state.h`
            (32 * WARPS, 1, 1),
            *(mixed, a, b, A_log, dt_bias, out, store.pool, totals, slots, position),
            *(store.key_dim**-0.5, requests, *gates, table, *more),
        )
    return others


def decode(store, layer, mixed, a, b, A_log, dt_bias, slots, out) -> None:
    inputs, others = (mixed, a, b, A_log, dt_bias, slots, out), store.append_groups[layer]
    if can_read(store):
        others = run("decode.cu", "decode", store, layer, *inputs, store.position)
    if others:
        store.append(layer, others, *inputs)
