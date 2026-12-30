"""Cut the full states after a prompt with the kernel in `first_cut.cu`."""

import ctypes
import itertools

import torch

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.sglang_adaptive.cuda.fold import DIRECTIONS
from lowrank_qwen.sglang_adaptive.cuda.launch import function, launch

_seeds = itertools.count(1)  # so that every cut rounds with other random numbers


def can_cut(store) -> bool:
    sizes = set(store.columns.unique().tolist())
    built = sizes <= {4, 8, 16, uneven.DENSE} and store.pool.dtype == torch.bfloat16 and store.rule == "weakest"
    return built and store.key_dim == store.value_dim == 128


def first_cut(store, layers: slice, slots: torch.Tensor, dense: torch.Tensor) -> None:
    """`DelayedStore.compress` without emptying the buffers."""
    dense, slots = dense.float().contiguous(), slots.int()
    # The tables number the states as `totals` does, or for KDA as `decays`, which has two copies of every slot.
    pool_slots = store.pool.shape[1] * (2 if hasattr(store, "decays") else 1)
    for size, states, first_rows, _, strongest_rows in store.fold_groups:
        # The tables have the states of all layers in order.
        before, here = (int((store.columns[x] == size).sum()) for x in (slice(0, layers.start), layers))
        if not here:
            continue
        states, first_rows, strongest_rows = (x[before : before + here] for x in (states, first_rows, strongest_rows))
        rank = 0 if size == uneven.DENSE else size
        defines = (f"RANK={rank}", f"INT8={int(store.int8)}")
        if not rank and store.int8 and hasattr(store, "decays"):
            defines += ("KDA=1",)
        kernel = function("first_cut.cu", "first_cut", defines)
        probe = adaptive._probe(store.value_dim, rank or DIRECTIONS, dense.device)
        seed = ctypes.c_uint32(next(_seeds) * 0x9E3779B1 & 0xFFFFFFFF)
        tables = (dense, slots, states, first_rows, strongest_rows)
        numbers = (store.slot_rows, store.heads, pool_slots, layers.start, seed)
        launch(kernel, (len(slots), here, 1), (128, 1, 1), store.pool, *tables, *numbers, probe)
