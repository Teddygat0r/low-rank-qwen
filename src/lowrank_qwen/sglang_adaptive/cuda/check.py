"""The check of guessed tokens in plain CUDA (`check.cu`) and the small steps around it, for `guessing.GuessingStore`."""

import torch

from lowrank_qwen.sglang_adaptive.cuda import decode
from lowrank_qwen.sglang_adaptive.cuda.launch import function, launch

TOKENS = (2, 4)


def can_read(store) -> bool:
    return decode.can_read(store) and store.tokens in TOKENS


def check(store, layer, *inputs) -> list:
    """`GuessingStore.check` for the states that the kernel can read. Returns `append_groups` of the others."""
    more = (store.filled, store.counts[:1])
    return decode.run("check.cu", "check", store, layer, *inputs, *more, tokens=store.tokens)


def _small(name: str, store, groups: int, *arguments) -> None:
    kernel = function("guesses.cu", name, (f"HEADS={store.heads}", f"PERIOD={store.period}"))
    launch(kernel, (groups, 1, 1), (32, 1, 1), *arguments)


def close(store, slots) -> None:
    """Mark the rows that do not count as empty, for the write-back, and call the buffers empty from then on."""
    layers, all_slots = store.totals.shape[:2]
    slots = slots.int().contiguous()
    _small("close", store, len(slots), store.totals, slots, store.filled, layers, all_slots)


def accept(store, slots, last) -> None:
    """`GuessingStore.accept`."""
    slots, last = slots.int().contiguous(), last.long().contiguous()
    assert len(slots) == len(last)
    _small("accept", store, -(-len(slots) // 32), slots, last, store.filled, store.counts[1:], len(slots))
