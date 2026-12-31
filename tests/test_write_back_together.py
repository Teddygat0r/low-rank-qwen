"""When GPUs with requests of their own (`--attn-dp-size`) write their buffers back. Runs without a GPU."""

import random

import pytest

pytest.importorskip("lowrank_qwen.sglang_states")


class Gpu:
    """The part of a `DelayedStore` that decides when to write back."""

    period = 8

    def __init__(self, common: bool, steps: int = 0):
        self.common, self.steps, self.common_pass = common, steps, None
        self.buffered, self.written_after = 0, []

    def fold(self, slots):
        self.buffered = 0
        self.written_after.append(self.now)

    def run(self, now: int, decodes: bool):
        from lowrank_qwen.sglang_adaptive.delayed import DelayedStore

        self.now, self.common_pass = now, now if self.common else None
        if decodes:
            assert self.buffered == self.steps % self.period, "the next token goes behind those in the buffer"
            self.buffered += 1
            DelayedStore.after_decode(self, None)
            assert self.buffered < self.period


@pytest.mark.parametrize("common", [True, False])
def test_gpus_write_back_after_the_same_passes(common):
    gpus, chance = [Gpu(common) for _ in range(8)], random.Random(0)
    for now in range(1, 201):  # some passes have prompts or nothing at all for a GPU
        for gpu in gpus:
            gpu.run(now, decodes=chance.random() < 0.7)
    for now in range(201, 401):
        for gpu in gpus:
            gpu.run(now, decodes=True)
    late = {tuple(now for now in gpu.written_after if now > 208) for gpu in gpus}
    if common:
        assert late == {tuple(range(216, 401, 8))}
    else:
        assert len(late) > 1  # what this is about: every GPU at moments of its own


def test_alone_every_eighth_token():
    gpu = Gpu(common=False)
    for now in range(1, 33):
        gpu.run(now, decodes=True)
    assert gpu.written_after == [8, 16, 24, 32]
