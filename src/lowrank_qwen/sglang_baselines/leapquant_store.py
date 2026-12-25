"""LeapQuant (arXiv 2609.38166): 8-bit states that are requantised once every 16 tokens.

This runs the authors' own kernels (github.com/leapquant/LeapQuant, made for vLLM) unchanged;
only the hand-over between SGLang and those kernels is ours. Needs the environment built by
`scripts/setup_leapquant.sh`.
"""

from __future__ import annotations

import functools

import torch
from leapquant import kernels as leapquant_kernels
from leapquant.state import LeapQuantState

from lowrank_qwen.sglang_states import StateStore


class LeapQuantStore(StateStore):
    """The 8-bit state lives at the start of each dense slot of the pool, as in LeapQuant's vLLM plug-in."""

    def __init__(self, pool, key_heads, window: int = 16):
        super().__init__(pool, key_heads)
        # All layers have the same shape, so they can share the compiled kernels.
        for name in ("make_gdn_step", "make_flush"):
            maker = getattr(leapquant_kernels, name)
            if not hasattr(maker, "cache_info"):
                setattr(leapquant_kernels, name, functools.lru_cache(maxsize=None)(maker))
        self.layers = [LeapQuantState(layer, H=key_heads, L=window) for layer in pool]
        # One tensor over all layers instead of one per layer, so that `reset` is one operation.
        self.counts, self.weights, self.decays = (
            torch.stack([getattr(layer, name) for layer in self.layers]) for name in ("hcnt", "Wbuf", "Pbuf")
        )
        for index, layer in enumerate(self.layers):
            layer.hcnt, layer.Wbuf, layer.Pbuf = self.counts[index], self.weights[index], self.decays[index]

    def reset(self, slots):
        self.counts[:, slots] = 0
        self.weights[:, slots] = 0
        self.decays[:, slots] = 1

    def decode(self, layer, mixed, a, b, A_log, dt_bias, slots, out):
        self.layers[layer].decode(self.pool[layer], mixed, a, b, A_log, dt_bias, slots, out)

    def expand(self, layers, slots):
        for index in range(layers.start, layers.stop):
            self.layers[index].dequantize(self.pool[index], slots)
        return self.pool[layers, slots]

    def compress(self, layers, slots, dense):
        self.pool[layers, slots] = dense
        for index in range(layers.start, layers.stop):
            self.layers[index].quantize(self.pool[index], slots)
