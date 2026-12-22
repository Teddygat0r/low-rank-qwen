"""Record the singular values and forget gates of a model's dense states while it reads prompts."""

from __future__ import annotations

import torch

from lowrank_qwen.sglang_states import DenseStore
from lowrank_qwen.spectra import Spectra


class SpectraRecorder(DenseStore):
    """SGLang's stock dense states, plus a `Spectra` file that is rewritten after every `SAVE_EVERY` prompts.

    Prompts must arrive one at a time and fit into one forward pass, so that every state seen
    is the final state of one prompt.
    """

    SAVE_EVERY = 16

    def __init__(self, pool, key_heads, path: str):
        super().__init__(pool, key_heads)
        self.path = path
        self.log_decay = torch.zeros(pool.shape[0], pool.shape[2], dtype=torch.float64, device=pool.device)
        self.tokens = 0
        self.values: list[torch.Tensor] = []

    def compress(self, layers, slots, dense):
        assert len(slots) == 1 and len(dense) == len(self.pool), "send prompts one at a time"
        super().compress(layers, slots, dense)
        states = dense[:, 0].double()
        energy = torch.linalg.eigvalsh(states.mT @ states).flip(-1).clamp_min(0)
        self.values.append(energy.sqrt().float().cpu())
        if len(self.values) % self.SAVE_EVERY == 0:
            Spectra(torch.stack(self.values), (self.log_decay / self.tokens).cpu()).save(self.path)

    def saw_prompt(self, layer, log_decay):
        self.log_decay[layer] += log_decay[0].double().sum(0)
        if layer == 0:
            self.tokens += log_decay.shape[1]
