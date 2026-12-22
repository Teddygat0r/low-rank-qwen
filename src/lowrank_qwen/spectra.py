"""How many directions the recurrent states of a model really need, and the ranks that follow from it.

A `Spectra` file is recorded once per model from dense states (`scripts/record_spectra.py`).
Two published methods choose their ranks from such spectra; the formulas are theirs:

* SinkState (arXiv 2611.14246) keeps, in every single state, the directions whose singular
  value is at least `epsilon` times the largest one (`relative_ranks`).
* FastRebase (arXiv 2612.28739) fixes one rank per head beforehand, large enough to keep a
  share of the energy that depends on how slowly the head forgets (`calibrated_ranks`).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch


@dataclasses.dataclass
class Spectra:
    singular_values: torch.Tensor
    """`[prompts, layers, heads, directions]`, largest first: the states at the end of each prompt."""
    log_decay: torch.Tensor
    """`[layers, heads]`: the log of the forget gate, averaged over all tokens."""

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(dataclasses.asdict(self), path)

    @classmethod
    def load(cls, path: str | Path) -> Spectra:
        return cls(**torch.load(path, weights_only=True))


def relative_ranks(spectra: Spectra, epsilon: float) -> torch.Tensor:
    """`[prompts, layers, heads]`: directions with a singular value of at least `epsilon` times the largest."""
    values = spectra.singular_values
    return (values >= epsilon * values[..., :1]).sum(-1)


def calibrated_ranks(spectra: Spectra, floor: int = 4, cap: int | None = None) -> torch.Tensor:
    """FastRebase's rank per head, `[layers, heads]`; 0 marks a head that stays dense (Eq. 16 and 17).

    `cap` defaults to half the number of directions, the paper's setting.
    """
    energy = spectra.singular_values.double().square()
    retained = (energy.cumsum(-1) / energy.sum(-1, keepdim=True).clamp_min(1e-300)).mean(
        0
    )  # [layers, heads, directions]
    memory_length = 1 / (1 - spectra.log_decay.double().exp()).clamp_min(1e-12)
    target = 1 - 1 / memory_length
    ranks = ((retained < target[..., None]).sum(-1) + 1).clamp_min(floor)
    return torch.where(ranks <= (cap or energy.shape[-1] // 2), ranks, 0)
