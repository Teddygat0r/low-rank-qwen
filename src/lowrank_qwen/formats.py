"""Size and memory traffic of every recurrent-state format, from the ranks a model's real states need.

Keys are the names `slurm/env.sh` serves the formats under. Everything is counted per state
(one head of one layer of one request) as if stored without gaps, buffers included.
"""

from __future__ import annotations

import dataclasses

from lowrank_qwen.spectra import Spectra, calibrated_ranks, relative_ranks

KEY_DIM = VALUE_DIM = 128  # of all Qwen3.5 models
ROW = 4 * (KEY_DIM + VALUE_DIM)  # bytes of one float32 direction (or buffered token)
DENSE = 4 * KEY_DIM * VALUE_DIM  # bytes of one float32 state


@dataclasses.dataclass(frozen=True)
class Format:
    kept: float
    """Bytes in GPU memory."""
    step: float
    """Bytes read and written per token, on average over a clean-up period, without the clean-up."""
    clean_up: float = 0
    """Bytes read and written by folding in buffered tokens, per token."""


def _adaptive(rank: int, bits: int = 32) -> Format:
    kept = rank * ROW * bits / 32
    return Format(kept, step=2 * kept)


def _sinkstate(spectra: Spectra, epsilon=1e-2, buffer=8) -> Format:
    rank = relative_ranks(spectra, epsilon).float()
    core = (rank * ROW).where(rank < 64, DENSE).mean().item()
    # A token reads the factors and, on average, half the buffer, and appends one row. Every
    # `buffer` tokens the factors and the buffer are read once more and the factors rewritten.
    return Format(
        core + buffer * ROW, step=core + (buffer - 1) / 2 * ROW + ROW, clean_up=(2 * core + buffer * ROW) / buffer
    )


def _fastrebase(spectra: Spectra, interval=16, carried=4) -> Format:
    rank = calibrated_ranks(spectra).float()
    core = (rank * ROW).where(rank > 0, DENSE).mean().item()
    return Format(
        core + (interval + carried) * ROW,
        step=core + (carried + (interval - 1) / 2) * ROW + ROW,
        clean_up=(2 * core + (interval + carried) * ROW) / interval,
    )


def _leapquant(window=16, compensators=4) -> Format:
    row = ROW / 2  # the buffer is bfloat16, the compensator tokens float16
    core = KEY_DIM * VALUE_DIM + ROW + compensators * row  # int8 state and its float32 scales
    return Format(
        core + window * row, step=core + (window - 1) / 2 * row + row, clean_up=(2 * core + window * row) / window
    )


def formats(spectra: Spectra) -> dict[str, Format]:
    return {
        "dense": Format(DENSE, step=2 * DENSE),
        "dense-bf16": Format(DENSE / 2, step=DENSE),
        "adaptive-r16-rotate": _adaptive(16),
        "adaptive-r8-rotate": _adaptive(8),
        "adaptive-r16-rotate-bf16": _adaptive(16, bits=16),
        "adaptive-r8-rotate-bf16": _adaptive(8, bits=16),
        "sinkstate": _sinkstate(spectra),
        "fastrebase": _fastrebase(spectra),
        "leapquant": _leapquant(),
    }
