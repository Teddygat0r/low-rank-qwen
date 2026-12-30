"""Uneven ranks: every state gets the memory it needs instead of the same rank everywhere.

Some heads forget within a few tokens and hold two or three directions, others remember for
thousands of tokens and hold far more than 16. And an error matters much more in some heads than
in others. `lowrank_qwen.calibrate` measures once per model what every state costs at every
rank; `allocate` then spends a given amount of memory where it saves the most.

Memory is counted in columns: one direction of a state, `value_dim + key_dim` numbers. A state of
rank `r` takes `r` columns. The full 128 x 128 matrix takes 64, no more than rank 64 would, so
the most demanding states stay dense: no error, and no low-rank update to pay for.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

DENSE = 64
"""Columns of a dense 128 x 128 state."""

SHIPPED = Path(__file__).parent / "ranks"
"""Measured costs of Qwen3.5-4B, 9B and 27B, Qwen4-35B-A3B and GLM-5.3-Flash, so that uneven ranks work without a calibration."""

RANKS = (4, 8, 16)
"""Ranks to choose from besides dense. The fused kernel needs powers of two, and is slow above 16.

Allowing rank 2 as well made the drift 3% smaller on chats at 16 columns on average (4B), and one more
kernel call per layer.
"""


def calibrated_file(model: str | Path) -> Path:
    """Where `lowrank_qwen.calibrate` puts the costs of a model, given by name or path, unless told otherwise."""
    return Path("artifacts/ranks") / f"{Path(model).name}.pt"


def cost_file(model: str) -> Path:
    """The measured costs of a model, given by name or path.

    What `lowrank_qwen.calibrate` wrote in the working directory comes first, then the costs that
    this package ships (only `output`, the ones `load_columns` reads). Raises if there is neither.
    """
    calibrated = calibrated_file(model)
    for path in (calibrated, SHIPPED / calibrated.name):
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no ranks for {model}: python -m lowrank_qwen.calibrate --model-path {model} measures them ({calibrated})"
    )


def ranks_for(period: int, rank_16: bool = False) -> tuple[int, ...]:
    """The ranks to choose from when states are cut back every `period` tokens (`sglang_adaptive.delayed`).

    Up to 8 tokens, ranks up to 8 keep the work on 16 rows, and rank 16 is only used where `rank_16` asks for it. For
    16 tokens it takes 32 rows at any rank.
    """
    return (4, 8) if 1 < period <= 8 and not rank_16 else RANKS


def allocate(
    cost: torch.Tensor, average: int, ranks: tuple[int, ...] = RANKS, most_dense: int | None = None
) -> torch.Tensor:
    """Columns for every state, `average` per state in total, with a small summed cost.

    `cost` `[states, 129]` holds the cost of every state at ranks 0 to 128. Returns
    `[states]` with values from `ranks` and `DENSE`.

    With a fixed price per column every state picks its own best rank, and that choice is optimal
    for the number of columns it adds up to. The price is raised until the memory suffices; what
    is then left over goes to the states where it saves most per column.

    At most `most_dense` states stay dense, if given: those that lose most at the highest rank.
    """
    columns = torch.tensor([*ranks, DENSE])
    cost = torch.cat([cost[:, list(ranks)], torch.zeros_like(cost[:, :1])], dim=1).double()
    if most_dense is not None:
        cost[cost[:, -2].argsort(descending=True, stable=True)[most_dense:], -1] = torch.inf
    budget = average * len(cost)
    if budget < len(cost) * ranks[0]:
        raise ValueError(f"at least {ranks[0]} columns per state are needed, got {average}")

    def choice(price: float) -> torch.Tensor:
        return (cost + price * columns).argmin(dim=1)

    cheap, dear = 0.0, 1.0 + 2 * cost[cost.isfinite()].max().item()
    for _ in range(100):
        price = (cheap + dear) / 2 if cheap == 0 and dear > 1e-30 else (cheap * dear) ** 0.5
        if columns[choice(price)].sum() > budget:
            cheap = price
        else:
            dear = price
    level = choice(dear)
    while True:
        extra = columns - columns[level][:, None]
        saved = cost.gather(1, level[:, None]) - cost
        affordable = (extra > 0) & (extra <= budget - columns[level].sum()) & (saved > 0)
        if not affordable.any():
            return columns[level]
        best = torch.where(affordable, saved / extra.clamp_min(1), -1.0).argmax().item()
        level[best // len(columns)] = best % len(columns)


def load_columns(
    path: str | Path, average: int, layers: int, heads: int, period: int = 1, rank_16: bool = False
) -> torch.Tensor:
    """The columns `[layers, heads]` of every state of the model whose costs are in `path`."""
    cost = torch.load(path, weights_only=True)["costs"]["output"]
    if len(cost) != layers * heads:
        raise ValueError(f"{path} holds {len(cost)} states, the model has {layers * heads}")
    return allocate(cost, average, ranks_for(period, rank_16)).view(layers, heads)


@dataclasses.dataclass(frozen=True)
class Group:
    """The heads of one layer that share a format."""

    columns: int
    heads: torch.Tensor

    @property
    def dense(self) -> bool:
        return self.columns == DENSE


def groups(columns: torch.Tensor) -> list[Group]:
    """The groups of one layer, from the columns `[heads]` of its states."""
    return [Group(c, (columns == c).nonzero()[:, 0]) for c in columns.unique().tolist()]


def places(columns: torch.Tensor, row_size: int) -> torch.Tensor:
    """Where each state `[layers, heads]` goes in rows of `row_size` columns, one row per layer.

    Layers need different amounts, but the pool has rows of one size, so a state may sit in
    another layer's row. Returns the row and the first column of every state, `[layers, heads, 2]`.
    The largest go first, each into the first row with room for it. That leaves no gaps if every size divides all larger
    ones, and all but dense states divide the row. A row that is no multiple of `DENSE` holds fewer dense
    states than its size suggests (`allocate`: `most_dense`).
    """
    result = torch.zeros(*columns.shape, 2, dtype=torch.long)
    sizes, used = columns.flatten(), [0] * columns.shape[0]
    for index in sizes.argsort(descending=True, stable=True).tolist():
        size = int(sizes[index])
        row = next((row for row, taken in enumerate(used) if taken + size <= row_size), None)
        if row is None:
            raise ValueError(f"{sizes.sum()} columns do not fit into {columns.shape[0]} rows of {row_size}")
        result.view(-1, 2)[index] = torch.tensor([row, used[row]])
        used[row] += size
    return result
