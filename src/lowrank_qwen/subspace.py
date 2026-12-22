"""Fixed low-rank subspaces for the recurrent state of Gated DeltaNet layers.

A Gated DeltaNet layer keeps one state matrix per value head. With `k` the L2-normalised key
and `u` the value-side update, the state is a decayed sum of outer products of `k` and `u`, so
its key side lives in `key_dim` dimensions. If every key and query is first mapped into a fixed
subspace with orthonormal basis `P` of shape `[key_dim, rank]`, the state never leaves that
subspace and can be stored with `rank` instead of `key_dim` entries on its key side. This is
the construction of SPARE (arXiv 2611.07552, Eq. 5, 10 and 11).

This module holds the three pieces that turn calibration data into such bases:

* `StateStats`: per-head statistics gathered on calibration text.
* `allocate_ranks`: how many dimensions each head gets (uniform, or the paper's greedy
  heterogeneous allocation, Sec. 3.2).
* `build_basis`: the basis itself (state PCA as in the paper, plus simpler alternatives).

Throughout, tensors over heads are indexed `[layer, head, ...]`, where `layer` runs over the
linear-attention layers only and `head` over value heads.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

ALLOCATIONS = ("uniform", "greedy")


@dataclass
class StateStats:
    """Calibration statistics of the dense model, one entry per (linear layer, value head)."""

    layer_ids: list[int]
    """Index in the model's layer stack of each linear-attention layer."""
    state_moment: torch.Tensor
    """`[L, H, K, K]`: mean over sampled states of the key-side second moment (Eq. 6)."""
    unit_state_moment: torch.Tensor
    """`[L, H, K, K]`: the same, with every state first scaled to unit energy."""
    key_moment: torch.Tensor
    """`[L, H, K, K]`: mean over tokens of the outer product of the normalised key."""
    spectrum: torch.Tensor
    """`[L, H, K]`: mean over sampled states of sigma_j^2 / ||S||_F^2, descending in j (Eq. 8)."""
    r95: torch.Tensor
    """`[N, L, H]`: per sampled state, the smallest rank keeping 95% of its energy (Eq. 3)."""
    meta: dict = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.__dict__, path)

    @classmethod
    def load(cls, path: str | Path) -> StateStats:
        return cls(**torch.load(path, map_location="cpu", weights_only=True))


@dataclass
class Basis:
    """One projection basis per head, zero-padded to a common width.

    `vectors[l, h, :, :ranks[l, h]]` are the orthonormal basis vectors of head `h` in linear
    layer `l`; the remaining columns are zero, so a head with a smaller rank simply leaves part
    of the padded state unused.
    """

    layer_ids: list[int]
    vectors: torch.Tensor
    """`[L, H, K, R]` float32, with `R` the largest rank of any head."""
    ranks: torch.Tensor
    """`[L, H]` int64."""
    renormalize: bool = False
    """Rescale projected keys and queries back to unit length.

    The paper does not: a projected key is shorter than the unit key the model was trained
    with, by however much of it lies outside the subspace.
    """
    meta: dict = field(default_factory=dict)

    @property
    def width(self) -> int:
        """Key-side width of the stored state (the largest rank)."""
        return self.vectors.shape[-1]

    def for_layer(self, layer_id: int) -> torch.Tensor:
        """`[H, K, R]` basis of one linear-attention layer, addressed by its model layer index."""
        return self.vectors[self.layer_ids.index(layer_id)]

    def state_bytes(self, value_dim: int, bytes_per_entry: int = 4) -> int:
        """Recurrent-state storage per request if each head stores exactly its own rank."""
        return int(self.ranks.sum()) * value_dim * bytes_per_entry

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tensors = {
            "vectors": self.vectors.float().contiguous(),
            "ranks": self.ranks.long().contiguous(),
            "layer_ids": torch.tensor(self.layer_ids, dtype=torch.long),
        }
        metadata = {"meta": json.dumps(self.meta), "renormalize": json.dumps(self.renormalize)}
        save_file(tensors, str(path), metadata=metadata)

    @classmethod
    def load(cls, path: str | Path) -> Basis:
        with safe_open(str(path), framework="pt") as f:
            return cls(
                layer_ids=f.get_tensor("layer_ids").tolist(),
                vectors=f.get_tensor("vectors"),
                ranks=f.get_tensor("ranks"),
                renormalize=json.loads(f.metadata()["renormalize"]),
                meta=json.loads(f.metadata()["meta"]),
            )


def allocate_ranks(
    spectrum: torch.Tensor,
    mean_rank: int,
    allocation: str = "uniform",
    min_rank: int = 4,
    max_rank: int = 64,
) -> torch.Tensor:
    """Split a budget of `mean_rank` dimensions per head over all heads. Returns `[L, H]`.

    `uniform` gives every head `mean_rank`. `greedy` is the paper's heterogeneous allocation:
    every head starts at `min_rank`, and the remaining budget goes, one dimension at a time, to
    the head whose next singular direction carries the largest share of its state energy
    (`spectrum`), never exceeding `max_rank`. The paper does not state its rank bounds; the
    defaults here are our choice.
    """
    num_heads = spectrum.shape[0] * spectrum.shape[1]
    if allocation == "uniform":
        return torch.full(spectrum.shape[:2], mean_rank, dtype=torch.long)
    if allocation != "greedy":
        raise ValueError(f"allocation must be one of {ALLOCATIONS}, got {allocation!r}")
    if not min_rank <= mean_rank <= max_rank <= spectrum.shape[-1]:
        raise ValueError(f"need min_rank <= mean_rank <= max_rank <= key_dim, got {min_rank}, {mean_rank}, {max_rank}")

    # Each head's spectrum is descending, so taking the globally largest remaining entries
    # extends every head by a prefix of its own directions, which is exactly the greedy rule.
    optional = spectrum[..., min_rank:max_rank].reshape(num_heads, -1)
    extra = (mean_rank - min_rank) * num_heads
    chosen = optional.flatten().argsort(descending=True, stable=True)[:extra]
    extra_per_head = torch.bincount(chosen // optional.shape[1], minlength=num_heads)
    return (min_rank + extra_per_head).reshape(spectrum.shape[:2])


def pooled_spectrum(stats: StateStats) -> torch.Tensor:
    """`[L, H, K]` share of the average state's energy along each direction of the best fixed basis.

    `StateStats.spectrum` asks how many directions a single state needs; this asks how many
    one basis needs to cover all states of a head. The two differ when states are low-rank
    individually but occupy different subspaces from one context to the next. Feeding this
    to `allocate_ranks` instead of `stats.spectrum` spends the rank budget where a fixed
    basis loses the most.
    """
    shares = torch.linalg.eigvalsh(stats.unit_state_moment.double()).flip(-1).clamp_min(0)
    return shares / shares.sum(-1, keepdim=True)


def _top_eigenvectors(moment: torch.Tensor, width: int) -> torch.Tensor:
    """Leading `width` eigenvectors of each symmetric `[..., K, K]` matrix, largest first."""
    _, vectors = torch.linalg.eigh(moment.double())
    return vectors.flip(-1)[..., :width]


def _random_orthonormal(shape: torch.Size, width: int, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    gaussian = torch.randn(*shape, shape[-1], generator=generator, dtype=torch.float64)
    return torch.linalg.qr(gaussian).Q[..., :width]


def _pivoted_coordinates(moment: torch.Tensor, width: int) -> torch.Tensor:
    """One-hot basis keeping `width` key coordinates per head, chosen by pivoted Cholesky.

    Pivoted Cholesky of the state second moment picks the same coordinates, in the same order,
    as QR with column pivoting on the stacked calibration states. It is our stand-in for the
    rank-revealing-QR channel pruning baseline (DRRQR) the paper compares against.
    """
    key_dim = moment.shape[-1]
    residual = moment.double().reshape(-1, key_dim, key_dim).clone()
    rows = torch.arange(residual.shape[0])
    available = torch.ones(residual.shape[0], key_dim, dtype=torch.bool)
    picked = torch.zeros(residual.shape[0], width, dtype=torch.long)
    for step in range(width):
        diagonal = residual.diagonal(dim1=-2, dim2=-1).masked_fill(~available, -torch.inf)
        pivot = diagonal.argmax(-1)
        picked[:, step] = pivot
        available[rows, pivot] = False
        column = residual[rows, :, pivot]
        pivot_value = column[rows, pivot].clamp_min(1e-30)
        residual -= column[:, :, None] * column[:, None, :] / pivot_value[:, None, None]
    one_hot = torch.nn.functional.one_hot(picked, key_dim).transpose(-1, -2).double()
    return one_hot.reshape(*moment.shape[:-1], width)


BASIS_BUILDERS = {
    # The paper's choice: principal directions of the accumulated recurrent states.
    "state_pca": lambda stats, width, seed: _top_eigenvectors(stats.state_moment, width),
    # The paper's ablation: principal directions of the keys written into the state.
    "input_pca": lambda stats, width, seed: _top_eigenvectors(stats.key_moment, width),
    # No calibration at all: a random subspace.
    "random": lambda stats, width, seed: _random_orthonormal(stats.state_moment.shape[:-1], width, seed),
    # Keep a subset of the original key coordinates instead of rotating into a new basis.
    "prune": lambda stats, width, seed: _pivoted_coordinates(stats.state_moment, width),
}


def build_basis(stats: StateStats, method: str, ranks: torch.Tensor, seed: int = 0, renormalize: bool = False) -> Basis:
    """Build the per-head bases for `method`, with head `(l, h)` getting `ranks[l, h]` vectors."""
    if method not in BASIS_BUILDERS:
        raise ValueError(f"method must be one of {sorted(BASIS_BUILDERS)}, got {method!r}")
    width = int(ranks.max())
    vectors = BASIS_BUILDERS[method](stats, width, seed)
    # Every builder orders its vectors by importance, so a head with a smaller rank keeps a prefix.
    keep = torch.arange(width) < ranks[..., None, None]
    return Basis(
        layer_ids=list(stats.layer_ids),
        vectors=(vectors * keep).float(),
        ranks=ranks.clone(),
        renormalize=renormalize,
        meta={"method": method, "seed": seed},
    )


def retained_energy(state_moment: torch.Tensor, basis: Basis) -> torch.Tensor:
    """`[L, H]` share of state energy kept by projecting onto each head's basis.

    `state_moment` is a key-side second moment of any set of states (see `StateStats`), so the
    same function scores a basis on calibration data or on held-out data. With
    `StateStats.state_moment` large states count more; with `unit_state_moment` the result is
    the average share kept per state, which is directly comparable to `oracle_energy`.
    """
    vectors = basis.vectors.double()
    kept = torch.einsum("lhkr,lhkj,lhjr->lh", vectors, state_moment.double(), vectors)
    total = state_moment.double().diagonal(dim1=-2, dim2=-1).sum(-1)
    return kept / total


def oracle_energy(spectrum: torch.Tensor, ranks: torch.Tensor) -> torch.Tensor:
    """`[L, H]` average share of a state's energy kept by its own best rank-r approximation.

    This is the ceiling for any fixed basis of the same rank: each state gets its own SVD.
    """
    keep = torch.arange(spectrum.shape[-1]) < ranks[..., None]
    return (spectrum * keep).sum(-1)
