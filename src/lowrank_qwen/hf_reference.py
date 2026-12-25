"""Reference implementation on top of Hugging Face transformers.

It serves two purposes. Calibration: `StatsRecorder` runs the dense model and records the
recurrent states and keys that `subspace.build_basis` needs. Ground truth: `set_state_basis`
(one fixed basis) and `set_adaptive_state` (per-request factors) make the plain-PyTorch model
keep its recurrent state low-rank, which is what the SGLang plug-ins (`sglang_ext`,
`sglang_adaptive`) are checked against.

All of it works by giving each `Qwen3_5GatedDeltaNet` layer its own two gated-delta-rule kernels, as the
attributes `chunk_gated_delta_rule` and `recurrent_gated_delta_rule`, so no model code is copied.
Importing this module makes the layers use them (`_use_own_rules`).
"""

from __future__ import annotations

import functools
import itertools
import re

import torch
from transformers import AutoTokenizer
from transformers.cache_utils import LinearAttentionLayer
from transformers.models.qwen3_5 import modeling_qwen3_5
from transformers.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
    l2norm,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)

from lowrank_qwen import adaptive, uneven
from lowrank_qwen.adaptive import AdaptiveState
from lowrank_qwen.subspace import Basis, StateStats

MODEL_NAME = "Qwen/Qwen3.5-4B"


def _use_own_rules() -> None:
    """Make every Gated DeltaNet layer call the rules it holds as attributes, if it holds any.

    transformers calls both rules by their names in the model's module, the same for all layers. It also
    copies each new state into the cache as one tensor, while our factors are lists of several.
    """
    running: list[Qwen3_5GatedDeltaNet] = []  # the layer whose forward pass is going on
    forward, update = Qwen3_5GatedDeltaNet.forward, LinearAttentionLayer.update_recurrent_state

    @functools.wraps(forward)
    def layer_forward(self, *args, **kwargs):
        running.append(self)
        try:
            return forward(self, *args, **kwargs)
        finally:
            running.pop()

    def dispatching(name, stock):
        @functools.wraps(stock)
        def rule(query, key, value, *, cu_seqlens=None, use_cache=None, **kwargs):
            assert cu_seqlens is None, "packed sequences are not supported"
            own = getattr(running[-1], name, stock) if running else stock
            return own(query, key, value, **kwargs)

        return rule

    @functools.wraps(update)
    def update_recurrent_state(self, state, state_idx=0, **kwargs):
        if isinstance(state, torch.Tensor):
            return update(self, state, state_idx, **kwargs)
        self.recurrent_states[state_idx] = state
        return state

    Qwen3_5GatedDeltaNet.forward = layer_forward
    LinearAttentionLayer.update_recurrent_state = update_recurrent_state
    modeling_qwen3_5.torch_chunk_gated_delta_rule = dispatching("chunk_gated_delta_rule", torch_chunk_gated_delta_rule)
    modeling_qwen3_5.torch_recurrent_gated_delta_rule = dispatching(
        "recurrent_gated_delta_rule", torch_recurrent_gated_delta_rule
    )


_use_own_rules()


def load_model(name: str = MODEL_NAME, device: str = "cuda"):
    """Load the text-only model (the checkpoint's vision tower is not needed) and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(name)
    model, info = Qwen3_5ForCausalLM.from_pretrained(name, dtype=torch.bfloat16, output_loading_info=True)
    if info["missing_keys"]:
        raise RuntimeError(f"checkpoint is missing weights: {sorted(info['missing_keys'])[:5]}")
    model = model.to(device).eval()
    set_state_basis(model, None)
    return model, tokenizer


def linear_attention_layers(model: torch.nn.Module) -> dict[int, Qwen3_5GatedDeltaNet]:
    """The Gated DeltaNet layers of `model`, keyed by their index in the layer stack."""
    return {m.layer_idx: m for m in model.modules() if isinstance(m, Qwen3_5GatedDeltaNet)}


def to_state_space(query: torch.Tensor, key: torch.Tensor, basis: torch.Tensor, renormalize: bool = False):
    """Normalise queries and keys and express them in each head's state basis (Eq. 10).

    `query` and `key` are `[batch, seq, heads, key_dim]`, `basis` is `[heads, key_dim, rank]`;
    the results are `[batch, seq, heads, rank]` in float32. With `renormalize` they are
    rescaled to unit length after the projection (see `Basis.renormalize`).

    The kernels scale queries by `1 / sqrt(last dimension)`. The model was trained with
    `1 / sqrt(key_dim)`, so the projected query is rescaled to keep that factor.
    """
    key_dim, rank = basis.shape[-2:]
    query = torch.einsum("bthk,hkr->bthr", l2norm(query.float()), basis)
    key = torch.einsum("bthk,hkr->bthr", l2norm(key.float()), basis)
    if renormalize:
        query, key = l2norm(query), l2norm(key)
    return query * (rank / key_dim) ** 0.5, key


def _in_state_space(rule, basis: torch.Tensor, renormalize: bool):
    """Wrap a gated-delta-rule kernel so that its recurrent state lives in `basis` (Eq. 11)."""

    def projected_rule(query, key, value, *, use_qk_l2norm_in_kernel, **kwargs):
        compact_query, compact_key = to_state_space(query, key, basis, renormalize)
        output, state = rule(compact_query, compact_key, value, use_qk_l2norm_in_kernel=False, **kwargs)
        return output.to(query.dtype), state

    return projected_rule


def set_state_basis(model: torch.nn.Module, basis: Basis | None) -> None:
    """Keep every Gated DeltaNet state of `model` in `basis`; `None` restores the dense model."""
    for layer_id, layer in linear_attention_layers(model).items():
        if basis is None:
            layer.chunk_gated_delta_rule = torch_chunk_gated_delta_rule
            layer.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule
        else:
            vectors = basis.for_layer(layer_id).to(layer.A_log.device, torch.float32)
            layer.chunk_gated_delta_rule = _in_state_space(torch_chunk_gated_delta_rule, vectors, basis.renormalize)
            layer.recurrent_gated_delta_rule = _in_state_space(
                torch_recurrent_gated_delta_rule, vectors, basis.renormalize
            )


def _factored_rule(config: AdaptiveState, columns: torch.Tensor | None = None):
    """A gated-delta-rule kernel whose state is a pair of per-request factors (`adaptive.step`).

    With uneven ranks, `columns` `[heads]` says how much each head gets, and the state is a list
    with the factors, or the dense state, of every group of `uneven.groups`. A state that is cut
    back every few tokens is held as the dense matrix that factors and buffer stand for.
    """
    groups = [uneven.Group(config.rank, slice(None))] if columns is None else uneven.groups(columns)
    turns = itertools.count()  # goes on from call to call, for decoding token by token

    def rule(query, key, value, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
        output_dtype, key_dim = query.dtype, key.shape[-1]
        query, key = l2norm(query.float()) * key_dim**-0.5, l2norm(key.float())
        value, decay, beta = value.float(), g.float().exp(), beta.float()
        states = list(initial_state or [None] * len(groups))
        output = torch.empty_like(value)
        for t in range(query.shape[1]):
            count = next(turns)
            turn = count if config.repairs_in_turn else None
            for i, group in enumerate(groups):
                token = [x[:, t, group.heads] for x in (query, key, value, decay, beta)]
                dense = config.period > 1 or (columns is not None and group.dense)
                if states[i] is None:
                    *batch_shape, value_dim = token[2].shape
                    if dense:
                        states[i] = (value.new_zeros(*batch_shape, value_dim, key_dim),)
                    else:
                        states[i] = adaptive.empty(batch_shape, value_dim, key_dim, group.columns, value.device)
                if dense:
                    output[:, t, group.heads], *new = adaptive.dense_step(*states[i], *token)
                else:
                    output[:, t, group.heads], *new = adaptive.step(*states[i], *token, config.rule, turn=turn)
                if config.period > 1:
                    if (count + 1) % config.period == 0:
                        new = [_cut(new[0], group, config)]
                    states[i] = tuple(new)
                else:
                    states[i] = tuple(adaptive.round_factors(x, config.dtype) for x in new)
        return output.to(output_dtype), states if output_final_state else None

    return rule


def _cut(state: torch.Tensor, group: uneven.Group, config: AdaptiveState) -> torch.Tensor:
    """Dense states as they read back after being stored in the format of `group`."""
    if group.dense:
        return adaptive.round_factors(state, config.dtype)
    factors = adaptive.factor(state, group.columns, iterations=4)  # close to the best cut, like the kernel
    return adaptive.expand(*(adaptive.round_factors(x, config.dtype) for x in factors))


def set_adaptive_state(model: torch.nn.Module, config: AdaptiveState) -> None:
    """Keep every Gated DeltaNet state as per-request low-rank factors, cut back after every token.

    A full forward pass starts from an empty state, so the state never exceeds `config.rank`
    directions. Cached decoding continues from whatever factors the cache holds (see
    `compress_cached_states`). `set_state_basis(model, None)` restores the dense model.
    """
    layers = linear_attention_layers(model)
    for layer, columns in zip(layers.values(), _columns(model, config)):
        layer.chunk_gated_delta_rule = layer.recurrent_gated_delta_rule = _factored_rule(config, columns)


def _columns(model: torch.nn.Module, config: AdaptiveState) -> list[torch.Tensor | None]:
    """What each head of every linear-attention layer gets; None for the same rank everywhere."""
    layers = linear_attention_layers(model)
    if not config.uneven:
        return [None] * len(layers)
    heads = next(iter(layers.values())).num_v_heads
    path = uneven.cost_file(model.config._name_or_path)
    columns = uneven.load_columns(path, config.rank, len(layers), heads, config.period, config.rank_16)
    return list(columns.to(model.device))


def compress_cached_states(model: torch.nn.Module, cache, config: AdaptiveState) -> None:
    """Replace the dense recurrent states of a generation cache by their best factors in the format `config`.

    This is what the SGLang plug-in does at the end of a prompt: the prompt is processed with
    dense states, and only the result is compressed.
    """
    for layer_id, columns in zip(linear_attention_layers(model), _columns(model, config)):
        states = cache.layers[layer_id].recurrent_states  # a dictionary; Gated DeltaNet uses entry 0
        state = states[0].float().mT  # cached as [key, value]
        if config.period > 1:
            groups = [uneven.Group(config.rank, slice(None))] if columns is None else uneven.groups(columns)
            states[0] = [(_cut(state[:, g.heads], g, config),) for g in groups]
        elif columns is None:
            states[0] = [adaptive.factor(state, config.rank)]
        else:
            states[0] = [
                (state[:, g.heads],) if g.dense else adaptive.factor(state[:, g.heads], g.columns)
                for g in uneven.groups(columns)
            ]


def set_periodic_truncation(model: torch.nn.Module, rank: int, period: int) -> None:
    """Simulate a dense state that is replaced by its best rank-`rank` approximation every `period` tokens.

    Between two truncations the state is free to grow, so this saves no memory; it shows how
    much the model minds being truncated at a given rate. Full forward passes only.
    """

    def rule(query, key, value, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
        outputs, state = [], initial_state
        for start in range(0, query.shape[1], period):
            segment = slice(start, start + period)
            output, state = torch_chunk_gated_delta_rule(
                query[:, segment],
                key[:, segment],
                value[:, segment],
                g=g[:, segment],
                beta=beta[:, segment],
                initial_state=state,
                output_final_state=True,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )
            state = adaptive.expand(*adaptive.factor(state.mT, rank)).mT
            outputs.append(output)
        return torch.cat(outputs, dim=1), state if output_final_state else None

    for layer in linear_attention_layers(model).values():
        layer.chunk_gated_delta_rule = rule
        layer.recurrent_gated_delta_rule = torch_recurrent_gated_delta_rule


def configure(model: torch.nn.Module, configuration: str) -> None:
    """Put the reference model into a configuration given by name.

    `dense` is the stock model, `adaptive-<r or u><rank>-<rule>[-bf16]` is `set_adaptive_state`,
    `periodic-r<rank>-n<period>` is `set_periodic_truncation`, and anything else is the path
    of a basis file for `set_state_basis`.
    """
    if configuration == "dense":
        set_state_basis(model, None)
    elif adaptive_state := AdaptiveState.parse(configuration):
        set_adaptive_state(model, adaptive_state)
    elif periodic := re.fullmatch(r"periodic-r(\d+)-n(\d+)", configuration):
        set_periodic_truncation(model, rank=int(periodic[1]), period=int(periodic[2]))
    else:
        set_state_basis(model, Basis.load(configuration))


def energy_spectrum(gram: torch.Tensor) -> torch.Tensor:
    """Share of a state's energy in each singular direction, largest first.

    `gram` is the state's key-side Gram matrix `[..., K, K]`, whose eigenvalues are the squared
    singular values of the state.
    """
    squared = torch.linalg.eigvalsh(gram.double()).flip(-1).clamp_min(0)
    return squared / squared.sum(-1, keepdim=True).clamp_min(1e-30)


def effective_rank(spectrum: torch.Tensor, energy: float = 0.95) -> torch.Tensor:
    """Smallest number of leading directions holding at least `energy` of the total (Eq. 3)."""
    return (spectrum.cumsum(-1) < energy).sum(-1) + 1


class StatsRecorder:
    """Records `StateStats` of the dense model while it runs over calibration sequences.

    While attached, every Gated DeltaNet layer processes its input in segments of `stride`
    tokens, and the recurrent state after each segment is one calibration sample. Sequences
    must not contain padding. Spectra need an eigendecomposition per state, so they are only
    computed for the first `spectrum_states` samples of each layer.
    """

    def __init__(self, model: torch.nn.Module, stride: int = 64, spectrum_states: int = 128):
        self.model = model
        self.stride = stride
        self.spectrum_states = spectrum_states
        self.layers = linear_attention_layers(model)
        self.state_moment = dict.fromkeys(self.layers, 0.0)
        self.unit_state_moment = dict.fromkeys(self.layers, 0.0)
        self.key_moment = dict.fromkeys(self.layers, 0.0)
        self.spectrum = dict.fromkeys(self.layers, 0.0)
        self.r95: dict[int, list[torch.Tensor]] = {layer_id: [] for layer_id in self.layers}
        self.num_states = dict.fromkeys(self.layers, 0)
        self.num_keys = dict.fromkeys(self.layers, 0)
        self.num_spectra = dict.fromkeys(self.layers, 0)

    def __enter__(self) -> StatsRecorder:
        for layer_id, layer in self.layers.items():
            layer.chunk_gated_delta_rule = self._recording_rule(layer_id)
        return self

    def __exit__(self, *exc) -> None:
        set_state_basis(self.model, None)

    def _recording_rule(self, layer_id: int):
        def rule(query, key, value, *, g, beta, initial_state, output_final_state, use_qk_l2norm_in_kernel):
            output_dtype = query.dtype
            query, key = l2norm(query.float()), l2norm(key.float())
            self.key_moment[layer_id] += torch.einsum("bthk,bthj->hkj", key, key).double()
            self.num_keys[layer_id] += key.shape[0] * key.shape[1]

            outputs, state = [], initial_state
            for start in range(0, query.shape[1], self.stride):
                segment = slice(start, start + self.stride)
                output, state = torch_chunk_gated_delta_rule(
                    query[:, segment],
                    key[:, segment],
                    value[:, segment],
                    g=g[:, segment],
                    beta=beta[:, segment],
                    initial_state=state,
                    output_final_state=True,
                    use_qk_l2norm_in_kernel=False,
                )
                outputs.append(output)
                self._add_states(layer_id, state)
            return torch.cat(outputs, dim=1).to(output_dtype), state if output_final_state else None

        return rule

    def _add_states(self, layer_id: int, state: torch.Tensor) -> None:
        """`state` is `[batch, heads, key_dim, value_dim]`."""
        gram = (state @ state.transpose(-1, -2)).double()
        energy = gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)
        self.state_moment[layer_id] += gram.sum(0)
        self.unit_state_moment[layer_id] += (gram / energy[..., None, None]).sum(0)
        self.num_states[layer_id] += state.shape[0]
        if self.num_spectra[layer_id] < self.spectrum_states:
            spectrum = energy_spectrum(gram)
            self.spectrum[layer_id] += spectrum.sum(0)
            self.r95[layer_id].append(effective_rank(spectrum).cpu())
            self.num_spectra[layer_id] += state.shape[0]

    def stats(self, meta: dict | None = None) -> StateStats:
        layer_ids = sorted(self.layers)
        return StateStats(
            layer_ids=layer_ids,
            state_moment=torch.stack([self.state_moment[i] / self.num_states[i] for i in layer_ids]).cpu(),
            unit_state_moment=torch.stack([self.unit_state_moment[i] / self.num_states[i] for i in layer_ids]).cpu(),
            key_moment=torch.stack([self.key_moment[i] / self.num_keys[i] for i in layer_ids]).cpu(),
            spectrum=torch.stack([self.spectrum[i] / self.num_spectra[i] for i in layer_ids]).cpu(),
            r95=torch.stack([torch.cat(self.r95[i]) for i in layer_ids], dim=1),
            meta={
                **(meta or {}),
                "stride": self.stride,
                "num_states": self.num_states[layer_ids[0]],
                "num_spectra": self.num_spectra[layer_ids[0]],
            },
        )
