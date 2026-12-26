"""Kimi Linear in transformers with its KDA layers computed by `lowrank_qwen.kda`.

The counterpart of `hf_reference` for Kimi Linear: `set_rule` gives every KDA layer a rule of our own, to
record states or to cut them back. Full forward passes only, without a cache. transformers' own chunked kernel is
no option for that: it returns no states on the way, and needs 40 GB for one layer on a text of 10,000 tokens.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer
from transformers.models.kimi_linear import modeling_kimi_linear as kimi

from lowrank_qwen import kda

MODEL_NAME = "moonshotai/Kimi-Linear-48B-A3B-Instruct"

Rule = Callable[..., torch.Tensor]
"""`rule(layer, query, key, value, log_decay, beta)`: the outputs `[heads, tokens, value_dim]` of the `layer`-th KDA layer.

The arguments are those of `kda.run` for one text, `[heads, tokens, ...]`, in float32.
"""


def dense(layer, *tokens) -> torch.Tensor:
    return kda.run(*tokens)[0]


def _use_own_rules() -> None:
    running: list[kimi.KimiLinearDeltaAttention] = []  # the layer whose forward pass is going on
    forward, stock = kimi.KimiLinearDeltaAttention.forward, kimi.chunk_kimi_delta_attention

    @functools.wraps(forward)
    def layer_forward(self, *args, **kwargs):
        running.append(self)
        try:
            return forward(self, *args, **kwargs)
        finally:
            running.pop()

    @functools.wraps(stock)
    def chunk(query, key, value, *, g, beta, initial_state=None, **kwargs):
        rule = getattr(running[-1], "own_rule", None) if running else None
        if rule is None:
            return stock(query, key, value, g=g, beta=beta, initial_state=initial_state, **kwargs)
        assert initial_state is None and len(query) == 1, "one text at a time, from the start"
        q, k, v, g, b = (x[0].transpose(0, 1).float() for x in (query, key, value, g, beta))
        output = rule(kimi.l2norm(q) * q.shape[-1] ** -0.5, kimi.l2norm(k), v, g, b)
        return output.transpose(0, 1)[None].to(query.dtype), None

    kimi.KimiLinearDeltaAttention.forward, kimi.chunk_kimi_delta_attention = layer_forward, chunk


_use_own_rules()


def _place(name: str) -> tuple[str, tuple]:
    """Which parameter of the model a tensor of the checkpoint belongs to, and which part of it: an index and a third.

    The same mapping as in transformers (`conversion_mapping.py`), whose own loader cannot fill a GPU directly
    without another package.
    """
    name = name.replace(".block_sparse_moe.", ".mlp.")
    name = re.sub(r"self_attn\.(f_a_proj|f_b_proj|dt_bias|A_log)", r"self_attn.forget_gate.\1", name)
    if match := re.fullmatch(r"(.*\.experts)\.(\d+)\.(w[123])\.weight", name):
        target = f"{match[1]}.{'down_proj' if match[3] == 'w2' else 'gate_up_proj'}"
        return target, (int(match[2]), {"w1": 0, "w3": 1, "w2": None}[match[3]])
    if match := re.fullmatch(r"(.*\.)([qkv])_conv1d\.weight", name):
        return f"{match[1]}conv1d.weight", (None, "qkv".index(match[2]))
    return name, (None, None)


def load_model(name: str = MODEL_NAME, device: str = "cuda"):
    """The model, with dense states, and its tokenizer (code from the model's repository, a wrapper of tiktoken)."""
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    with torch.device("meta"):
        model = kimi.KimiLinearForCausalLM(AutoConfig.from_pretrained(name, trust_remote_code=False))
    shapes = {key: tensor.shape for key, tensor in model.state_dict().items()}
    weights, filled = {}, dict.fromkeys(shapes, 0)
    for file in sorted(Path(snapshot_download(name, local_files_only=True)).glob("*.safetensors")):
        with safe_open(file, framework="pt", device=device) as tensors:
            for key in tensors.keys():
                target, (index, part) = _place(key)
                tensor = tensors.get_tensor(key)
                if target not in weights:
                    weights[target] = tensor.new_empty(shapes[target])
                place = weights[target] if index is None else weights[target][index]
                if part is not None:
                    size = len(tensor)
                    place = place[part * size : (part + 1) * size]
                assert place.shape == tensor.shape, (key, place.shape, tensor.shape)
                place.copy_(tensor)
                filled[target] += tensor.numel()
    incomplete = [key for key, shape in shapes.items() if filled[key] != shape.numel()]
    if incomplete:
        raise RuntimeError(f"checkpoint is missing weights: {incomplete[:5]}")
    model.load_state_dict(weights, assign=True)
    left = [key for key, tensor in [*model.named_parameters(), *model.named_buffers()] if tensor.is_meta]
    assert not left, left
    set_rule(model, dense)
    return model.eval(), tokenizer


def kda_layers(model: torch.nn.Module) -> list[kimi.KimiLinearDeltaAttention]:
    return [module for module in model.modules() if isinstance(module, kimi.KimiLinearDeltaAttention)]


def set_rule(model: torch.nn.Module, rule: Rule | None) -> None:
    """Compute every KDA layer by `rule`; None restores transformers' own code."""
    for i, layer in enumerate(kda_layers(model)):
        layer.own_rule = None if rule is None else functools.partial(rule, i)


def cut_every(period: int, columns: torch.Tensor, weights=None, full: int = 64) -> Rule:
    """States cut back to their best approximation every `period` tokens, exact in between.

    `columns` `[layers, heads]` holds the ranks; a state with `full` columns stays dense (`uneven.DENSE`). `weights`: factors for
    the value and the key coordinates `[layers, heads, ...]`, and the approximation is the best one after multiplying by them.
    """

    def rule(layer, *tokens):
        ranks = columns[layer].to(tokens[0].device)

        def cut(_, states):
            on_keys = 1.0
            weighted = states
            if weights is not None:
                on_values, on_keys = (x[layer].to(states)[:, None] for x in weights)
                weighted = states * on_values.mT * on_keys
            directions = torch.linalg.eigh(weighted.mT @ weighted)[1].flip(-1)
            kept = torch.arange(directions.shape[-1], device=ranks.device) < ranks[:, None]
            directions = directions * (kept | (ranks == full)[:, None])[:, None, :]
            return (states * on_keys) @ directions @ directions.mT / on_keys

        return kda.run(*tokens, chunk=period, after_chunk=cut)[0]

    return rule
