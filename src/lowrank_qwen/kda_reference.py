"""Kimi Linear in transformers with its KDA layers computed by `lowrank_qwen.kda`.

The counterpart of `hf_reference` for Kimi Linear: `set_rule` gives every KDA layer a rule of our own, to
record states or to cut them back. Full forward passes only, without a cache. transformers' own chunked kernel is
no option for that: it returns no states on the way, and needs 40 GB for one layer on a text of 10,000 tokens.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import torch
from transformers import AutoTokenizer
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


def load_model(name: str = MODEL_NAME, device: str = "cuda"):
    """The model, with dense states, and its tokenizer (code from the model's repository, a wrapper of tiktoken)."""
    tokenizer = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    # As in the checkpoint and in SGLang.
    kimi.KimiLinearForCausalLM._keep_in_fp32_modules_strict = {"A_log", "dt_bias"}
    model, info = kimi.KimiLinearForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, device_map=device, output_loading_info=True
    )
    if info["missing_keys"]:
        raise RuntimeError(f"checkpoint is missing weights: {sorted(info['missing_keys'])[:5]}")
    assert model.model.layers[0].self_attn.forget_gate.A_log.dtype == torch.float32
    set_rule(model, dense)
    return model.eval(), tokenizer


def kda_layers(model: torch.nn.Module) -> list[kimi.KimiLinearDeltaAttention]:
    return [module for module in model.modules() if isinstance(module, kimi.KimiLinearDeltaAttention)]


def set_rule(model: torch.nn.Module, rule: Rule | None) -> None:
    """Compute every KDA layer by `rule`; None restores transformers' own code."""
    for i, layer in enumerate(kda_layers(model)):
        layer.own_rule = None if rule is None else functools.partial(rule, i)


def cut_every(period: int, columns: torch.Tensor, full: int = 64) -> Rule:
    """States cut back to their best approximation every `period` tokens, exact in between.

    `columns` `[layers, heads]` holds the ranks; a state with `full` columns stays dense (`uneven.DENSE`).
    """

    def rule(layer, *tokens):
        ranks = columns[layer].to(tokens[0].device)

        def cut(_, states):
            directions = torch.linalg.eigh(states.mT @ states)[1].flip(-1)
            kept = torch.arange(directions.shape[-1], device=ranks.device) < ranks[:, None]
            directions = directions * (kept | (ranks == full)[:, None])[:, None, :]
            return states @ directions @ directions.mT

        return kda.run(*tokens, chunk=period, after_chunk=cut)[0]

    return rule
