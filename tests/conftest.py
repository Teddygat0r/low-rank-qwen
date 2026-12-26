import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM, Qwen4ExpTextConfig

from lowrank_qwen.hf_reference import StatsRecorder, linear_attention_layers, set_state_basis


@pytest.fixture(scope="session", params=["qwen3.5", "qwen4"])
def tiny_model(request):
    """A randomly initialised model with three Gated DeltaNet layers and one attention layer."""
    torch.manual_seed(0)
    shape = dict(
        vocab_size=200,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=24,
        linear_conv_kernel_dim=4,
        layer_types=["linear_attention"] * 3 + ["full_attention"],
    )
    if request.param == "qwen3.5":
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(intermediate_size=128, **shape))
    else:
        config = Qwen4ExpTextConfig(
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            num_experts=8,
            num_experts_per_tok=2,
            hc_lowrank=8,
            ple_layer_ids=[2],
            ngram_vocab_size_base=500,
            split_ngram_parts=2,
            indexer_n_heads=8,  # with few, many scores are 0 and it is up to chance which blocks are chosen
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=16,
            indexer_compress_ratio=4,
            output_gate_type="sigmoid",
            eos_token_id=199,
            **shape,
        )
        model = Qwen4ExpForCausalLM(config)
        for layer in linear_attention_layers(model).values():
            layer.out_proj.weight.data *= 30  # or random hyper-connections would let hardly any of it through
    model.eval()
    set_state_basis(model, None)
    return model


@pytest.fixture(scope="session")
def tiny_stats(tiny_model):
    """Calibration statistics of the tiny model on random tokens."""
    tokens = torch.randint(0, 200, (6, 96), generator=torch.Generator().manual_seed(1))
    with StatsRecorder(tiny_model, stride=32) as recorder, torch.no_grad():
        tiny_model(tokens)
    return recorder.stats()
