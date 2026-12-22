import pytest
import torch
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from lowrank_qwen.hf_reference import StatsRecorder, set_state_basis


@pytest.fixture(scope="session")
def tiny_model():
    """A randomly initialised Qwen3.5 with three Gated DeltaNet layers and one attention layer."""
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(
        vocab_size=200,
        hidden_size=64,
        intermediate_size=128,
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
    model = Qwen3_5ForCausalLM(config).eval()
    set_state_basis(model, None)
    return model


@pytest.fixture(scope="session")
def tiny_stats(tiny_model):
    """Calibration statistics of the tiny model on random tokens."""
    tokens = torch.randint(0, 200, (6, 96), generator=torch.Generator().manual_seed(1))
    with StatsRecorder(tiny_model, stride=32) as recorder, torch.no_grad():
        tiny_model(tokens)
    return recorder.stats()
