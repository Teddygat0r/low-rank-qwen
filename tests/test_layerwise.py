"""Models read one layer at a time against the same models in transformers, on tiny random checkpoints."""

import json

import pytest
import torch
from safetensors.torch import save_file

from lowrank_qwen import calibrate, kda_reference, layerwise, uneven

HEADS, WORDS, TOKENS = 2, 50, 70


def save(model, folder, config, rename):
    """A checkpoint with the names that the model's makers use."""
    weights = {}
    for name, tensor in model.state_dict().items():
        for new, part in rename(name, tensor):
            weights[new] = part.clone().contiguous()
    save_file(weights, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(config))
    (folder / layerwise.INDEX).write_text(json.dumps({"weight_map": dict.fromkeys(weights, "model.safetensors")}))


def randomize(model):
    torch.manual_seed(0)
    for name, tensor in [*model.named_parameters(), *model.named_buffers()]:
        tensor.data.normal_(std=0.02 if tensor.ndim == 1 else 0.15)
        if "norm" in name:
            tensor.data += 1
    return model.eval()


@pytest.fixture(scope="module")
def kimi(tmp_path_factory):
    from transformers.models.kimi_linear import modeling_kimi_linear as code

    config = dict(
        vocab_size=WORDS, hidden_size=64, intermediate_size=96, num_hidden_layers=4, num_attention_heads=HEADS,
        num_key_value_heads=HEADS, moe_intermediate_size=32, num_experts=6, num_experts_per_token=2, num_shared_experts=1,
        first_k_dense_replace=1, kv_lora_rank=16, qk_nope_head_dim=16, qk_rope_head_dim=16, v_head_dim=32, mla_use_nope=True,
        routed_scaling_factor=2.0, rms_norm_eps=1e-5, hidden_act="silu", tie_word_embeddings=False, pad_token_id=0,
        linear_attn_config=dict(kda_layers=[1, 2, 4], full_attn_layers=[3], num_heads=HEADS, head_dim=128, short_conv_kernel_size=4),
    )  # fmt: skip
    model = randomize(code.KimiLinearForCausalLM(code.KimiLinearConfig(**config)))
    config |= dict(
        model_type="kimi_linear", moe_renormalize=True, moe_router_activation_func="sigmoid", num_expert_group=1
    )
    config |= dict(moe_layer_freq=1, q_lora_rank=None)

    def rename(name, tensor):
        name = name.replace("self_attn.forget_gate.", "self_attn.")
        sparse = name.replace(".mlp.", ".block_sparse_moe.") if "layers.0." not in name else name
        if ".experts." in name:
            w1, w3 = (0, 1) if "gate_up" in name else (None, None)
            for number, both in enumerate(tensor):
                stem = f"{sparse.split('.experts.')[0]}.experts.{number}"
                if w1 is None:
                    yield f"{stem}.w2.weight", both
                else:
                    yield from zip((f"{stem}.w1.weight", f"{stem}.w3.weight"), both.chunk(2), strict=True)
        elif name.endswith("self_attn.conv1d.weight"):
            yield from ((name.replace("conv1d", f"{x}_conv1d"), part) for x, part in zip("qkv", tensor.chunk(3)))
        elif name.endswith("A_log"):  # longer than the number of heads, as in K3
            yield name, torch.cat([tensor.flatten(), torch.full((3,), torch.nan)])
        else:
            yield sparse, tensor

    folder = tmp_path_factory.mktemp("kimi")
    save(model, folder, config, rename)
    kda_reference.set_rule(model, kda_reference.dense)
    return model, folder


@pytest.fixture(scope="module")
def glm(tmp_path_factory):
    from transformers.models.glm5_next import modeling_glm5_next as code

    linear = dict(kda_layers=[0, 1, 3], full_attn_layers=[2], num_heads=HEADS, head_dim=128, short_conv_kernel_size=4)
    text = dict(
        vocab_size=WORDS, hidden_size=64, intermediate_size=96, moe_intermediate_size=32, num_hidden_layers=4,
        num_attention_heads=HEADS, num_key_value_heads=HEADS, n_routed_experts=6, num_experts_per_tok=2, kv_lora_rank=16,
        q_lora_rank=16, qk_nope_head_dim=32, qk_rope_head_dim=0, v_head_dim=32, index_topk=32, index_head_dim=8, index_n_heads=2,
        index_kpool=4, pad_token_id=0, eos_token_id=1, mlp_layer_types=["dense", "sparse", "sparse", "sparse"],
        layer_types=["linear_attention"] * 2 + ["deepseek_sparse_attention", "linear_attention"], indexer_types=["full"] * 4,
        linear_attn_config=linear | {"gate_lower_bound": -5.0},
    )  # fmt: skip
    settings = code.Glm5NextTextConfig(**text)
    settings._attn_implementation = "sdpa"
    model = randomize(code.Glm5NextTextModel(settings))
    head = torch.randn(WORDS, 64)

    def rename(name, tensor):
        name = "model.language_model." + name.replace("self_attn.forget_gate.", "self_attn.")
        name = name.replace(".attn_hc.", ".hc_attn_").replace(".ffn_hc.", ".hc_ffn_")
        if ".experts." in name:
            for number, both in enumerate(tensor):
                stem = f"{name.split('.experts.')[0]}.experts.{number}"
                if "gate_up" in name:
                    yield from zip((f"{stem}.gate_proj.weight", f"{stem}.up_proj.weight"), both.chunk(2), strict=True)
                else:
                    yield f"{stem}.down_proj.weight", both
        elif name.endswith("self_attn.conv1d.weight"):
            yield from ((name.replace("conv1d", f"{x}_conv1d"), part) for x, part in zip("qkv", tensor.chunk(3)))
        else:
            yield name, tensor

        if name.endswith("embed_tokens.weight"):
            yield "lm_head.weight", head

    folder = tmp_path_factory.mktemp("glm")
    save(model, folder, {"model_type": "glm5_next", "text_config": text}, rename)
    model.lm_head = lambda x: x @ head.to(x.dtype).T
    return model, folder


@pytest.fixture(params=["kimi", "glm"])
def tiny(request):
    return request.getfixturevalue(request.param)


def logits_of(model, tokens):
    if hasattr(model, "model"):
        return model(tokens[None], use_cache=False).logits[0]
    return model.lm_head(model(input_ids=tokens[None], use_cache=False).last_hidden_state[0])


@pytest.fixture(autouse=True)
def all_in_float32(monkeypatch):  # like the tiny models
    monkeypatch.setattr(layerwise.Glm, "FLOAT32", layerwise.re.compile(".*"))


TEXT = torch.randint(2, WORDS, (TOKENS,), generator=torch.Generator().manual_seed(1))


def test_logits_are_those_of_transformers(tiny):
    reference, folder = tiny
    model = layerwise.open_model(folder, device="cpu")
    assert len(model.kda_layers) == 3 and model.heads == HEADS
    with torch.no_grad():
        carry = model.embed(TEXT)
        for i in range(model.layers):
            carry = model.load(i)(carry, layerwise.dense)
        ours, theirs = model.logits(carry).float(), logits_of(reference, TEXT).float()
    assert theirs.std() > 0.01
    assert (ours - theirs).abs().max() < 1e-3 * theirs.abs().max()


def test_gradients_that_come_back_layer_by_layer(tiny, monkeypatch):
    """The gradients that `measure` hands to `Recorder.costs` against those of one backward pass through the whole model."""
    _, folder = tiny
    model, handed = layerwise.open_model(folder, device="cpu"), []
    costs = layerwise.Recorder.costs
    monkeypatch.setattr(layerwise.Recorder, "costs", lambda self, got: handed.append(got) or costs(self, got))
    (result,) = layerwise.measure(model, [TEXT], every=16, draws=2, say=lambda *_, **__: None)
    assert result["output"].shape == (3, HEADS, 129) and result["count"] == 4
    assert (
        result["output"][..., :-1] >= result["output"][..., 1:] - 1e-9
    ).float().mean() > 0.9  # not a sum over exact cuts

    carry, outputs = tuple(x.requires_grad_() for x in model.embed(TEXT)), []

    def rule(*tokens):
        outputs.append(layerwise.dense(*tokens))
        return outputs[-1]

    for i in range(model.layers):
        carry = model.load(i)(carry, rule)
    log_p = model.logits(carry).float().log_softmax(-1)
    torch.manual_seed(0)
    drawn = torch.multinomial(log_p.detach().exp(), 2, replacement=True)
    for draw in range(2):
        expected = torch.autograd.grad(log_p.gather(-1, drawn[:, draw, None]).sum(), outputs, retain_graph=True)
        for layer, wanted in enumerate(reversed(expected)):  # `measure` works backwards
            assert (handed[layer][draw] - wanted).norm() < 1e-3 * wanted.norm()


def test_calibrate_and_check(tiny, tmp_path, monkeypatch):
    _, folder = tiny
    letters = type("Letters", (), {"eos_token_id": 1, "__call__": lambda self, text, **_: calibrate.argparse.Namespace(
        input_ids=[2 + ord(x) % (WORDS - 2) for x in text])})()  # fmt: skip
    monkeypatch.setattr(layerwise, "load_tokenizer", lambda path, trust: letters)
    monkeypatch.setattr(calibrate, "text_sequences", lambda *_: [TEXT])
    opened = layerwise.open_model
    monkeypatch.setattr(layerwise, "open_model", lambda path, layers: opened(path, layers, "cpu"))
    path = calibrate.calibrate(folder, ["abcdefgh" * 40], tmp_path / "ranks.pt", count=2, length=64, every=16, layers=2)
    saved = torch.load(path, weights_only=True)
    assert saved["costs"]["output"].shape == (2 * HEADS, 129) and saved["layers"] == 2
    drift = calibrate.check(folder, path, count=1)
    assert set(drift) == {"average 16", "average 12", "rank 16 everywhere"}
    assert all(-1e-6 < x < 1 for values in drift.values() for x in values.tolist()), drift


def test_nothing_cut_off_means_no_drift(tiny):
    model = layerwise.open_model(tiny[1], device="cpu")
    everything = kda_reference.cut_every(8, torch.full((3, HEADS), uneven.DENSE))
    nothing = kda_reference.cut_every(8, torch.full((3, HEADS), 1))
    drift = layerwise.drift(model, [TEXT], {"all": everything, "one": nothing})
    assert drift["all"].abs().max() < 1e-4 < drift["one"].max()


def test_unpacking():
    from compressed_tensors.compressors.nvfp4.helpers import unpack_fp4_from_uint8

    packed = torch.randint(0, 256, (6, 32), dtype=torch.uint8)
    scale = torch.randint(110, 130, (6, 2), dtype=torch.uint8)
    expected = unpack_fp4_from_uint8(packed, 6, 64).float() * torch.exp2(scale.float() - 127).repeat_interleave(32, 1)
    assert torch.equal(layerwise._unpack_mxfp4(packed, scale).float(), expected)
    weight = torch.randn(200, 130).to(torch.float8_e4m3fn)
    factors = torch.tensor([[1.0, 2.0], [4.0, 8.0]])
    unpacked = layerwise._unpack_fp8(weight, factors).float()
    assert torch.equal(unpacked[128:, 128:], 8 * weight[128:, 128:].float()) and torch.equal(
        unpacked[0, :128], weight[0, :128].float()
    )
