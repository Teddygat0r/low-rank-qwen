import json
from types import SimpleNamespace

import pytest
import torch

from lowrank_qwen import calibrate, uneven
from lowrank_qwen.calibrate import average, check_model, own_texts, summary


class Letters:
    """A tokenizer with one token per letter."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens):
        return SimpleNamespace(input_ids=[ord(letter) for letter in text])


def configuration(model_type="qwen3_5_text", size=128):
    text = SimpleNamespace(model_type=model_type, linear_key_head_dim=size, linear_value_head_dim=size)
    return SimpleNamespace(get_text_config=lambda: text)


def test_own_texts_are_joined_and_cut():
    a, b, c = (ord(x) for x in "abc")
    pieces = own_texts(Letters(), ["aa", "bbbb", "c"], count=9, length=4)
    assert [p.tolist() for p in pieces] == [[a, a, 0, b], [b, b, b, 0]]  # "c" and its end do not fill a piece
    assert len(own_texts(Letters(), ["a" * 100], count=3, length=4)) == 3
    with pytest.raises(ValueError, match="at least 4"):
        own_texts(Letters(), [chr(c)], count=1, length=4)


def test_models_that_cannot_be_calibrated_are_refused():
    check_model(configuration())
    with pytest.raises(ValueError, match="qwen3_5_moe_text"):
        check_model(configuration("qwen3_5_moe_text"))
    with pytest.raises(ValueError, match="128"):
        check_model(configuration(size=64))


def test_calibrate_writes_what_the_server_reads(tiny_model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(calibrate.AutoConfig, "from_pretrained", lambda path: configuration())
    monkeypatch.setattr(calibrate.layerwise, "read_config", lambda path: {"model_type": "qwen3_5"})
    forwards = [layer.forward for layer in tiny_model.model.layers]
    monkeypatch.setattr(calibrate, "load_model", lambda path: (tiny_model, Letters()))
    try:
        path = calibrate.calibrate("my-org/tiny", ["abcdefgh" * 40], count=2, length=64, every=8)
    finally:  # the model is shared with other tests
        tiny_model.requires_grad_(True)
        for layer, forward in zip(tiny_model.model.layers, forwards):
            layer.forward = forward
    assert path == uneven.cost_file("my-org/tiny") == uneven.calibrated_file("my-org/tiny")
    saved = torch.load(path, weights_only=True)
    assert saved["texts"] == 2 and saved["costs"]["output"].shape == (3 * 4, 17)
    assert (saved["costs"]["output"][:, 0] > 0).all()


def test_summary(tmp_path):
    cost = torch.rand(64, 129).sort(dim=1, descending=True).values
    cost[:, 128] = 0
    torch.save({"costs": {"output": cost}}, tmp_path / "costs.pt")
    text = summary(tmp_path / "costs.pt")
    assert "rank 16 everywhere" in text and "at average 12" in text


def test_one_absurd_text_does_not_choose_the_ranks():
    torch.manual_seed(0)
    results = []
    for _ in range(12):
        output = torch.rand(2, 32, 129, dtype=torch.double).sort(dim=-1, descending=True).values
        output[0] *= 100  # the states of the first layer matter most
        results.append({"energy": output, "readout": output, "size": output[..., 0], "output": output, "count": 1})
    results[3]["output"] = results[3]["output"].clone()
    results[3]["output"][1] *= 1e6
    columns = uneven.allocate(average(results)["output"], 16).view(2, 32)
    assert columns[0].sum() > columns[1].sum()


def test_other_answers_replace_the_shipped_ones(tmp_path):
    class Tokenizer:
        def apply_chat_template(self, chat, **kwargs):
            return chat[0]["content"]

        def __call__(self, text, **kwargs):
            return SimpleNamespace(input_ids=[ord(c) for c in text])

    answers = tmp_path / "answers.jsonl"
    answers.write_text("\n".join(json.dumps({"prompt": "q", "response": x * 30}) for x in "ab"))
    texts = calibrate.reasoning_texts(Tokenizer(), 2, 20, answers=answers)
    assert [bytes(t.tolist()).decode() for t in texts] == ["q" + "a" * 19, "q" + "b" * 19]
    with pytest.raises(ValueError, match="only fill 2 texts"):
        calibrate.reasoning_texts(Tokenizer(), 3, 20, answers=answers)
