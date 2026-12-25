import pytest

from lowrank_qwen.serve import DEFAULT_STATE, server_command


def test_default_state_needs_no_files_of_the_user(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    environment, command = server_command(DEFAULT_STATE, "Qwen/Qwen3.5-4B", ["--port", "1234"])
    assert environment["LOWRANK_QWEN_ADAPTIVE"] == DEFAULT_STATE
    assert environment["LOWRANK_QWEN_RANKS"].endswith("lowrank_qwen/ranks/Qwen3.5-4B.pt")
    assert "--disable-radix-cache" in command and command[-2:] == ["--port", "1234"]
    assert command[command.index("--mamba-ssm-dtype") + 1] == "bfloat16"


def test_equal_ranks_work_for_every_model():
    environment, command = server_command("adaptive-r16-svd", "Qwen/Qwen3.5-27B", [])
    assert "LOWRANK_QWEN_RANKS" not in environment and "--mamba-ssm-dtype" not in command
    assert "--disable-decode-cuda-graph" in command


def test_unknown_formats_and_uncalibrated_models_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="not a state format"):
        server_command("dense", "Qwen/Qwen3.5-4B", [])
    with pytest.raises(FileNotFoundError, match="lowrank_qwen.calibrate"):
        server_command(DEFAULT_STATE, "Qwen/Qwen3.5-27B", [])


def test_ranks_of_the_user(tmp_path):
    ranks = tmp_path / "ranks.pt"
    with pytest.raises(FileNotFoundError, match="no file"):
        server_command(DEFAULT_STATE, "my-org/my-model", [], ranks)
    ranks.touch()
    environment, _ = server_command(DEFAULT_STATE, "my-org/my-model", [], ranks)
    assert environment["LOWRANK_QWEN_RANKS"] == str(ranks)
    with pytest.raises(ValueError, match="same rank"):
        server_command("adaptive-r16-rebasis-bf16", "my-org/my-model", [], ranks)
