import pytest
import torch

from lowrank_qwen.serve import DEFAULT_STATE, KDA_PLUGIN, KDA_STATE, WITH_GUESSING, WITHOUT_CUDA, server_command
from lowrank_qwen.sglang_adaptive.cuda import launch


def test_default_state_needs_no_files_of_the_user(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    environment, command = server_command(None, "Qwen/Qwen3.5-4B", ["--port", "1234"])
    assert environment["LOWRANK_QWEN_ADAPTIVE"] == DEFAULT_STATE == "adaptive-u16-int8-w8-r16"
    assert environment["LOWRANK_QWEN_RANKS"].endswith("lowrank_qwen/ranks/Qwen3.5-4B.pt")
    assert environment["LOWRANK_QWEN_CUDA"] == "decode,fold"
    assert "--disable-radix-cache" in command and command[-2:] == ["--port", "1234"]
    assert command[command.index("--mamba-ssm-dtype") + 1] == "bfloat16"
    assert not any("speculative" in word for word in command)  # guessing ahead (MTP) is for the user to turn on


def test_only_formats_with_cuda_kernels_ask_for_them(monkeypatch):
    monkeypatch.setenv("LOWRANK_QWEN_CUDA", "decode,fold")  # left over in the user's shell
    for state, kernels in {
        WITHOUT_CUDA: "",
        "adaptive-r16-bf16": "",
        "adaptive-u12-w8": "",
        "adaptive-u12-bf16-w16": "",
        "adaptive-u12-fastrebase-bf16-w8": "",
        WITH_GUESSING: "",  # built only for checks of several tokens
        "adaptive-u16-bf16-w8-r16": "decode,fold",
        "adaptive-u20-int8-w8-r16": "decode,fold",
    }.items():
        assert server_command(state, "Qwen/Qwen3.5-9B", [])[0]["LOWRANK_QWEN_CUDA"] == kernels, state


def test_flashinfer_reads_prompts_where_our_cuda_kernels_run():
    flag, both = "--linear-attn-prefill-backend", ["--linear-attn-prefill-backend", "flashinfer"]
    for state, extra, expected in (
        (DEFAULT_STATE, [], both),
        (None, ["--speculative-algorithm", "NEXTN"], both),
        (WITHOUT_CUDA, [], []),
        (DEFAULT_STATE, [flag, "triton"], [flag, "triton"]),
        (DEFAULT_STATE, ["--linear-attn-backend=triton"], []),
        (DEFAULT_STATE, ["--chunked-prefill-size", "8192"], both),
        (DEFAULT_STATE, ["--chunked-prefill-size", "65536"], []),
        (DEFAULT_STATE, ["--chunked-prefill-size", "-1"], []),
        (DEFAULT_STATE, ["--enable-dynamic-chunking"], []),
    ):
        command = server_command(state, "Qwen/Qwen3.5-4B", extra)[1]
        found = [word for word in command if word in (flag, "flashinfer", "triton")]
        assert found == expected, (state, extra)


def test_cuda_kernels_are_refused_where_they_cannot_run(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA A100")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (8, 0))
    with pytest.raises(RuntimeError, match="H100 and H200 GPUs, not for NVIDIA A100"):
        launch.check_machine()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (9, 0))
    monkeypatch.setattr(launch, "NVCC", launch.Path("/nowhere/nvcc"))
    with pytest.raises(RuntimeError, match="not at /nowhere/nvcc"):
        launch.check_machine()


def test_decode_steps_are_recorded_for_512_chats_unless_the_user_chooses():
    def recorded(*extra, state=DEFAULT_STATE):
        command = server_command(state, "Qwen/Qwen3.5-4B", list(extra))[1]
        assert command[len(command) - len(extra) :] == list(extra)
        ours = command[: len(command) - len(extra)]
        return ours[ours.index("--cuda-graph-max-bs-decode") + 1] if "--cuda-graph-max-bs-decode" in ours else None

    assert recorded() == recorded("--port", "1", "--cuda-graph-max-bs-prefill", "4096") == "512"
    assert recorded("--cuda-graph-backend-prefill=disabled", state=WITHOUT_CUDA) == "512"
    for extra in (
        ["--cuda-graph-max-bs-decode", "64"],
        ["--cuda-graph-max-bs-decode=1024"],
        ["--cuda-graph-bs-decode", "1", "2", "4"],
        ["--cuda-graph-config", '{"decode": {"max_bs": 64}}'],
        ["--max-running-requests", "1000"],
        ["--max-running", "1000"],  # SGLang takes shortened names
        ["--disable-decode-cuda-graph"],
        ["--speculative-algorithm", "NEXTN"],
    ):
        assert recorded(*extra) is None, extra


MTP = ["--speculative-algorithm", "NEXTN"]


@pytest.mark.parametrize(
    "extra, state, kernels",
    [
        ([], DEFAULT_STATE, "decode,fold"),
        ([*MTP, "--speculative-num-steps", "3", "--speculative-num-draft-tokens", "4"], WITH_GUESSING, "decode"),
        (MTP, WITH_GUESSING, "decode"),  # SGLang then chooses 3 guesses
        (["--speculative-algo=NEXTN"], WITH_GUESSING, "decode"),
        ([*MTP, "--speculative-num-steps", "1", "--speculative-num-draft-tokens=2"], DEFAULT_STATE, "decode,fold"),
    ],
)
def test_the_default_state_with_guessing(extra, state, kernels):
    environment, _ = server_command(None, "Qwen/Qwen3.5-4B", extra)
    assert (environment["LOWRANK_QWEN_ADAPTIVE"], environment["LOWRANK_QWEN_CUDA"]) == (state, kernels)
    for chosen in DEFAULT_STATE, "adaptive-u20-int8-w8-r16", WITHOUT_CUDA:  # what the user asks for wins
        assert server_command(chosen, "Qwen/Qwen3.5-4B", extra)[0]["LOWRANK_QWEN_ADAPTIVE"] == chosen


def test_options_in_a_config_file_count(tmp_path):
    file = tmp_path / "server.yaml"
    for text, state, recorded in (
        ("port: 1234", DEFAULT_STATE, True),
        ("speculative_algorithm: NEXTN", WITH_GUESSING, False),
        ("cuda-graph-max-bs-decode: 64", DEFAULT_STATE, False),
        ("", DEFAULT_STATE, True),
    ):
        file.write_text(text)
        environment, command = server_command(None, "Qwen/Qwen3.5-4B", ["--config", str(file)])
        assert environment["LOWRANK_QWEN_ADAPTIVE"] == state and ("--cuda-graph-max-bs-decode" in command) == recorded


def test_equal_ranks_work_for_every_model():
    environment, command = server_command("adaptive-r16-svd", "Qwen/Qwen3.5-27B", [])
    assert "LOWRANK_QWEN_RANKS" not in environment and "--mamba-ssm-dtype" not in command
    assert "--disable-decode-cuda-graph" in command


def test_unknown_formats_and_uncalibrated_models_are_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="not a state format"):
        server_command("dense", "Qwen/Qwen3.5-4B", [])
    with pytest.raises(FileNotFoundError, match="lowrank_qwen.calibrate"):
        server_command(DEFAULT_STATE, "Qwen/Qwen3.5-0.8B", [])


def test_models_with_kimi_delta_attention(tmp_path):
    ranks = tmp_path / "ranks.pt"
    ranks.touch()
    for kind in ("kimi_k3", "kimi_k31", "kimi_linear", "glm5_next"):
        model = tmp_path / kind
        model.mkdir()
        (model / "config.json").write_text(f'{{"model_type": "{kind}"}}')
        environment, command = server_command(None, str(model), ["--tp-size", "8"], ranks)
        assert environment["SGLANG_EXTERNAL_MODEL_PACKAGE"] == KDA_PLUGIN
        assert environment["LOWRANK_QWEN_ADAPTIVE"] == KDA_STATE and environment["LOWRANK_QWEN_CUDA"] == "decode,fold"
        assert environment["LOWRANK_QWEN_RANKS"] == str(ranks) and command[-2:] == ["--tp-size", "8"]
        assert command[command.index("--mamba-ssm-dtype") + 1] == "bfloat16"
        assert "--disable-radix-cache" in command and "--linear-attn-prefill-backend" not in command
        environment, command = server_command("adaptive-u16-int8-w8-r16", str(model), [], ranks)
        assert environment["LOWRANK_QWEN_CUDA"] == "decode,fold"
        assert command[command.index("--mamba-ssm-dtype") + 1] == "bfloat16"
        for state in ("adaptive-u16-int8-w4-r16", WITH_GUESSING, WITHOUT_CUDA, "adaptive-u16-bf16-w16"):
            with pytest.raises(ValueError, match="not built for this kind of model"):
                server_command(state, str(model), [], ranks)
        with pytest.raises(ValueError, match="guessing ahead"):
            server_command(None, str(model), ["--speculative-algorithm", "NEXTN"], ranks)


def test_ranks_of_the_user(tmp_path):
    ranks = tmp_path / "ranks.pt"
    with pytest.raises(FileNotFoundError, match="no file"):
        server_command(DEFAULT_STATE, "my-org/my-model", [], ranks)
    ranks.touch()
    environment, _ = server_command(DEFAULT_STATE, "my-org/my-model", [], ranks)
    assert environment["LOWRANK_QWEN_RANKS"] == str(ranks)
    with pytest.raises(ValueError, match="same rank"):
        server_command("adaptive-r16-bf16", "my-org/my-model", [], ranks)


def test_qwen4_runs_no_code_of_the_model_unless_allowed(tmp_path):
    folder = tmp_path / "Qwen4-35B-A3B"  # the ranks are found by this name
    folder.mkdir()
    (folder / "config.json").write_text('{"model_type": "qwen4_moe"}')
    _, command = server_command(None, str(folder), [])
    assert command[command.index("--tokenizer-path") + 1] == str(folder / "tokenizer-compat")
    assert command[command.index("--qsa-indexer-dtype") + 1] == "fp8_e4m3" and "--disable-multimodal" in command
    assert command[command.index("--mem-fraction-static") + 1] == "0.85"
    _, command = server_command(None, str(folder), ["--trust-remote-code", "--qsa-indexer-dtype", "bfloat16", "--mem-fraction-static=0.8"])
    assert "--tokenizer-path" not in command and "--disable-multimodal" not in command
    assert command.count("--qsa-indexer-dtype") == 1 and "--mem-fraction-static" not in command
    assert "--qsa-indexer-dtype" not in server_command(None, "Qwen/Qwen3.5-4B", [])[1]
