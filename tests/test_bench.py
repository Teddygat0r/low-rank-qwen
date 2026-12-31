"""How scripts/bench.py asks a server for answers with reasoning, against a server that only pretends to be one."""

import asyncio
import json
import sys
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import unused_port

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import bench  # noqa: E402

from lowrank_qwen.data import Benchmark, Problem, extract_number, same_number  # noqa: E402

FINISHED, CUT_OFF = ("maybe 5?\n</think>\n\nFinal answer: 6", "stop"), ("maybe 6", "length")


@pytest.fixture
def ask(monkeypatch, tmp_path):
    """Run the script on a server that gives `answers` without their `special` tokens, unless asked for them."""

    def ask(answers, special=(), thinking=True, extra=()):
        problems = [Problem(str(i), str(i), "6") for i in range(len(answers))]
        benchmark = Benchmark(problems, thinking, max_tokens=8, extract=extract_number, same=same_number)

        async def answer(request):
            body = await request.json()
            ask.requests.append(body)
            text, reason = answers[int(body["messages"][0]["content"])]
            if body.get("skip_special_tokens", True):
                for token in special:
                    text = text.replace(token, "")
            choice = {"message": {"content": text}, "finish_reason": reason}
            return web.json_response({"choices": [choice], "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

        async def run(url, *args):
            app = web.Application()
            app.router.add_post("/v1/chat/completions", answer)
            runner = web.AppRunner(app)
            await runner.setup()
            await web.TCPSite(runner, "127.0.0.1", port).start()
            try:
                return await original(url, *args)
            finally:
                await runner.cleanup()

        port, original = unused_port(), bench.run
        monkeypatch.setattr(bench, "run", run)
        monkeypatch.setitem(bench.BENCHMARKS, "test", lambda limit: benchmark)
        options = ["--port", str(port), "--label", "x", "--out-dir", str(tmp_path)]
        monkeypatch.setattr(sys, "argv", ["bench.py", *options, f"test:{len(answers)}", *extra])
        bench.main()
        return results(tmp_path)

    ask.requests = []
    return ask


def results(folder: Path) -> dict:
    return json.loads((folder / "test/x.json").read_text())


@pytest.mark.parametrize("special", [[], ["</think>"]], ids=["Qwen3.5", "Qwen4"])
def test_the_end_of_the_reasoning_reaches_the_grader(ask, special):
    result = ask([FINISHED, CUT_OFF], special)
    assert [p["extracted"] for p in result["problems"]] == ["6", None]  # cut off while reasoning: no answer
    assert (result["num_correct"], result["num_without_answer"]) == (1, 1)


def test_the_script_fails_if_no_answer_ends_its_reasoning(ask, tmp_path):
    with pytest.raises(SystemExit, match="no answer of test contains </think>"):
        ask([("maybe 5?\n\n\nFinal answer: 6", "stop"), CUT_OFF], [])
    assert results(tmp_path)["num_without_answer"] == 2  # saved nevertheless


def test_without_reasoning_no_tag_is_needed(ask):
    assert ask([("Final answer: 6", "stop")], [], thinking=False)["num_correct"] == 1


def test_the_model_goes_on_with_a_reply_that_is_begun(monkeypatch):
    sent = []

    class Session:
        def post(self, url, json):
            sent.append(json)
            raise ConnectionError

    benchmark = Benchmark([], False, max_tokens=8, extract=extract_number, same=same_number)
    for start in "", " The answer is":
        with pytest.raises(ConnectionError):
            asyncio.run(bench.solve(Session(), "", benchmark, Problem("0", "2 + 4?", "6", start)))
    plain, begun = sent
    assert [m["role"] for m in plain["messages"]] == ["user"] and "continue_final_message" not in plain
    assert (
        begun["messages"][-1] == {"role": "assistant", "content": " The answer is"} and begun["continue_final_message"]
    )


def test_every_answer_has_a_seed_that_a_second_run_repeats(ask, tmp_path):
    first = ask([FINISHED, FINISHED], extra=["--seed", "3"])
    sent = {body["messages"][0]["content"]: body["seed"] for body in ask.requests}
    assert {p["id"]: p["seed"] for p in first["problems"]} == sent and len(set(sent.values())) == 2
    assert first["seed"] == 3 and all(0 <= seed < 2**31 for seed in sent.values())
    assert [p["seed"] for p in ask([FINISHED, FINISHED], extra=["--seed", "3"])["problems"]] == list(sent.values())
    assert not set(sent.values()) & {p["seed"] for p in ask([FINISHED, FINISHED], extra=["--seed", "4"])["problems"]}


def test_without_a_seed_the_server_chooses(ask):
    assert ask([FINISHED])["problems"][0]["seed"] is None
    assert "seed" not in ask.requests[0]


def test_a_result_that_exists_is_not_run_again(ask):
    ask([FINISHED], extra=["--seed", "1"])
    assert ask([CUT_OFF], extra=["--seed", "2", "--skip-existing"])["seed"] == 1
    assert len(ask.requests) == 1
