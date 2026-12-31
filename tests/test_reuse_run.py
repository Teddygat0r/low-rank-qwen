"""Which earlier runs scripts/reuse_run.py takes over, and the seed that it finds in their logs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from reuse_run import reused, server_seed  # noqa: E402

from lowrank_qwen.data import Problem  # noqa: E402

PROBLEMS = [Problem("1/0", "", "5"), Problem("1/1", "", "5")]


def old(answers=(("1/0", "5"), ("1/1", "5")), max_tokens=81920):
    return {"max_tokens": max_tokens, "problems": [{"id": i, "answer": answer} for i, answer in answers]}


def test_a_whole_run_of_the_same_questions_is_taken():
    assert reused(old(), PROBLEMS, 81920) == old()


@pytest.mark.parametrize(
    "run", [old([("1/0", "5")]), old([("1/0", "5"), ("1/1", "6")]), old([("1/0", "5")] * 2), old(max_tokens=49152)]
)
def test_other_runs_are_refused(run):
    with pytest.raises(ValueError):
        reused(run, PROBLEMS, 81920)


def test_the_seed_of_the_server_is_in_its_log():
    assert (
        server_seed("server_args=ServerArgs(tp_size=1, random_seed=123, x=2)\nserver_args={'random_seed': 123}") == 123
    )


@pytest.mark.parametrize("log", ["nothing", "random_seed=1 random_seed=2", "random_seed=None"])
def test_a_log_without_one_clear_seed_is_refused(log):
    with pytest.raises(ValueError):
        server_seed(log)
