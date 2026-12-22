import pytest

from lowrank_qwen.data import Benchmark, extract_choice, extract_number, same_number, visible_reply


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("She has 3 apples and buys 4.\nFinal answer: 7", "7"),
        ("...\n**Final answer:** $1,234.50", "1234.50"),
        ("Final answer: 12\nWait, recheck.\nFinal answer: -15.", "-15"),
        ("So the total is $\\boxed{42}$.", "42"),
        ("First 10, then 20, so 30 in total.", "30"),
        ("I cannot solve this.", None),
    ],
)
def test_extract_number(reply, expected):
    assert extract_number(reply) == expected


def test_same_number_compares_values_not_strings():
    assert same_number("18.00", "18")
    assert same_number("1234", "1,234")
    assert not same_number("18.5", "18")


@pytest.mark.parametrize(("reply", "expected"), [("B", "B"), ("**C**", "C"), ("The answer is D.", "D"), ("none", None)])
def test_extract_choice(reply, expected):
    assert extract_choice(reply) == expected


def test_reasoning_is_not_part_of_the_reply():
    assert visible_reply("so maybe 5?\n</think>\n\nFinal answer: 6", thinking=True) == "\n\nFinal answer: 6"
    assert visible_reply("still thinking, maybe 5", thinking=True) == ""
    assert visible_reply("Final answer: 6", thinking=False) == "Final answer: 6"


def test_an_unfinished_reasoning_block_is_graded_as_no_answer():
    benchmark = Benchmark(problems=[], thinking=True, max_tokens=8, extract=extract_number, same=same_number)
    assert benchmark.grade("the answer could be 6", "6") == (None, False)
    assert benchmark.grade("hmm 5\n</think>\nFinal answer: 6", "6") == ("6", True)
