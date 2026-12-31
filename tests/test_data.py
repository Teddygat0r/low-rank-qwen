import json

import pytest

from lowrank_qwen import data
from lowrank_qwen.data import (
    Benchmark,
    ChatTurn,
    extract_boxed,
    extract_choice,
    extract_number,
    memory_chats,
    same_formula,
    same_number,
    visible_reply,
)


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


def test_memory_chats_ask_only_about_listed_codes():
    chats = memory_chats(count=3, rounds=5, facts=8)
    assert len(chats) == 3 and chats == memory_chats(count=3, rounds=5, facts=8)
    for turns in chats:
        assert [turn.kind for turn in turns] == ["list"] + ["math", "recall"] * 5
        recalls = [turn for turn in turns if turn.kind == "recall"]
        assert len({turn.prompt for turn in recalls}) == 5
        for turn in recalls:
            name = turn.prompt.removeprefix("What is the locker code of ").split("?")[0]
            assert f"\n{name}: {turn.answer}\n" in turns[0].prompt


def test_chat_replies_are_graded_by_kind():
    recall = ChatTurn("recall", "", "4821", 16)
    assert recall.grade("4821") and recall.grade("**4821**.")
    assert not recall.grade("48210") and not recall.grade("4812") and not recall.grade("")
    math = ChatTurn("math", "", "18", 1536)
    assert math.grade("3 * 6 = 18\nFinal answer: 18") and not math.grade("Final answer: 6")


@pytest.mark.parametrize(
    "reply, expected",
    [
        (r"So $\boxed{\frac{7}{2}}$.", r"\frac{7}{2}"),
        (r"First \boxed{1}, but really \boxed{(3+\sqrt{6})^{-1/3}}", r"(3+\sqrt{6})^{-1/3}"),
        ("The answer is 18.", None),
        (r"cut off \boxed{\frac{7}{", None),
        (r"\boxed{}", None),
    ],
)
def test_extract_boxed(reply, expected):
    assert extract_boxed(reply) == expected


@pytest.mark.parametrize(
    "extracted, answer, same",
    [
        (r"\frac{7}{\sqrt{3}}", r"\frac{7}{3}\sqrt{3}", True),
        (r"\frac{1}{\sqrt[3]{3+\sqrt{6}}}", r"(3+\sqrt{6})^{-1/3}", True),
        (r"\frac{100(2^{100}-1)}{2^{101}-1}", r"50(1 - \frac{1}{2^{101} - 1})", True),
        ("50", r"50(1 - \frac{1}{2^{101} - 1})", False),
        ("74", r"74^\circ", True),
        ("20,460", "20460", True),
        ("3^{2024}", "3^{2025}", False),
        (r"\text{no such line}", "18", False),
        (r"\frac{-1 \pm \sqrt{17}}{2}", r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}", True),
        (r"\frac{-1+\sqrt{17}}{2}", r"\frac{-1+\sqrt{17}}{2}, \frac{-1-\sqrt{17}}{2}", False),
    ],
)
def test_same_formula(extracted, answer, same):
    assert same_formula(extracted, answer) == same


def test_ruler_scores_the_share_of_the_answers(tmp_path, monkeypatch):
    row = {
        "index": 7,
        "input": "A long text. Which words?",
        "outputs": ["Apple", "pear"],
        "answer_prefix": " They are:",
    }
    file = tmp_path / "32k/seed43/cwe/validation.jsonl"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps(row) + "\n")
    monkeypatch.setattr(data, "RULER_FOLDER", tmp_path)
    benchmark = data.BENCHMARKS["ruler-cwe-32k-seed43"](1)
    (problem,) = benchmark.problems
    assert problem.prompt == row["input"] and problem.start_of_reply == " They are:" and benchmark.max_tokens == 120
    assert benchmark.grade(" 1. apple 2. PEAR", problem.answer)[1] == 1
    assert benchmark.grade(" 1. apple 2. plum", problem.answer)[1] == 0.5
    assert benchmark.grade("", problem.answer)[1] == 0


def test_gpqa_keeps_the_right_answer_under_its_letter(tmp_path, monkeypatch):
    columns = ["Question", "Correct Answer", "Incorrect Answer 1", "Incorrect Answer 2", "Incorrect Answer 3"]
    rows = [[f"Q{i}?", "right", "x", "y", "z"] for i in range(20)]
    (tmp_path / "gpqa.csv").write_text("\n".join(",".join(row) for row in [columns, *rows]))
    monkeypatch.setattr(data, "GPQA", str(tmp_path / "gpqa.csv"))
    benchmark = data.BENCHMARKS["gpqa"](20)
    assert all(f"\n{p.answer}. right\n" in p.prompt for p in benchmark.problems)
    assert {p.answer for p in benchmark.problems} == set("ABCD")
    assert benchmark == data.BENCHMARKS["gpqa"](20)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (r"\boxed{B}", "B"),
        (r"\boxed{\text{C}}", "C"),
        (r"\boxed{(A)}", "A"),
        (r"\boxed{D. 5 m}", "D"),
        (r"\boxed{Carbon}", None),
        (r"\boxed{\frac{1}{2}}", None),
        ("The answer is B.", None),
    ],
)
def test_the_letter_of_a_choice_comes_from_the_box(reply, expected):
    assert data._extract_boxed_choice(reply) == expected
