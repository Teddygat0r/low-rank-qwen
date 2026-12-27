import shutil
import subprocess
from pathlib import Path

import pytest

from lowrank_qwen import livecodebench
from lowrank_qwen.livecodebench import extract_code, hidden_tests, problems, prompt, run_tests, solves

needs_files = pytest.mark.skipif(not livecodebench.FOLDER.exists(), reason="LiveCodeBench is not downloaded")
needs_sandbox = pytest.mark.skipif(
    not livecodebench.FOLDER.exists() or shutil.which("bwrap") is None, reason="needs LiveCodeBench and bwrap"
)

DOUBLE = {"inputs": ["2\n", "5\n"], "outputs": ["4\n", "10\n"], "fn_name": None}


def test_extracts_the_last_code_block():
    assert extract_code("First try:\n```python\na = 1\n```\nBetter:\n```python\na = 2\nb = 3\n```\nDone.") == "a = 2\nb = 3"
    assert extract_code("no code here") is None
    assert extract_code("```python\nnever closed") is None


@needs_files
def test_selects_the_problems_of_the_paper():
    rows = problems().values()
    assert [sum(row["difficulty"] == level for row in rows) for level in ("easy", "medium", "hard")] == [31, 39, 61]
    assert all(len(hidden_tests(row)["inputs"]) == len(hidden_tests(row)["outputs"]) > 0 for row in list(rows)[:5])


@needs_files
def test_prompt_contains_the_starter_code_only_where_there_is_some():
    assert "def maxDifference(self, s: str)" in prompt(problems()["3753"])
    assert "# YOUR CODE HERE" in prompt(problems()["abc391_a"])


@needs_sandbox
@pytest.mark.parametrize(
    ("code", "passes"),
    [
        ("print(2 * int(input()))", True),
        ("print(4)", False),  # right on the first test only
        ("print(2 * int(input())", False),  # does not compile
        ("while True: pass", False),
        ("x = [0] * 2**32\nprint(2 * int(input()))", False),  # 32 GiB
        ("import sys\nprint('noise', file=sys.stderr)\nprint(2 * int(input()))", True),
    ],
)
def test_grades_programs(code, passes):
    assert run_tests(code, DOUBLE) is passes


@needs_sandbox
@pytest.mark.parametrize(
    "attempt",
    [
        "import socket; socket.create_connection(('1.1.1.1', 53), timeout=3)",
        "import io; io.FileIO('/usr/written', 'w')",
        (
            "import pathlib; assert not pathlib.Path.home().joinpath('.ssh').exists(); "
            f"pathlib.Path({str(Path(__file__).parent)!r}).stat()"
        ),
        "import pathlib; pathlib.Path('/etc/passwd').read_bytes()",
    ],
)
def test_programs_cannot_leave_the_sandbox(attempt):
    """Each attempt must raise; if it got through, the program prints a wrong answer."""
    code = f"n = int(input())\ntry:\n    {attempt}\n    print('escaped')\nexcept Exception:\n    print(2 * n)"
    assert run_tests(code, DOUBLE)


@needs_sandbox
def test_programs_cannot_start_endless_processes():
    code = """import os
n, started = int(input()), 0
try:
    while started < 200:
        os.posix_spawn("/usr/bin/sleep", ["sleep", "1"], {})
        started += 1
except OSError:
    pass
for _ in range(started):
    os.wait()
print(2 * n if 0 < started < 200 else "no limit")"""
    assert run_tests(code, DOUBLE)


@needs_sandbox
def test_a_program_that_hangs_the_grader_counts_as_wrong(monkeypatch, capsys):
    def hang(code, tests):
        raise subprocess.TimeoutExpired("bwrap", 60)

    monkeypatch.setattr(livecodebench, "run_tests", hang)
    assert not solves("print(1)", "abc391_a")
    assert "abc391_a: counted as wrong" in capsys.readouterr().out


@needs_sandbox
def test_solves_real_problems_of_both_kinds():
    leetcode = """from collections import Counter
class Solution:
    def maxDifference(self, s):
        counts = Counter(s).values()
        return max(c for c in counts if c % 2) - min(c for c in counts if c % 2 == 0)"""
    assert solves(leetcode, "3753")
    assert not solves(leetcode.replace("max(", "min("), "3753")
    atcoder = "print(input().translate(str.maketrans('NESW', 'SWNE')))"
    assert solves(atcoder, "abc391_a")
    assert not solves("print('S')", "abc391_a")
