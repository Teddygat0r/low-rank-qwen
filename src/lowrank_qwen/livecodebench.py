"""LiveCodeBench: programming contest problems, graded by running the model's program on hidden tests.

The problems, the prompt and the grading are those of the official runner. Its own guard is, as it
says itself, "NOT a security sandbox", so it runs inside bubblewrap (`bwrap`): no network, no files
but the Python installation and the runner, and limits on memory, processes and time.

Fetch the problems and the runner once, into `FOLDER`:
    curl -L --create-dirs -o artifacts/benchmarks/livecodebench/test6.jsonl \\
      https://huggingface.co/datasets/livecodebench/code_generation_lite/resolve/0fe84c3912ea0c4d4a78037083943e8f0c4dd505/test6.jsonl
    curl -L https://codeload.github.com/LiveCodeBench/LiveCodeBench/tar.gz/28fef95ea8c9f7a547c8329f2cd3d32b92c1fa24 |
      tar -xz -C artifacts/benchmarks/livecodebench --strip-components=1 --wildcards '*/lcb_runner'
"""

from __future__ import annotations

import base64
import functools
import io
import json
import pickle
import subprocess
import sys
import sysconfig
import zlib
from pathlib import Path

FOLDER = Path("artifacts/benchmarks/livecodebench")
FIRST_DATE = "2025-02-01"
"""With the file above this selects the 131 problems (February to April 2025) of the ReBasis paper."""

SECONDS_PER_TEST = 6  # the official limit
MEMORY_BYTES = 8 * 2**30
PROCESSES = 64


@functools.cache
def problems() -> dict[str, dict]:
    """The rows of the dataset, by question id."""
    with open(FOLDER / "test6.jsonl") as file:
        rows = [json.loads(line) for line in file]
    return {row["question_id"]: row for row in rows if row["contest_date"] >= FIRST_DATE}


def prompt(row: dict) -> str:
    """The official system message and question template, as one user message."""
    if row["starter_code"]:
        instruction = (
            "You will use the following starter code to write the solution to the problem and enclose your code "
            "within delimiters."
        )
        code = row["starter_code"]
    else:
        instruction = (
            "Read the inputs from stdin solve the problem and write the answer to stdout (do not directly test on "
            "the sample inputs). Enclose your code within delimiters as follows. Ensure that when the python program "
            "runs, it reads the inputs, runs the algorithm and writes output to STDOUT."
        )
        code = "# YOUR CODE HERE"
    return (
        "You are an expert Python programmer. You will be given a question (problem specification) and will generate "
        "a correct Python program that matches the specification and passes all tests.\n\n"
        f"### Question:\n{row['question_content']}\n\n### Format: {instruction}\n```python\n{code}\n```\n\n"
        "### Answer: (use the provided format with backticks)\n\n"
    )


def extract_code(reply: str) -> str | None:
    """The last code block of a reply."""
    lines = reply.split("\n")
    fences = [i for i, line in enumerate(lines) if "```" in line]
    return "\n".join(lines[fences[-2] + 1 : fences[-1]]) if len(fences) >= 2 else None


class _PlainData(pickle.Unpickler):
    """Unpickles strings and containers only: a pickle from the internet could otherwise run any code."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused to load {module}.{name}")


def hidden_tests(row: dict) -> dict:
    """All tests of a problem, in the format of the official runner."""
    packed = zlib.decompress(base64.b64decode(row["private_test_cases"]))
    tests = json.loads(row["public_test_cases"]) + json.loads(_PlainData(io.BytesIO(packed)).load())
    return {
        "inputs": [test["input"] for test in tests],
        "outputs": [test["output"] for test in tests],
        "fn_name": json.loads(row["metadata"]).get("func_name"),
    }


# Runs inside the sandbox. The program under test may print at any moment, so the verdict gets its own
# file descriptor and the normal output goes nowhere.
_GRADER = f"""
import json, os, resource, sys
verdict = os.fdopen(os.dup(1), "w")
silent = os.open(os.devnull, os.O_WRONLY)
os.dup2(silent, 1), os.dup2(silent, 2)
request = json.load(sys.stdin)
sys.path.insert(0, "/runner")
from lcb_runner.evaluation.compute_code_generation_metrics import evaluate_generations_by_problem
resource.setrlimit(resource.RLIMIT_AS, ({MEMORY_BYTES}, {MEMORY_BYTES}))
resource.setrlimit(resource.RLIMIT_NPROC, ({PROCESSES}, {PROCESSES}))
sample = {{"input_output": json.dumps(request["tests"])}}
results, _ = evaluate_generations_by_problem(([request["code"]], sample, False, {SECONDS_PER_TEST}))
json.dump(all(result > 0 for result in results[0]), verdict)
"""


def _sandbox() -> list[str]:
    # The plain interpreter without our virtual environment, plus the two packages the runner imports.
    python = Path(sys.executable).resolve()
    installed = Path(sysconfig.get_path("purelib"))
    folders = [installed / "numpy", installed / "numpy.libs", installed / "tqdm", FOLDER.resolve() / "lcb_runner"]
    runner = [arg for folder in folders for arg in ("--ro-bind", str(folder), f"/runner/{folder.name}")]
    # fmt: off
    return [
        "bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
        "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/tmp", "--setenv", "OPENBLAS_NUM_THREADS", "1",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--ro-bind", str(python.parents[1]), "/python", *runner,
        "--chdir", "/tmp", f"/python/bin/{python.name}", "-I", "-c", _GRADER,
    ]
    # fmt: on


def run_tests(code: str, tests: dict) -> bool:
    """Whether a program passes all tests. Raises if the sandbox itself fails."""
    # The runner gives up by itself after 7 seconds per test; this only catches a grader that hangs.
    limit = (SECONDS_PER_TEST + 1) * len(tests["inputs"]) + 60
    request = json.dumps({"code": code, "tests": tests})
    done = subprocess.run(_sandbox(), input=request, capture_output=True, text=True, timeout=limit)
    if done.returncode or not done.stdout:
        raise RuntimeError(f"the sandbox failed with exit code {done.returncode}: {done.stderr[-500:]}")
    return json.loads(done.stdout)


def check_sandbox() -> None:
    """Fail before the model spends an hour on answers that could not be graded."""
    tests = {"inputs": ["2\n"], "outputs": ["4\n"], "fn_name": None}
    if not run_tests("print(2 * int(input()))", tests) or run_tests("print(5)", tests):
        raise RuntimeError("the sandbox does not grade a trivial program correctly")


def solves(code: str, question_id: str) -> bool:
    """Whether a program solves a problem. One that takes the grader down with it does not."""
    try:
        return run_tests(code, hidden_tests(problems()[question_id]))
    except (RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"livecodebench {question_id}: counted as wrong, {str(error)[-300:]}", flush=True)
        return False
