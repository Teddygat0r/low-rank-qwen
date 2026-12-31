"""Calibration text and benchmark problems.

Everything is read from the Hugging Face datasets cache. On the cluster that cache is shared
and read-only for us, and `load_dataset` insists on taking a lock file inside it, so splits
that are already cached are opened straight from their Arrow files instead.
"""

from __future__ import annotations

import csv
import functools
import json
import os
import random
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from datasets import Dataset, concatenate_datasets, load_dataset

from lowrank_qwen import livecodebench


def _datasets_cache() -> Path:
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "datasets"


def cached_split(repo: str, config: str, split: str) -> Dataset:
    """Open one split of a dataset, from the local cache if it is there."""
    # The cache folder is named after the repository, but with its own letter case.
    name = repo.replace("/", "___").lower()
    folders = [f for f in _datasets_cache().glob("*") if f.name.lower() == name]
    shard = re.compile(rf".*-{re.escape(split)}(-\d+-of-\d+)?\.arrow")
    files = sorted(f for folder in folders for f in folder.glob(f"{config}/*/*/*.arrow") if shard.fullmatch(f.name))
    if not files:
        return load_dataset(repo, config, split=split)
    return concatenate_datasets([Dataset.from_file(str(f)) for f in files])


# --- Text for calibration and for held-out fidelity measurements ---------------------------


def _wiki_texts(tokenizer, split: str, rng: random.Random):
    articles = cached_split("wikimedia/wikipedia", "20231101.en", "train")
    # Wikipedia ships a single split; the last 1% of articles is our held-out part.
    boundary = len(articles) * 99 // 100
    indices = range(boundary) if split == "train" else range(boundary, len(articles))
    while True:
        yield articles[rng.choice(indices)]["text"][:20_000]


def _chat_texts(tokenizer, split: str, rng: random.Random):
    chats = cached_split("HuggingFaceH4/ultrachat_200k", "default", f"{split}_sft")
    while True:
        yield tokenizer.apply_chat_template(chats[rng.randrange(len(chats))]["messages"], tokenize=False)


def _gsm8k_texts(tokenizer, split: str, rng: random.Random):
    """Multi-turn chats of GSM8K problems with their worked reference solutions."""
    problems = cached_split("openai/gsm8k", "main", split)
    while True:
        messages = []
        for index in rng.sample(range(len(problems)), 12):
            solution = re.sub(r"<<.*?>>", "", problems[index]["answer"]).replace("####", "Final answer:")
            messages += [
                {"role": "user", "content": gsm8k_prompt(problems[index]["question"])},
                {"role": "assistant", "content": solution},
            ]
        yield tokenizer.apply_chat_template(messages, tokenize=False)


def _long_chat_texts(tokenizer, split: str, rng: random.Random):
    """Twelve unrelated chats in a row, as one long conversation that keeps changing topic."""
    chats = cached_split("HuggingFaceH4/ultrachat_200k", "default", f"{split}_sft")
    while True:
        messages = [m for index in rng.sample(range(len(chats)), 12) for m in chats[index]["messages"]]
        yield tokenizer.apply_chat_template(messages, tokenize=False)


TEXT_SOURCES = {"wiki": _wiki_texts, "chat": _chat_texts, "gsm8k": _gsm8k_texts, "longchat": _long_chat_texts}


def text_sequences(tokenizer, sources: str, count: int, length: int, seed: int, split: str = "train") -> torch.Tensor:
    """`[count, length]` token ids: equal shares of each `+`-separated source, shuffled.

    Every sequence is exactly `length` tokens (shorter texts are skipped), so batches need no
    padding. `split` is "train" for calibration and "test" for held-out measurements.
    """
    rng = random.Random(seed)
    names = sources.split("+")
    sequences = []
    for position, name in enumerate(names):
        share = count // len(names) + (position < count % len(names))
        texts = TEXT_SOURCES[name](tokenizer, split, rng)
        while share > 0:
            ids = tokenizer(next(texts), add_special_tokens=False).input_ids
            if len(ids) >= length:
                sequences.append(ids[:length])
                share -= 1
    rng.shuffle(sequences)
    return torch.tensor(sequences)


# --- Benchmarks ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Problem:
    id: str
    prompt: str
    answer: str
    start_of_reply: str = ""
    """Text that the model's reply already begins with; it only writes the rest."""


GREEDY = {"temperature": 0}
# What the Qwen3.5 model card recommends for its reasoning mode. Greedy decoding is not an
# option there: even the dense model then second-guesses itself in a loop on a fifth of GSM8K.
REASONING_SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "presence_penalty": 1.5}


@dataclass(frozen=True)
class Benchmark:
    problems: list[Problem]
    thinking: bool
    """Whether the model reasons in a <think> block before answering."""
    max_tokens: int
    extract: Callable[[str], str | None]
    """Pulls the model's final answer out of its visible reply."""
    same: Callable[[str, str], bool | float]
    """Whether an extracted answer equals the reference answer, or which share of it is right."""
    runs_programs: bool = False
    """Whether `same` runs the answer as a program, which can take minutes."""

    @property
    def sampling(self) -> dict:
        """Decoding parameters for the server."""
        return REASONING_SAMPLING if self.thinking else GREEDY

    def grade(self, response: str, answer: str) -> tuple[str | None, bool | float]:
        """The answer extracted from a raw completion, and whether it is correct (or how much of it)."""
        extracted = self.extract(visible_reply(response, self.thinking))
        return extracted, extracted is not None and self.same(extracted, answer)


END_OF_REASONING = "</think>"


def visible_reply(response: str, thinking: bool) -> str:
    """The part of a raw completion after the reasoning block.

    In thinking mode the completion starts inside the <think> block; if the block never closes
    the model ran out of tokens while reasoning and there is no reply.
    """
    if not thinking:
        return response
    _, closed, reply = response.rpartition(END_OF_REASONING)
    return reply if closed else ""


_NUMBER = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


def extract_number(reply: str) -> str | None:
    """The number after the last "Final answer:", else in the last \\boxed{}, else the last number."""
    for pattern in (rf"Final answer:\**\s*\$?\s*({_NUMBER})", rf"\\boxed\{{\s*\$?({_NUMBER})", rf"({_NUMBER})"):
        found = re.findall(pattern, reply, flags=re.IGNORECASE)
        if found:
            return found[-1].replace(",", "").rstrip(".")
    return None


def same_number(extracted: str, answer: str) -> bool:
    try:
        return abs(float(extracted) - float(answer.replace(",", ""))) < 1e-6
    except ValueError:
        return False


def extract_boxed(reply: str) -> str | None:
    """The content of the last \\boxed{}, which may contain braces itself."""
    start = reply.rfind(r"\boxed{")
    if start < 0:
        return None
    start += len(r"\boxed{")
    depth = 1
    for end in range(start, len(reply)):
        depth += {"{": 1, "}": -1}.get(reply[end], 0)
        if depth == 0:
            return reply[start:end].strip() or None
    return None


def same_formula(extracted: str, answer: str) -> bool:
    """Whether two LaTeX answers have the same value, such as 7/\\sqrt{3} and \\frac{7}{3}\\sqrt{3}."""
    from math_verify import parse, verify

    if r"\pm" in extracted:  # short for both values, which `verify` compares as a set
        extracted = ", ".join(extracted.replace(r"\pm", sign) for sign in "+-")
    return bool(verify(*(parse(rf"\boxed{{{formula}}}") for formula in (answer, extracted))))


def extract_choice(reply: str) -> str | None:
    found = re.search(r"\b([ABCD])\b", reply)
    return found.group(1) if found else None


def gsm8k_prompt(question: str) -> str:
    return f'{question}\n\nSolve the problem step by step. Finish with a line of the form "Final answer: <number>".'


def _gsm8k(limit: int, thinking: bool, split: str = "test") -> Benchmark:
    rows = cached_split("openai/gsm8k", "main", split).select(range(limit))
    problems = [
        Problem(str(i), gsm8k_prompt(row["question"]), row["answer"].split("####")[-1].strip())
        for i, row in enumerate(rows)
    ]
    return Benchmark(problems, thinking, 4096 if thinking else 1536, extract_number, same_number)


def _mmlu(limit: int, seed: int = 0) -> Benchmark:
    rows = cached_split("cais/mmlu", "all", "test")
    problems = []
    for index in random.Random(seed).sample(range(len(rows)), limit):
        row = rows[index]
        options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"]))
        prompt = f"{row['question']}\n\n{options}\n\nAnswer with a single letter (A, B, C or D) and nothing else."
        problems.append(Problem(f"{row['subject']}/{index}", prompt, "ABCD"[row["answer"]]))
    return Benchmark(problems, False, 8, extract_choice, str.__eq__)


def _aime(limit: int) -> Benchmark:
    rows = cached_split("di-zhang-fdu/AIME_1983_2024", "default", "train")
    recent = sorted((row for row in rows if int(row["Year"]) >= 2022), key=lambda row: row["ID"], reverse=True)
    problems = [
        Problem(
            row["ID"],
            f'{row["Question"]}\n\nFinish with a line of the form "Final answer: <integer>".',
            str(row["Answer"]),
        )
        for row in recent[:limit]
    ]
    return Benchmark(problems, True, 16384, extract_number, same_number)


CONTEST_FILE = "artifacts/benchmarks/{contest}.parquet"
CONTEST_SAMPLES = 4


def _contest(limit: int, contest: str) -> Benchmark:
    """A math contest of MathArena, like HMMT February 2026 in the ReBasis paper (arXiv 2612.27979): four samples of each problem.

    `hmmt_feb_2026` has 33 problems, `hmmt_feb_2025`, `hmmt_nov_2025` and `aime_2026` have 30. The id is
    `<problem>/<sample>`. Fetch each file once (`scripts/long_answers.sh fetch`), for example with
    curl -L --create-dirs -o artifacts/benchmarks/hmmt_feb_2026.parquet \\
      https://huggingface.co/datasets/MathArena/hmmt_feb_2026/resolve/main/data/train-00000-of-00001.parquet
    """
    import pyarrow.parquet

    rows = pyarrow.parquet.read_table(CONTEST_FILE.format(contest=contest)).to_pylist()[:limit]
    problems = [
        Problem(
            f"{row['problem_idx']}/{sample}",
            f"{row['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            str(row["answer"]),
        )
        for row in rows
        for sample in range(CONTEST_SAMPLES)
    ]
    return Benchmark(problems, True, 81920, extract_boxed, same_formula)


BEYOND_AIME = "artifacts/benchmarks/beyond_aime.parquet"
GPQA = "artifacts/benchmarks/gpqa_diamond.csv"
"""Both are fetched by `scripts/seeded_runs.sh fetch`."""


def _beyond_aime(limit: int) -> Benchmark:
    """BeyondAIME: 100 problems whose answers are whole numbers, one sample each."""
    import pyarrow.parquet

    rows = pyarrow.parquet.read_table(BEYOND_AIME).to_pylist()[:limit]
    problems = [
        Problem(
            str(i),
            f"{row['problem']}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}.",
            str(row["answer"]),
        )
        for i, row in enumerate(rows)
    ]
    return Benchmark(problems, True, 81920, extract_boxed, same_formula)


def _gpqa(limit: int) -> Benchmark:
    """GPQA Diamond: 198 science questions with four choices, one sample each. The order of the choices is always the same."""
    with open(GPQA, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))[:limit]
    problems = []
    for i, row in enumerate(rows):
        right = row["Correct Answer"].strip()
        choices = [right, *(row[f"Incorrect Answer {n}"].strip() for n in (1, 2, 3))]
        order = random.Random(i).sample(range(4), 4)
        options = "\n".join(f"{letter}. {choices[n]}" for letter, n in zip("ABCD", order))
        prompt = (
            f"{row['Question'].strip()}\n\n{options}\n\n"
            "Please reason step by step, and put the letter of your final answer (A, B, C or D) within \\boxed{}."
        )
        problems.append(Problem(str(i), prompt, "ABCD"[order.index(0)]))
    return Benchmark(problems, True, 81920, _extract_boxed_choice, str.__eq__)


def _extract_boxed_choice(reply: str) -> str | None:
    """The letter in the last \\boxed{}, also as \\text{B}, (B) or "B. 5 m"."""
    found = re.match(r"(?:\\(?:text|textbf|mathrm|mathbf)\{)?\s*\(?([ABCD])(?![A-Za-z0-9])", extract_boxed(reply) or "")
    return found.group(1) if found else None


def _livecodebench(limit: int) -> Benchmark:
    """The 131 problems of the ReBasis paper, one sample each. The reference answer is the problem's id."""
    livecodebench.check_sandbox()
    rows = list(livecodebench.problems().values())[:limit]
    problems = [Problem(row["question_id"], livecodebench.prompt(row), row["question_id"]) for row in rows]
    return Benchmark(problems, True, 81920, livecodebench.extract_code, livecodebench.solves, runs_programs=True)


RULER_FOLDER = Path("artifacts/benchmarks/ruler")
RULER_TASKS = {"niah_multikey_3": 128, "vt": 30, "cwe": 120, "fwe": 50}
"""Names of the tasks, and how many tokens an answer may have; both are RULER's."""


def share_found(reply: str, answers: str) -> float:
    """RULER's score: which share of the answers, one per line, the reply contains."""
    answers = answers.lower().split("\n")
    return sum(answer in reply.lower() for answer in answers) / len(answers)


def _ruler(limit: int, task: str, length: str, seed: int) -> Benchmark:
    """A task of RULER (arXiv 2404.06654): facts to find, follow or count in a text of 32k or 64k tokens.

    `scripts/fetch_ruler.sh` makes the questions. As in RULER, the model goes on with an answer that is already begun.
    """
    lines = (RULER_FOLDER / length / f"seed{seed}" / task / "validation.jsonl").read_text().splitlines()[:limit]
    problems = [
        Problem(str(row["index"]), row["input"], "\n".join(row["outputs"]), row["answer_prefix"])
        for row in map(json.loads, lines)
    ]
    return Benchmark(problems, False, RULER_TASKS[task], str.strip, share_found)


BENCHMARKS: dict[str, Callable[[int], Benchmark]] = {
    # 1319 test problems; the reply itself contains the step-by-step solution.
    "gsm8k": lambda limit: _gsm8k(limit, thinking=False),
    # Same problems, with the model's reasoning block switched on (much longer generations).
    "gsm8k-think": lambda limit: _gsm8k(limit, thinking=True),
    # Training problems, to make calibration texts from the answers (`scripts/reasoning_texts.py`). Not for scores.
    "gsm8k-train-think": lambda limit: _gsm8k(limit, thinking=True, split="train"),
    # A seeded sample of the 14k-question test set, answered with one letter (prompt reading only).
    "mmlu": _mmlu,
    # AIME 2022-2024, newest first; long reasoning chains.
    "aime": _aime,
    # 33 competition problems, four samples each; very long reasoning chains.
    "hmmt": lambda limit: _contest(limit, "hmmt_feb_2026"),
    "hmmt25": lambda limit: _contest(limit, "hmmt_feb_2025"),
    # More of the same kind, 30 problems each; November and AIME are easier.
    "hmmt-nov25": lambda limit: _contest(limit, "hmmt_nov_2025"),
    "aime26": lambda limit: _contest(limit, "aime_2026"),
    "beyond-aime": _beyond_aime,
    "gpqa": _gpqa,
    # 131 programming contest problems, graded by running the program; very long reasoning chains.
    "livecodebench": _livecodebench,
    # Long texts, up to 500 questions each; the second set of questions is a second run.
    **{
        f"ruler-{task}-{length}{end}": functools.partial(_ruler, task=task, length=length, seed=seed)
        for task in RULER_TASKS
        for length in ("32k", "64k")
        for seed, end in ((42, ""), (43, "-seed43"))
    },
}


# --- Long chats --------------------------------------------------------------------------------

# fmt: off
_FIRST_NAMES = ["Ada", "Boris", "Carla", "Dmitri", "Elena", "Farid", "Greta", "Hugo",
                "Ines", "Jonas", "Keiko", "Liam", "Mona", "Nils", "Olga", "Pablo"]
_LAST_NAMES = ["Abbott", "Baker", "Castro", "Dubois", "Evans", "Fischer", "Garcia", "Hansen",
               "Ito", "Jensen", "Kumar", "Lopez", "Meyer", "Novak", "Owens", "Park"]
# fmt: on


@dataclass(frozen=True)
class ChatTurn:
    """One user message of a chat, and what a correct reply must contain."""

    kind: str
    """`list` (the opening message), `math` or `recall`."""
    prompt: str
    answer: str
    max_tokens: int

    def grade(self, reply: str) -> bool:
        if self.kind == "math":
            extracted = extract_number(reply)
            return extracted is not None and same_number(extracted, self.answer)
        return self.answer in re.findall(r"\w+", reply)


def memory_chats(count: int, rounds: int, facts: int, seed: int = 0) -> list[list[ChatTurn]]:
    """Chats that need both reasoning and memory over many turns.

    The first message lists `facts` people with a random four-digit locker code each. Every
    following round is a GSM8K problem and then a question about one person's code. No person
    is asked about twice (so `rounds <= facts`), and an answer can only come from the opening
    message, which moves further away with every round.
    """
    rows = cached_split("openai/gsm8k", "main", "test")
    names = [f"{first} {last}" for first in _FIRST_NAMES for last in _LAST_NAMES]
    chats = []
    for index in range(count):
        rng = random.Random(f"{seed}/{index}")
        codes = {name: str(rng.randrange(1000, 10000)) for name in rng.sample(names, facts)}
        listing = "\n".join(f"{name}: {code}" for name, code in codes.items())
        opening = f"Remember these locker codes, I will ask about them later.\n\n{listing}\n\nReply with OK only."
        turns = [ChatTurn("list", opening, "OK", 16)]
        asked = rng.sample(list(codes), rounds)
        for row, name in zip(rng.sample(range(len(rows)), rounds), asked):
            solution = rows[row]["answer"].split("####")[-1].strip()
            turns.append(ChatTurn("math", gsm8k_prompt(rows[row]["question"]), solution, 1536))
            question = f"What is the locker code of {name}? Reply with the code only."
            turns.append(ChatTurn("recall", question, codes[name], 16))
        chats.append(turns)
    return chats
