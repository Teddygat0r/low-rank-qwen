"""State or text? Read the files of `scripts/continue_answers.py`, two servers finishing the same half-written answers.

    python scripts/continue_report.py dense=OUT1.json,OUT2.json r8=OUT3.json,OUT4.json

Prints how many of the answers begun by each model each server ends right, and four differences, each averaged over the
problems, +- 2 sd of drawing other answers: another server for the same texts, another text for the same server.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) != 3 or "=" not in sys.argv[1]:
        sys.exit(__doc__)
    right, own = defaultdict(lambda: defaultdict(dict)), defaultdict(list)
    for server, files in (setup.split("=", 1) for setup in sys.argv[1:]):
        for file in files.split(","):
            for x in json.loads(Path(file).read_text()):
                # The same id stands for several answers (one per run); the text tells them apart.
                right[server, x["from"]][x["id"].split("/")[0]][hash((x["id"], x["prefix"]))] = x["correct"]
                own[x["from"], server].append(x["correct_before"])
    servers, texts = (list(dict.fromkeys(key[i] for key in right)) for i in (0, 1))
    for server in servers:
        for text in texts:
            cell = right[server, text]
            total = [y for problem in cell.values() for y in problem.values()]
            print(f"{server:8s} finishes text by {text:8s} {sum(total):3d} of {len(total)} right (that model itself: {sum(own[text, server])})")
    rng = np.random.default_rng(0)

    def difference(name: str, one: tuple, other: tuple, paired: bool):
        a, b, means = right[one], right[other], []
        problems = sorted(set(a) & set(b))
        for draw in range(2001):
            gaps = []
            for problem in problems:
                x, y = list(a[problem]), list(b[problem])
                if paired:
                    x = y = [key for key in x if key in b[problem]]
                if draw:
                    x = [x[i] for i in rng.integers(len(x), size=len(x))]
                    y = x if paired else [y[i] for i in rng.integers(len(y), size=len(y))]
                gaps.append(np.mean([a[problem][k] for k in x]) - np.mean([b[problem][k] for k in y]))
            means.append(100 * np.mean(gaps))
        print(f"{name:52s} {means[0]:+.0f} ± {2 * np.std(means[1:]):.0f} points, {len(problems)} problems")

    for text in texts:
        difference(f"server {servers[1]} - {servers[0]}, text by {text}", (servers[1], text), (servers[0], text), True)
    for server in servers:
        difference(f"text by {texts[1]} - {texts[0]}, server {server}", (server, texts[1]), (server, texts[0]), False)


if __name__ == "__main__":
    main()
