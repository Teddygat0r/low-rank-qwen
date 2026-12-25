"""Where do HMMT answers of a compressed model fall behind dense, and does the drift predict it?

    python scripts/hmmt_answers.py dense=A.json,B.json w8=C.json,D.json [--kl w8=0.0098 ...]

Every NAME=FILES is one setup, FILES are results of `scripts/bench.py` for the same model. The first one is dense. Prints

* the score against dense, with the noise of drawing other answers to the same problems, and the wider interval that also
  draws other problems;
* the same if every answer had been stopped after 16k, 24k, ... tokens: where the gap opens;
* with `--kl`, a straight line through "points lost against drift", weighted by the noise of each setup.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LENGTHS = np.array([16, 24, 32, 40, 48, 64, 80]) * 1024


def read(files: str) -> list[np.ndarray]:
    """For each problem: its answers, as rows of (correct, tokens)."""
    answers = defaultdict(list)
    for file in files.split(","):
        for answer in json.loads(Path(file).read_text())["problems"]:
            answers[int(answer["id"].split("/")[0])].append((answer["correct"], answer["completion_tokens"]))
    return [np.array(answers[problem], float) for problem in sorted(answers)]


def solved(problems: list[np.ndarray]) -> np.ndarray:
    """[problems, lengths + 1]: share of answers that are right within each length, and with no limit."""
    limits = np.append(LENGTHS, np.inf)
    return np.stack([(x[:, :1] * (x[:, 1:] <= limits)).mean(0) for x in problems])


def redraw(problems: list[np.ndarray], rng) -> list[np.ndarray]:
    return [x[rng.integers(len(x), size=len(x))] for x in problems]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("setups", nargs="+", metavar="NAME=FILES")
    parser.add_argument("--kl", nargs="*", default=[], metavar="NAME=KL")
    parser.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    setups = {name: read(files) for name, files in (setup.split("=", 1) for setup in args.setups)}
    dense = next(iter(setups))
    base = solved(setups[dense])
    redrawn = np.stack([solved(redraw(setups[dense], rng)) for _ in range(args.draws)])
    gaps, noise = {}, {}
    print("points against", dense, "within", " ".join(f"{x // 1024}k" for x in LENGTHS), "| all, +- 2 sd of drawing answers")
    for name, problems in setups.items():
        if name == dense:
            continue
        assert len(problems) == len(base), f"{name} has other problems than {dense}"
        gap = solved(problems) - base
        other = np.stack([solved(redraw(problems, rng)) for _ in range(args.draws)])
        sd = 100 * (other - redrawn).mean(1).std(0)
        chosen = rng.integers(len(base), size=(args.draws, len(base)))
        everything = 100 * np.stack([(o - d)[c, -1].mean() for o, d, c in zip(other, redrawn, chosen)])
        low, high = np.quantile(everything, [0.025, 0.975])
        gaps[name], noise[name] = 100 * gap[:, -1].mean(), 100 * other[..., -1].mean(1).std()
        curve = " ".join(f"{100 * g:+.1f}±{2 * s:.1f}" for g, s in zip(gap.mean(0), sd))
        print(f"{name:20s} {curve} | with other problems too: {low:+.1f}..{high:+.1f}")
    drift = {name: float(kl) for name, kl in (entry.split("=") for entry in args.kl)}
    if drift:
        # Points = slope * KL + offset. The offset is the luck of the dense runs: zero, give or take their own noise.
        names = list(drift)
        x = np.array([[drift[n], 1] for n in names] + [[0, 1]])
        y = np.array([gaps[n] for n in names] + [0])
        sd = np.array([noise[n] for n in names] + [100 * redrawn[..., -1].mean(1).std()])
        scaled = x / sd[:, None]
        covariance = np.linalg.inv(scaled.T @ scaled)
        slope, offset = covariance @ scaled.T @ (y / sd)
        misfit = (((x @ [slope, offset] - y) / sd) ** 2).sum()
        print(
            f"points per 0.01 KL: {slope / 100:+.1f} ± {2 * covariance[0, 0] ** 0.5 / 100:.1f}, luck of dense {offset:+.1f}, "
            f"squared misfit {misfit:.1f} for {len(names) - 1} degrees of freedom"
        )


if __name__ == "__main__":
    main()
