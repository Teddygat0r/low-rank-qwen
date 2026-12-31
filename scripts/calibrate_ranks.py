"""The calibration of `lowrank_qwen.calibrate` in parts, side by side on several GPUs, keeping the numbers of every text.

    for part in 0 1 2 3; do
        sbatch --time=00:12:00 slurm/python.sbatch scripts/calibrate_ranks.py --part $part/4
    done
    python scripts/calibrate_ranks.py --merge  # when all have ended; needs no GPU

Also works for Qwen4-35B-A3B, which that module refuses.

Writes `artifacts/ranks/<model>.pt` like that module, plus `per_text`. The shipped ranks were measured with an earlier
version, which took the ordinary mean over the texts for `output`.
"""

import argparse
from pathlib import Path

import torch

from lowrank_qwen import uneven
from lowrank_qwen.calibrate import REASONING, average, costs_of, default_texts, save_memory
from lowrank_qwen.hf_reference import load_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--texts", type=int, default=12, help="of each kind: long chats and worked math problems")
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--every", type=int, default=64)
    parser.add_argument(
        "--answers", type=Path, default=REASONING, help="worked math answers (scripts/reasoning_texts.py)"
    )
    parser.add_argument(
        "--out", type=Path, help="default: artifacts/ranks/<model>.pt, which servers then use by themselves"
    )
    parser.add_argument("--part", default="0/1", help="K/N: only every N-th text, starting with text K")
    parser.add_argument("--merge", action="store_true", help="average the texts that all parts have measured")
    args = parser.parse_args()

    path = args.out or uneven.calibrated_file(args.model)
    if args.merge:
        merge(path)
        return
    torch.manual_seed(0)
    model, tokenizer = load_model(args.model)
    model.requires_grad_(False)
    save_memory(model)
    texts = default_texts(tokenizer, 2 * args.texts, args.length, answers=args.answers)
    part, parts = map(int, args.part.split("/"))
    path.with_suffix("").mkdir(parents=True, exist_ok=True)
    for n in range(part, len(texts), parts):
        result = costs_of(model, texts[n].cuda(), args.every)
        result = {k: v.flatten(0, 1).cpu() if isinstance(v, torch.Tensor) else v for k, v in result.items()}
        torch.save(result, path.with_suffix("") / f"text-{n:02d}.pt")
        cost = result["output"] / result["count"]
        print(
            f"text {n}: predicted KL at rank 16 everywhere {cost[:, 16].sum():.4f}, rank 8 {cost[:, 8].sum():.4f}",
            flush=True,
        )


def merge(path: Path) -> None:
    texts = [torch.load(f) for f in sorted(path.with_suffix("").glob("text-*.pt"))]
    total = {k: torch.stack([torch.as_tensor(x[k]) for x in texts]) for k in texts[0]}  # [texts, ...]
    costs = average(texts)
    torch.save({"costs": costs, "per_text": total}, path)
    print(f"wrote {path}: {len(texts)} texts, {total['count'].sum()} positions")
    if path == uneven.calibrated_file(path.stem) and (uneven.SHIPPED / path.name).is_file():
        print("In this folder, lowrank_qwen.serve now takes it, not the package's tested ranks. Delete it to go back.")


if __name__ == "__main__":
    main()
