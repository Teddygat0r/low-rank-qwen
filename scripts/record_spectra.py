"""Send calibration prompts to a server started as `record-spectra`, which records its dense states.

    sbatch -p background --time=00:15:00 slurm/spectra.sbatch Qwen/Qwen3.5-27B

128 texts of 2,048 tokens, the amount FastRebase calibrates with (it uses WikiText-2; ours are
half Wikipedia, half chats).
"""

import argparse
import json
import urllib.request

from transformers import AutoTokenizer

from lowrank_qwen.data import text_sequences


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--count", type=int, default=128)
    parser.add_argument("--length", type=int, default=2048)
    args = parser.parse_args()

    tokens = text_sequences(AutoTokenizer.from_pretrained(args.model), "wiki+chat", args.count, args.length, seed=0)
    for sequence in tokens.tolist():  # one at a time: the recorder needs whole prompts
        body = {"input_ids": sequence, "sampling_params": {"temperature": 0, "max_new_tokens": 1}}
        request = urllib.request.Request(
            f"http://127.0.0.1:{args.port}/generate", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request) as response:
            assert json.load(response)["meta_info"]["prompt_tokens"] == args.length


if __name__ == "__main__":
    main()
