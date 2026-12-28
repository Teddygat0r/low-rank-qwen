"""The first layers of a large model as a checkpoint of its own, to try the server on one GPU.

    python scripts/cut_model.py moonshotai/Kimi-K3 --layers 5 --experts 64 --out cut/Kimi-K3

For Kimi and GLM (`lowrank_qwen.layerwise.KDA_MODELS`). Reads only the files that hold these layers. The weights are the
real ones, as they are stored; the answers are nonsense, because the head reads what comes out after a few layers. Pictures and the
layers for speculative decoding are left out. `--experts` also keeps only the first experts of every layer: SGLang unpacks the 4-bit
experts of K3 to 16 bits on an H200, 55 GiB per layer.
"""

import argparse
import json
import re
import shutil
from pathlib import Path

from safetensors.torch import save_file

from lowrank_qwen import layerwise


def cut_config(config: dict, layers: int, experts: int | None = None) -> dict:
    config = json.loads(json.dumps(config))
    text = config.get("text_config") or config
    whole = text["num_hidden_layers"]
    text["num_hidden_layers"] = layers
    if "num_nextn_predict_layers" in text:
        text["num_nextn_predict_layers"] = 0
    if experts:
        text["num_experts" if "num_experts" in text else "n_routed_experts"] = experts
    for name, value in text.items():
        if isinstance(value, list) and len(value) >= whole:  # something per layer
            text[name] = value[:layers]
    first = 1 if config["model_type"] in layerwise.KIMI else 0  # Kimi counts its layers from 1
    for kind in ("kda_layers", "full_attn_layers"):
        text["linear_attn_config"][kind] = [i for i in text["linear_attn_config"][kind] if i - first < layers]
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="folder or Hugging Face name")
    parser.add_argument("--layers", type=int, required=True)
    parser.add_argument("--experts", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    source = layerwise.Checkpoint(args.model, "cpu")
    inside = re.compile(re.escape(source.prefix) + r"layers\.(\d+)\.")

    def wanted(name: str) -> bool:
        layer, expert = inside.match(name), re.search(r"\.experts\.(\d+)\.", name)
        if args.experts and expert and int(expert[1]) >= args.experts:
            return False
        return int(layer[1]) < args.layers if layer else name == "lm_head.weight" or name.startswith(source.head_prefix)

    args.out.mkdir(parents=True)
    index = {}
    for number, (file, names) in enumerate(source.by_file(wanted).items()):
        with source.open(file) as tensors:
            target, kept = f"model-{number:05d}.safetensors", {name: tensors.get_tensor(name) for name in names}
        for name in names if args.experts else ():
            if name.endswith((".gate.weight", ".gate.e_score_correction_bias")):
                kept[name] = kept[name][: args.experts].clone()
        save_file(kept, args.out / target, {"format": "pt"})
        index |= dict.fromkeys(names, target)
        print(f"{file}: {len(names)} tensors", flush=True)
    (args.out / layerwise.INDEX).write_text(json.dumps({"metadata": {}, "weight_map": index}))
    (args.out / "config.json").write_text(
        json.dumps(cut_config(layerwise.read_config(args.model), args.layers, args.experts), indent=1)
    )
    if Path(args.model).is_dir():
        for path in Path(args.model).iterdir():
            if path.is_file() and path.suffix != ".safetensors" and not (args.out / path.name).exists():
                shutil.copy(path, args.out)


if __name__ == "__main__":
    main()
