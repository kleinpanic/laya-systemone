"""Average the weights of Laya checkpoints from one training line. Costs no training.

    python train/blend.py --out BLEND CHECKPOINT[=WEIGHT] CHECKPOINT[=WEIGHT] ...

Choose a blend on calibration rows, never on a benchmark or the exam.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("checkpoints", nargs="+")
    args = parser.parse_args()
    parts = [(Path(name), float(weight or 1)) for name, _, weight in (c.partition("=") for c in args.checkpoints)]
    total = sum(weight for _, weight in parts)
    first = parts[0][0]
    blend = {k: torch.zeros_like(v, dtype=torch.float32) for k, v in load_file(first / "model.safetensors").items()}
    kinds, temperature = {}, [0.0, 0.0, 0.0]
    for path, weight in parts:
        tensors = load_file(path / "model.safetensors")
        assert tensors.keys() == blend.keys(), path
        for name, tensor in tensors.items():
            assert tensor.is_floating_point() and tensor.shape == blend[name].shape, name
            blend[name] += tensor.float() * (weight / total)
            kinds[name] = tensor.dtype
        config = json.loads((path / "rl_agent_config.json").read_text())
        temperature = [t + c * weight / total for t, c in zip(temperature, config["temperature"], strict=True)]
    shutil.copytree(first, args.out, ignore=shutil.ignore_patterns("model.safetensors", "training-receipt.json"))
    with safe_open(first / "model.safetensors", "pt") as source:
        metadata = source.metadata()
    save_file({k: v.to(kinds[k]).contiguous() for k, v in blend.items()}, args.out / "model.safetensors", metadata)
    config = json.loads((first / "rl_agent_config.json").read_text())
    config |= {"temperature": temperature, "blend": {path.name: weight / total for path, weight in parts}}
    (args.out / "rl_agent_config.json").write_text(json.dumps(config, indent=2))
    print(args.out, config["blend"], [round(t, 3) for t in temperature])


if __name__ == "__main__":
    main()
