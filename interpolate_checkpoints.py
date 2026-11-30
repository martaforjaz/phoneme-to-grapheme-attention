"""Interpolate two compatible PyTorch checkpoints for evaluation."""
import argparse
from pathlib import Path

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("fine_tuned", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fraction", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 <= args.fraction <= 1:
        parser.error("fraction must be between 0 and 1")
    if args.output.resolve() in (args.original.resolve(), args.fine_tuned.resolve()):
        parser.error("output must differ from both inputs")
    original = torch.load(args.original, map_location="cpu", weights_only=True)
    fine_tuned = torch.load(args.fine_tuned, map_location="cpu", weights_only=True)
    if original.keys() != fine_tuned.keys():
        parser.error("checkpoint parameter names differ")
    blended = {}
    for name, value in original.items():
        other = fine_tuned[name]
        if value.shape != other.shape or value.dtype != other.dtype:
            parser.error(f"incompatible parameter {name}")
        if value.is_floating_point():
            blended[name] = torch.lerp(value, other, args.fraction)
        elif torch.equal(value, other):
            blended[name] = value
        else:
            parser.error(f"non-floating parameter {name} differs")
    torch.save(blended, args.output)


if __name__ == "__main__":
    main()
