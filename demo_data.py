"""Generate a small synthetic pronunciation corpus for the standalone demo."""

import argparse
import itertools
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    mapping = {"b": "b", "k": "c", "m": "m", "s": "s", "t": "t", "a": "a"}
    rows = list(itertools.product(mapping, repeat=3))
    random.Random(42).shuffle(rows)
    for filename, samples in (
        ("train.tsv", rows[:156]), ("valid.tsv", rows[156:186]), ("test.tsv", rows[186:])
    ):
        text = "".join(
            f"{' '.join(tokens)}\t{''.join(mapping[token] for token in tokens)}\n"
            for tokens in samples
        )
        (args.output / filename).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
