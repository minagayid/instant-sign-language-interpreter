from __future__ import annotations

import argparse
from pathlib import Path
from signlang.labels import ASL_ALPHABET


def main() -> None:
    parser = argparse.ArgumentParser(description='Create an empty A-Z ImageFolder scaffold for a licensed ASL alphabet dataset.')
    parser.add_argument('--output', default='data/asl-alphabet')
    args = parser.parse_args(); root = Path(args.output)
    for label in ASL_ALPHABET: (root / label).mkdir(parents=True, exist_ok=True)
    print(f'Created {len(ASL_ALPHABET)} alphabet class folders under {root}. Add licensed images, then train with scripts/train.py.')


if __name__ == '__main__': main()
