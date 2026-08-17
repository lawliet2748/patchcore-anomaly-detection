#!/usr/bin/env python
"""Checks that data/transistor is laid out correctly. MVTec AD requires
accepting a license via their web form, so this can't fetch the data itself --
it just verifies the manual download landed in the right place.
"""
import sys
from pathlib import Path

DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "transistor"

INSTRUCTIONS = """
MVTec AD dataset not found at data/transistor/

To set it up:
  1. Go to https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
  2. Register (free) and accept the license terms
  3. Download transistor.tar.xz (or the full dataset)
  4. Extract it so you have data/transistor/{train,test,ground_truth}/

See data/README.md for the full expected layout.
"""


def main() -> None:
    required = [DATA_ROOT / "train" / "good", DATA_ROOT / "test"]
    if all(p.is_dir() for p in required):
        n_train = len(list((DATA_ROOT / "train" / "good").glob("*.png")))
        print(f"data/transistor looks good ({n_train} training images found).")
        return

    print(INSTRUCTIONS)
    sys.exit(1)


if __name__ == "__main__":
    main()
