#!/usr/bin/env python
"""Build a PatchCore memory bank from train/good images and save it to disk.
Usage: python scripts/fit.py --config configs/transistor.yaml
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import get_dataloaders
from src.data.transforms import get_transforms
from src.engine.patchcore import build_memory_bank
from src.models.patchcore import PatchCoreExtractor


def main(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_cfg = cfg["output"]
    checkpoint_dir = Path(out_cfg["checkpoint_dir"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    extractor = PatchCoreExtractor(layers=tuple(cfg["model"]["layers"])).to(device)
    transform = get_transforms(cfg["data"]["image_size"])
    loaders = get_dataloaders(cfg, transform=transform)

    print(f"train: {len(loaders['train'].dataset)} images -> extracting patch features")
    memory_bank = build_memory_bank(
        extractor, loaders["train"], device,
        coreset_ratio=cfg["model"]["coreset_ratio"], seed=cfg["train"]["seed"],
    )

    save_path = checkpoint_dir / f"{out_cfg['run_name']}_memory_bank.npy"
    np.save(save_path, memory_bank)
    print(f"memory bank: {memory_bank.shape[0]} patches x {memory_bank.shape[1]} dims -> {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
