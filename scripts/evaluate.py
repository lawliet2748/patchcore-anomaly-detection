#!/usr/bin/env python
"""Evaluate a fitted PatchCore memory bank on the test split: AUROC, ROC curve, example heatmaps.
Usage: python scripts/evaluate.py --config configs/transistor.yaml
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.dataset import get_dataloaders
from src.data.transforms import get_transforms
from src.engine.patchcore import compute_patchcore_scores
from src.models.patchcore import PatchCoreExtractor
from src.utils.metrics import best_threshold, compute_auroc, compute_roc_curve
from src.utils.visualization import plot_anomaly_examples, plot_roc_curve


def pick_examples(results: dict, per_defect_type: int = 1) -> list[dict]:
    """One example per defect type (plus one 'good') so the figure covers every
    failure mode rather than n random images that might all be the same type."""
    seen = {}
    examples = []
    for i, defect_type in enumerate(results["defect_types"]):
        if seen.get(defect_type, 0) >= per_defect_type:
            continue
        seen[defect_type] = seen.get(defect_type, 0) + 1
        examples.append(
            {
                "image": results["images"][i],
                "error_map": results["error_maps"][i],
                "label": int(results["labels"][i]),
                "defect_type": defect_type,
            }
        )
    return examples


def main(config_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_cfg = cfg["output"]
    run_name = out_cfg["run_name"]
    memory_bank_path = Path(out_cfg["checkpoint_dir"]) / f"{run_name}_memory_bank.npy"
    figures_dir = Path(out_cfg["figures_dir"])
    figures_dir.mkdir(parents=True, exist_ok=True)

    extractor = PatchCoreExtractor(layers=tuple(cfg["model"]["layers"])).to(device)
    memory_bank = np.load(memory_bank_path)

    transform = get_transforms(cfg["data"]["image_size"])
    loaders = get_dataloaders(cfg, transform=transform)
    results = compute_patchcore_scores(extractor, memory_bank, loaders["test"], device)

    auroc = compute_auroc(results["labels"], results["scores"])
    fpr, tpr, _ = compute_roc_curve(results["labels"], results["scores"])
    threshold = best_threshold(results["labels"], results["scores"])
    print(f"AUROC: {auroc:.4f} | threshold (Youden's J): {threshold:.6f}")

    plot_roc_curve(fpr, tpr, auroc, figures_dir / f"{run_name}_roc_curve.png")
    plot_anomaly_examples(pick_examples(results), figures_dir / f"{run_name}_examples.png")

    # threshold is picked from the test set itself, so it's a demo operating
    # point, not a validated production cutoff -- infer.py just reuses it.
    with open(figures_dir / f"{run_name}_metrics.json", "w") as f:
        json.dump({"auroc": auroc, "threshold": threshold}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
