#!/usr/bin/env python
"""Run PatchCore anomaly detection on a single image and save an original|heatmap figure.
Usage: python scripts/infer.py --config configs/transistor.yaml --image path/to/image.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.transforms import denormalize_imagenet, get_transforms
from src.models.patchcore import PatchCoreExtractor
from src.utils.visualization import plot_anomaly_examples


def main(config_path: str, image_path: str) -> None:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_cfg = cfg["output"]
    run_name = out_cfg["run_name"]
    memory_bank_path = Path(out_cfg["checkpoint_dir"]) / f"{run_name}_memory_bank.npy"
    metrics_path = Path(out_cfg["figures_dir"]) / f"{run_name}_metrics.json"

    with open(metrics_path) as f:
        threshold = json.load(f)["threshold"]

    extractor = PatchCoreExtractor(layers=tuple(cfg["model"]["layers"])).to(device)
    knn = NearestNeighbors(n_neighbors=1).fit(np.load(memory_bank_path))

    transform = get_transforms(cfg["data"]["image_size"])
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        feats = extractor(tensor)  # (1, C, H, W)
        _, c, h, w = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(h * w, c).cpu().numpy()

    distances, _ = knn.kneighbors(patches)
    patch_map = distances.reshape(1, h, w)
    error_map = torch.nn.functional.interpolate(
        torch.from_numpy(patch_map).unsqueeze(1), size=tensor.shape[-2:], mode="bilinear", align_corners=False
    ).squeeze().numpy()

    score = float(patch_map.max())
    is_anomaly = score > threshold

    verdict = "ANOMALY" if is_anomaly else "NORMAL"
    print(f"{Path(image_path).name}: {verdict}  (score={score:.6f}, threshold={threshold:.6f})")

    save_path = Path("outputs/figures") / f"infer_{Path(image_path).stem}.png"
    save_path.parent.mkdir(parents=True, exist_ok=True)
    example = {
        "image": denormalize_imagenet(tensor).squeeze(0).permute(1, 2, 0).cpu().numpy(),
        "error_map": error_map,
        "label": int(is_anomaly),
        "defect_type": verdict,
    }
    plot_anomaly_examples([example], save_path)
    print(f"saved visualization to {save_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    main(args.config, args.image)
