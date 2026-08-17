import cv2
import matplotlib.pyplot as plt
import numpy as np


def plot_roc_curve(fpr: np.ndarray, tpr: np.ndarray, auroc: float, save_path: str) -> None:
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"AUROC = {auroc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def error_map_overlay(image: np.ndarray, error_map: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """image: HxWx3 float [0,1]. error_map: HxW float, any scale (normalized here).

    Returns an RGB uint8 image with the error map as a JET heatmap overlay --
    the standard way to make "where the model is confused" legible at a glance.
    """
    normed = (error_map - error_map.min()) / (error_map.max() - error_map.min() + 1e-8)
    heatmap = cv2.applyColorMap((normed * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    image_uint8 = (image * 255).astype(np.uint8)
    overlay = cv2.addWeighted(image_uint8, 1 - alpha, heatmap, alpha, 0)
    return overlay


def plot_anomaly_examples(examples: list[dict], save_path: str) -> None:
    """examples: list of {"image": HxWx3, "error_map": HxW, "label": int, "defect_type": str}.

    Renders a grid of original | heatmap overlay pairs, one row per example.
    """
    n = len(examples)
    _, axes = plt.subplots(n, 2, figsize=(6, 3 * n))
    if n == 1:
        axes = axes[None, :]

    for i, ex in enumerate(examples):
        axes[i, 0].imshow(ex["image"])
        axes[i, 0].set_title(f"{ex['defect_type']} (label={ex['label']})")
        axes[i, 0].axis("off")

        overlay = error_map_overlay(ex["image"], ex["error_map"])
        axes[i, 1].imshow(overlay)
        axes[i, 1].set_title("anomaly score (NN-distance)")
        axes[i, 1].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
