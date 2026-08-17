import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def compute_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Image-level AUROC. scores = per-image anomaly score (max patch NN-distance)."""
    return roc_auc_score(labels, scores)


def compute_roc_curve(labels: np.ndarray, scores: np.ndarray):
    return roc_curve(labels, scores)  # fpr, tpr, thresholds


def best_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold maximizing Youden's J (tpr - fpr) -- a reasonable operating point
    for a demo/inference script, not a claim about the "correct" production threshold."""
    fpr, tpr, thresholds = compute_roc_curve(labels, scores)
    return float(thresholds[np.argmax(tpr - fpr)])
