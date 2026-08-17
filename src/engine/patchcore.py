import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from src.data.transforms import denormalize_imagenet
from src.models.patchcore import greedy_coreset_subsample


@torch.no_grad()
def build_memory_bank(extractor, loader, device, coreset_ratio: float, seed: int) -> np.ndarray:
    """Extracts patch features from every image in loader (train/good) and
    reduces them to a coreset memory bank -- PatchCore's equivalent of
    "training," even though nothing here has gradients: the backbone is frozen,
    and the only choice being made is which patches are worth remembering."""
    all_patches = []
    for batch_images, _labels, _defects in loader:
        batch_images = batch_images.to(device)
        feats = extractor(batch_images)  # (B, C, H, W)
        b, c, h, w = feats.shape
        all_patches.append(feats.permute(0, 2, 3, 1).reshape(b * h * w, c))

    patches = torch.cat(all_patches, dim=0)
    memory_bank = greedy_coreset_subsample(patches, ratio=coreset_ratio, seed=seed)
    return memory_bank.cpu().numpy()


def _upsample_patch_map(patch_map: np.ndarray, image_size: int) -> np.ndarray:
    """Upsamples a (B, H, W) patch-level distance map to (B, image_size, image_size)
    pixels, so it overlays on the original image at full resolution."""
    tensor = torch.from_numpy(patch_map).unsqueeze(1)  # (B, 1, H, W)
    upsampled = torch.nn.functional.interpolate(
        tensor, size=(image_size, image_size), mode="bilinear", align_corners=False
    )
    return upsampled.squeeze(1).numpy()


@torch.no_grad()
def compute_patchcore_scores(extractor, memory_bank: np.ndarray, loader, device) -> dict:
    """Runs the model over a loader and collects everything evaluate/visualize
    need: per-image anomaly scores, pixel-level anomaly maps, and the original
    images -- kept together since a demo grid needs all three.

    Per-patch anomaly score = distance to its nearest memory-bank neighbor.
    Image-level score = the single most anomalous patch (max, not mean): a
    localized defect like a bent lead shows up as a handful of badly-matched
    patches surrounded by normal ones, and averaging would dilute exactly the
    signal we want.
    """
    knn = NearestNeighbors(n_neighbors=1).fit(memory_bank)

    scores, labels, defect_types, error_maps, images = [], [], [], [], []
    for batch_images, batch_labels, batch_defects in loader:
        batch_images = batch_images.to(device)
        feats = extractor(batch_images)  # (B, C, H, W)
        b, c, h, w = feats.shape
        patches = feats.permute(0, 2, 3, 1).reshape(b * h * w, c).cpu().numpy()

        distances, _ = knn.kneighbors(patches)  # (B*H*W, 1)
        patch_map = distances.reshape(b, h, w)

        image_size = batch_images.shape[-1]
        upsampled = _upsample_patch_map(patch_map, image_size)

        scores.append(patch_map.reshape(b, -1).max(axis=1))
        labels.append(batch_labels.numpy())
        defect_types.extend(batch_defects)
        error_maps.append(upsampled)
        images.append(denormalize_imagenet(batch_images).permute(0, 2, 3, 1).cpu().numpy())

    return {
        "scores": np.concatenate(scores),
        "labels": np.concatenate(labels),
        "defect_types": defect_types,
        "error_maps": np.concatenate(error_maps),
        "images": np.concatenate(images),
    }
