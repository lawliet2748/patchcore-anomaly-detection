"""Uses weights=None (random-init backbone, no download) since these tests
check plumbing/shapes, not real feature quality -- same "no network dependency
in CI" spirit as test_dataset.py's synthetic images."""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.data.dataset import MVTecDataset
from src.data.transforms import get_transforms
from src.engine.patchcore import build_memory_bank, compute_patchcore_scores
from src.models.patchcore import PatchCoreExtractor, greedy_coreset_subsample


def _make_fake_category(tmp_path, n_train=3, n_test_good=2, n_test_defect=2):
    root = tmp_path / "fake_category"
    for split_dir, n in [("train/good", n_train), ("test/good", n_test_good), ("test/scratch", n_test_defect)]:
        d = root / split_dir
        d.mkdir(parents=True)
        for i in range(n):
            arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"{i:03d}.png")
    return root


def test_extractor_output_shape():
    model = PatchCoreExtractor(layers=("layer2", "layer3"), weights=None)
    x = torch.rand(2, 3, 64, 64)
    feats = model(x)
    # layer2 stride 8 -> 64/8 = 8x8; layer2 out_channels=512, layer3 out_channels=1024
    assert feats.shape == (2, 512 + 1024, 8, 8)


def test_greedy_coreset_subsample_reduces_and_preserves_rows():
    torch.manual_seed(0)
    features = torch.rand(200, 32)
    coreset = greedy_coreset_subsample(features, ratio=0.1, seed=0)
    assert coreset.shape == (20, 32)
    # every selected row must be one of the original feature vectors
    for row in coreset:
        assert torch.any(torch.all(features == row, dim=1))


def test_greedy_coreset_subsample_min_one_point():
    features = torch.rand(5, 8)
    coreset = greedy_coreset_subsample(features, ratio=0.01, seed=0)
    assert coreset.shape[0] == 1


def test_memory_bank_and_scoring_pipeline(tmp_path):
    root = _make_fake_category(tmp_path, n_train=3, n_test_good=2, n_test_defect=2)
    transform = get_transforms(image_size=64)
    device = torch.device("cpu")
    extractor = PatchCoreExtractor(layers=("layer2",), weights=None).to(device)

    train_set = MVTecDataset(str(root), split="train", transform=transform)
    train_loader = DataLoader(train_set, batch_size=2, shuffle=False)
    memory_bank = build_memory_bank(extractor, train_loader, device, coreset_ratio=0.5, seed=0)
    assert memory_bank.ndim == 2
    assert memory_bank.shape[0] >= 1

    test_set = MVTecDataset(str(root), split="test", transform=transform)
    test_loader = DataLoader(test_set, batch_size=2, shuffle=False)
    results = compute_patchcore_scores(extractor, memory_bank, test_loader, device)

    n_test = len(test_set)
    assert results["scores"].shape == (n_test,)
    assert results["labels"].shape == (n_test,)
    assert set(results["labels"].tolist()) == {0, 1}
    assert results["error_maps"].shape == (n_test, 64, 64)
    assert results["images"].shape == (n_test, 64, 64, 3)
    # denormalized images should be back in [0, 1]
    assert results["images"].min() >= 0.0 and results["images"].max() <= 1.0
