"""Unit tests using synthetic images, so CI doesn't depend on the real
(license-gated) MVTec AD download."""
import numpy as np
from PIL import Image

from src.data.dataset import MVTecDataset
from src.data.transforms import get_transforms


def _make_fake_category(tmp_path, n_train=3, n_test_good=2, n_test_defect=2):
    root = tmp_path / "fake_category"
    for split_dir, n in [("train/good", n_train), ("test/good", n_test_good), ("test/scratch", n_test_defect)]:
        d = root / split_dir
        d.mkdir(parents=True)
        for i in range(n):
            arr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(arr).save(d / f"{i:03d}.png")
    return root


def test_train_split_is_normal_only(tmp_path):
    root = _make_fake_category(tmp_path)
    ds = MVTecDataset(str(root), split="train", transform=get_transforms(64))
    assert len(ds) == 3
    assert all(label == 0 for _, label, _ in ds.samples)


def test_test_split_has_both_labels(tmp_path):
    root = _make_fake_category(tmp_path)
    ds = MVTecDataset(str(root), split="test", transform=get_transforms(64))
    labels = {label for _, label, _ in ds.samples}
    assert labels == {0, 1}
    assert len(ds) == 4


def test_missing_data_raises(tmp_path):
    try:
        MVTecDataset(str(tmp_path / "does_not_exist"), split="train")
        assert False, "expected FileNotFoundError"
    except FileNotFoundError:
        pass
