from pathlib import Path

from torch.utils.data import DataLoader, Dataset

try:
    from PIL import Image
except ImportError as e:
    raise ImportError("Pillow is required: pip install pillow") from e


class MVTecDataset(Dataset):
    """Single-category MVTec AD dataset.

    split="train": train/good only -- every patch PatchCore's memory bank is
    built from.
    split="test": every subfolder under test/, labeled 0 (good) / 1 (anomaly)
    for image-level AUROC evaluation.
    """

    def __init__(self, root: str, split: str, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.samples: list[tuple[Path, int, str]] = []

        if split == "train":
            good_dir = self.root / "train" / "good"
            self.samples = [(p, 0, "good") for p in sorted(good_dir.glob("*.png"))]
        elif split == "test":
            test_dir = self.root / "test"
            for defect_dir in sorted(test_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue
                label = 0 if defect_dir.name == "good" else 1
                self.samples.extend(
                    (p, label, defect_dir.name) for p in sorted(defect_dir.glob("*.png"))
                )
        else:
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")

        if not self.samples:
            raise FileNotFoundError(
                f"No images found under {self.root}/{split} -- see data/README.md for download steps"
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label, defect_type = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label, defect_type


def get_dataloaders(cfg: dict, transform) -> dict[str, DataLoader]:
    """Build train/test loaders from a config dict (see configs/*.yaml).

    No val split: PatchCore has no gradient-descent training loop to early-stop,
    so every train/good image goes straight into the memory bank.
    """
    data_cfg = cfg["data"]
    loader_kwargs = {"batch_size": data_cfg["batch_size"], "num_workers": data_cfg["num_workers"]}

    train_set = MVTecDataset(data_cfg["root"], split="train", transform=transform)
    test_set = MVTecDataset(data_cfg["root"], split="test", transform=transform)

    return {
        "train": DataLoader(train_set, shuffle=False, **loader_kwargs),
        "test": DataLoader(test_set, shuffle=False, **loader_kwargs),
    }
