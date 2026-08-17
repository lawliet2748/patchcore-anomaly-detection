# Dataset Setup

This project uses [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), specifically the **`transistor`** category. MVTec AD is released for research/non-commercial use and requires accepting their license via the download page, so it can't be fetched with an anonymous script — download it manually:

1. Go to https://www.mvtec.com/company/research/datasets/mvtec-ad/downloads
2. Register (free) and accept the license terms
3. Download either the full dataset or just `transistor.tar.xz`
4. Extract it here so the layout looks like:

```
data/
└── transistor/
    ├── train/
    │   └── good/                  # normal images only -- PatchCore's memory bank is built from these
    ├── test/
    │   ├── good/
    │   ├── bent_lead/
    │   ├── cut_lead/
    │   ├── damaged_case/
    │   └── misplaced/
    └── ground_truth/
        ├── bent_lead/
        ├── cut_lead/
        ├── damaged_case/
        └── misplaced/             # pixel-level defect masks (not used by this project yet)
```

`scripts/download_data.py` checks for this layout and prints the steps above if it's missing — it's a guard/reminder, not an actual downloader, since the license click-through can't be scripted.

## Why train/test isn't a random split

MVTec AD ships pre-split: `train/good` is normal-only (this is the only data PatchCore's memory bank ever sees), and `test/` mixes normal and every defect type. That's the anomaly-detection setup this project reproduces — the model never sees a defective image before evaluation, and detection quality is judged entirely on how well the nearest-neighbor patch distance separates `test/good` from the defect subfolders.
