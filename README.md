# MVTec AD Anomaly Detection: PatchCore

Unsupervised anomaly detection on industrial images (MVTec AD, `transistor` category) using PatchCore — patch-level nearest-neighbor matching against a memory bank of pretrained CNN features — reproduced from scratch as a technique used in semiconductor visual inspection.

![Python](https://img.shields.io/badge/python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)
![CI](https://github.com/lawliet2748/patchcore-anomaly-detection/actions/workflows/ci.yml/badge.svg)

## Table of Contents
- [Motivation](#motivation)
- [Method](#method)
- [Results](#results)
- [Project Structure](#project-structure)
- [Setup](#setup)
- [Reproducing This Project](#reproducing-this-project)
- [Future Work](#future-work)

## Motivation

I work as an RD engineer at a semiconductor company, where part of my job touches final-test inspection — including visual checks around the test socket that a die/package sits in during electrical test. Real production defects there tend to be subtle (fine scratches, slight misalignment, marginal contact wear) — noticeably harder than the defect types in this public dataset. I can't share proprietary data or internal tooling, so this project reproduces the underlying technique end-to-end on a public dataset, [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad), as a from-scratch demonstration of the method rather than a claim that it matches production-grade sensitivity.

The `transistor` category was chosen specifically because it's the closest public analog to component-level inspection: a discrete electronic part imaged from above, with defect types (bent/cut leads, case damage, misplacement) that map onto real inspection failure modes, including the small position/rotation variation between shots that shows up in real inspection setups too.

This project is a follow-up to [`mvtec-anomaly-detection`](https://github.com/lawliet2748/mvtec-anomaly-detection), where I built a from-scratch reconstruction-error autoencoder on the same category and category split. That baseline scored 0.696 AUROC and, per its own analysis, was capped by an assumption that doesn't hold for `transistor`: it compares reconstruction to input pixel-by-pixel, so it's sensitive to the position/rotation variation between shots. PatchCore is the direct answer to that limitation — see [Results](#results) for the head-to-head number.

## Method

**Problem framing:** at "training" time we only have "good" (normal) images — labeled defect data is expensive and, in production, defects are rare and varied. This rules out standard supervised classification and points toward an unsupervised / one-class approach: learn what "normal" looks like, and flag anything that deviates.

**Approach: PatchCore (patch-level feature matching).**
1. Extract locally-aggregated patch features from a frozen, ImageNet-pretrained WideResNet-50 (`layer2`/`layer3` — mid-level features carry local texture/shape detail without the ImageNet-class bias of deeper layers) for every `train/good` image.
2. Reduce that pool of patch features to a fixed-size *coreset* memory bank via greedy k-center subsampling: iteratively keep whichever patch feature is farthest (in running min-distance terms) from everything already kept, so the retained subset covers the feature space instead of clustering around whatever's most common. This is PatchCore's only "training" step — the backbone itself is never fine-tuned; what's learned is which patches are worth remembering. A full memory bank would make every nearest-neighbor lookup at inference O(N); the coreset keeps that cost fixed regardless of how many training images are added. The greedy search runs on a random Johnson-Lindenstrauss projection of the features (cheaper `cdist`, since ranking candidates doesn't need exact distances), matching the projection step in the original paper.
3. At inference, score each patch by its distance to the nearest neighbor in the memory bank; the image-level anomaly score is the single most anomalous patch (max, not mean), since a localized defect is exactly a handful of badly-matched patches, and averaging would dilute exactly the signal that matters.

**Why this works better than pixel-wise reconstruction here:** comparing *features* in a pretrained representation, patch-by-patch via nearest-neighbor search, tolerates small position/rotation shifts that a from-scratch autoencoder comparing raw pixels does not — a shifted bent lead still matches the "normal lead" region in feature space even if it's a few pixels off from where a training image had it. That's exactly the gap the [Results](#results) below show.

## Results

| Metric | Value |
|---|---|
| AUROC (image-level) | **0.9996** |
| Model | PatchCore — WideResNet-50 (`layer2`+`layer3`), 1% coreset memory bank |
| Memory bank | 1,669 patches × 1,536 dims (from 213 train/good images) |
| Train images | `transistor/train/good` (normal only) |
| Test images | `transistor/test/*` (good + bent_lead + cut_lead + damaged_case + misplaced), 100 images |

0.9996 is effectively perfect separation: of the 60 × 40 = 2,400 (good, defect) score pairs the AUROC is computed over, exactly one is misordered — one `good` image scores higher than one defective image, everything else separates cleanly. That's a large jump from the reconstruction-error autoencoder's 0.696 on the same split, and matches the [Method](#method) prediction: this category's main difficulty for a pixel-aligned model is small spatial shifts, which patch-level feature matching is largely immune to.

**ROC curve:**

![roc curve](outputs/figures/transistor_patchcore_roc_curve.png)

**Anomaly score heatmaps** (original | nearest-neighbor distance overlay, one example per defect type):

![examples](outputs/figures/transistor_patchcore_examples.png)

The `bent_lead`, `cut_lead`, and `damaged_case` heatmaps show the anomaly concentrated tightly on the actual defect location. The `good` and `misplaced` heatmaps look noisier at first glance, but that's a per-image min-max color normalization artifact (each heatmap is scaled to its own min/max, so even small relative variation shows up as a full red-to-blue gradient) — the underlying max-patch-distance *score* is still what separates them, and that's what AUROC actually measures.

## Project Structure

```
├── configs/                  # hyperparameters + paths, one YAML per run (not hardcoded)
├── data/                      # dataset lives here, gitignored — see data/README.md
├── scripts/                   # CLI entrypoints: fit / evaluate / infer / download_data
├── src/
│   ├── data/                  # Dataset class + ImageNet-normalization transforms
│   ├── models/                # PatchCore backbone + coreset subsampling
│   ├── engine/                 # memory bank construction, nearest-neighbor scoring
│   └── utils/                  # metrics (AUROC/ROC), visualization (heatmaps, plots)
├── tests/                      # unit tests (synthetic data, no dataset download or pretrained weights needed)
└── outputs/                    # checkpoints/figures — memory bank gitignored, figures committed
```

Code is deliberately split by concern rather than left in one script: `src/` holds importable, unit-tested logic; `scripts/` are thin CLI wrappers around it. This mirrors how I'd structure something meant to run in a CI pipeline rather than a one-off analysis.

## Setup

**If you have a GPU:**
```bash
conda create -n patchcore-anomaly python=3.10 -y
conda activate patchcore-anomaly
pip install -r requirements.txt   # torch build pinned to cu126 — see note below
```
`requirements.txt` pins the CUDA 12.6 build of PyTorch. If your driver supports a different CUDA version, get the matching install command from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) and swap the `--extra-index-url` line before installing the rest.

**CPU only / no local GPU:**
```bash
conda create -n patchcore-anomaly python=3.10 -y
conda activate patchcore-anomaly
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt --no-deps  # skip the cu126 torch line above
```
PatchCore has no gradient-descent training loop — fitting the memory bank is just a forward pass over 213 images plus a coreset selection step, so CPU is fine here even without a GPU (a few minutes, vs. seconds on a GPU).

**Verify the install:**
```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Reproducing This Project

1. **Get the data** — see [`data/README.md`](data/README.md) for the (license-gated, manual) download steps. `python scripts/download_data.py` checks the layout is correct.
2. **Fit the memory bank** (frozen-backbone feature extraction + coreset selection — no gradient training):
   ```bash
   python scripts/fit.py --config configs/transistor.yaml
   ```
3. **Evaluate** (AUROC, ROC curve, example heatmaps):
   ```bash
   python scripts/evaluate.py --config configs/transistor.yaml
   ```
4. **Run inference on a single image** (the demo-friendly path — no code required beyond this one command):
   ```bash
   python scripts/infer.py --config configs/transistor.yaml --image path/to/image.png
   ```
   Prints a NORMAL/ANOMALY verdict and saves a visualization to `outputs/figures/`.

## Future Work

- **Multi-category evaluation** — run the same pipeline across all 15 MVTec AD categories; PatchCore is expected to hold up better than the autoencoder baseline on categories with more object variation, not just `transistor`.
- **Pixel-level localization metric (PRO score)** — MVTec AD ships pixel-level defect masks (`ground_truth/`) that this project doesn't yet use; adding PRO (Per-Region Overlap) would evaluate *localization* quality, not just image-level detection.
- **Faster coreset construction** — greedy k-center is O(k·N) in the number of patches; for larger categories/datasets, approximate nearest-neighbor search (e.g. FAISS) would make memory-bank construction scale further.
- **Edge deployment** — benchmark memory-bank nearest-neighbor lookup latency against the autoencoder's forward pass, since PatchCore trades training cost for a heavier inference-time search.

## License

MIT — see [LICENSE](LICENSE).
