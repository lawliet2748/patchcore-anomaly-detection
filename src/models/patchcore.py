import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


class PatchCoreExtractor(nn.Module):
    """Extracts locally-aggregated mid-level patch features from a frozen,
    ImageNet-pretrained backbone -- the representation PatchCore's memory
    bank is built from and matched against at inference.

    Nothing here is trained: PatchCore's "learning" is choosing which patch
    features to keep in the memory bank (see greedy_coreset_subsample), not
    fitting weights. Mid-level layers (layer2/layer3 by default) are used
    rather than the final layer because they balance local detail against
    ImageNet-class bias -- deeper layers encode "what class is this object"
    more than "what does this patch look like," which is the wrong inductive
    bias for spotting a localized defect.
    """

    def __init__(
        self,
        layers: tuple[str, ...] = ("layer2", "layer3"),
        weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1,
    ):
        super().__init__()
        self.backbone = wide_resnet50_2(weights=weights)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad_(False)

        self.layers = layers
        self._features: dict[str, torch.Tensor] = {}
        for name in layers:
            getattr(self.backbone, name).register_forward_hook(self._make_hook(name))

    def _make_hook(self, name: str):
        def hook(_module, _input, output):
            self._features[name] = output

        return hook

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns (B, C, H, W): per-layer features locally averaged over a 3x3
        neighborhood (so each "patch" already carries a bit of spatial context,
        not just a single receptive-field point), resized to the shallowest
        layer's resolution, and concatenated along channels."""
        self.eval()
        self._features = {}
        self.backbone(x)

        pooled = [F.avg_pool2d(self._features[name], kernel_size=3, stride=1, padding=1) for name in self.layers]
        target_size = pooled[0].shape[-2:]
        resized = [
            f if f.shape[-2:] == target_size else F.interpolate(f, size=target_size, mode="bilinear", align_corners=False)
            for f in pooled
        ]
        return torch.cat(resized, dim=1)


def greedy_coreset_subsample(features: torch.Tensor, ratio: float, seed: int = 42, projection_dim: int = 128) -> torch.Tensor:
    """Greedy k-center coreset selection: iteratively keeps the patch feature
    farthest (in running min-distance terms) from everything already picked,
    so the kept subset covers the feature space instead of clustering around
    whatever's most common. A full memory bank would make every nearest-
    neighbor lookup at inference O(N); the coreset keeps that cost fixed
    regardless of how many training images are added.

    Distances are computed on a random Johnson-Lindenstrauss projection of the
    features (not the originals) -- the greedy search only needs distances to
    *rank* candidates, not exact values, so this trades a small amount of
    exactness for a much cheaper cdist. This mirrors the projection step in
    the original PatchCore paper.
    """
    n, dim = features.shape
    k = max(1, int(n * ratio))
    generator = torch.Generator(device=features.device).manual_seed(seed)

    if dim > projection_dim:
        projection = torch.randn(dim, projection_dim, generator=generator, device=features.device) / (projection_dim**0.5)
        search_space = features @ projection
    else:
        search_space = features

    start = int(torch.randint(0, n, (1,), generator=generator, device=features.device).item())
    selected = [start]
    min_dist = torch.cdist(search_space, search_space[start : start + 1]).squeeze(1)

    for _ in range(k - 1):
        next_idx = int(torch.argmax(min_dist).item())
        selected.append(next_idx)
        new_dist = torch.cdist(search_space, search_space[next_idx : next_idx + 1]).squeeze(1)
        min_dist = torch.minimum(min_dist, new_dist)

    return features[selected]
