import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(image_size: int) -> transforms.Compose:
    # PatchCore's backbone is ImageNet-pretrained and frozen -- inputs need
    # ImageNet's normalization stats to land in the distribution its weights
    # were trained on, or every downstream patch feature is silently off-distribution.
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def denormalize_imagenet(images: torch.Tensor) -> torch.Tensor:
    """Inverts get_transforms' normalization -- e.g. to recover a viewable
    [0, 1] image alongside a heatmap computed from the normalized input."""
    mean = torch.tensor(IMAGENET_MEAN, device=images.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=images.device).view(1, 3, 1, 1)
    return (images * std + mean).clamp(0, 1)
