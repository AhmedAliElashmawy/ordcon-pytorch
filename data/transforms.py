"""
Data augmentations:
  - Random resizing and cropping (128x128)
  - Random horizontal flipping
  - Random changes in brightness, contrast, saturation, and hue
"""

from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TwoCropTransform:
    """Create two independently augmented views of the same input image."""

    def __init__(self, base_transform):
        self.base_transform = base_transform

    def __call__(self, x):
        return self.base_transform(x), self.base_transform(x)


def get_train_transforms(
    img_size: int = 128,
    crop_scale: tuple[float, float] = (0.5, 1.0),
    color_jitter: tuple[float, float, float, float] = (0.4, 0.4, 0.4, 0.1),
    jitter_prob: float = 0.8,
    two_crop: bool = True,
):
    """
    Build OrdCon training augmentation pipeline.

    Args:
        img_size: Target spatial size (default 128).
        crop_scale: RandomResizedCrop scale range (0.5-1.0 preserves facial features).
        color_jitter: (brightness, contrast, saturation, hue) strengths.
        jitter_prob: Probability of applying ColorJitter.
        two_crop: If True, returns (view1, view2) for contrastive pretraining.
    """
    base = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=crop_scale),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply(
                [transforms.ColorJitter(*color_jitter)],
                p=jitter_prob,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return TwoCropTransform(base) if two_crop else base


def get_eval_transforms(img_size: int = 128):
    """Deterministic preprocessing for validation and testing."""
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
