"""PyTorch datasets for F17k-C and DDI images."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from src.data.skin_tone_aug import SkinToneShift

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def default_transforms(train: bool, size: int = 224, skin_tone_p: float = 0.0) -> T.Compose:
    """Baseline transforms; skin_tone_p > 0 adds the E2 skin-tone shift (after cropping, so it runs on 224 px)."""
    if train:
        ops = [
            T.RandomResizedCrop(size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomRotation(20),
        ]
        if skin_tone_p > 0:
            ops.append(SkinToneShift(p=skin_tone_p))
    else:
        ops = [T.Resize(int(size * 256 / 224)), T.CenterCrop(size)]
    return T.Compose(ops + [T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class SkinImageDataset(Dataset):
    """Rows of a split CSV -> (image, label, fst_group, index).

    `df` needs columns `relpath`, `label` and `fst_group`; images are read from `root / relpath`.
    """

    def __init__(self, df: pd.DataFrame, root: Path, transform=None):
        self.df = df.reset_index(drop=True)
        self.root = Path(root)
        self.transform = transform
        self.labels = torch.as_tensor(self.df["label"].to_numpy())
        self.groups = torch.as_tensor(self.df["fst_group"].to_numpy())

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        img = Image.open(self.root / self.df.at[i, "relpath"]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i], self.groups[i], i
