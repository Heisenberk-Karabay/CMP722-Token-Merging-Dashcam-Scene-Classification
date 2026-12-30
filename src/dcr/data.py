"""BDD100K condition-tag dataset, transforms and loaders."""
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2 as T

from .labels import CLASSES, HEADS, IGNORE, encode

CACHE_FOR_SIZE = {224: "s256", 384: "s432"}


def load_table(root="data") -> pd.DataFrame:
    return pd.read_csv(Path(root) / "labels.csv")


def targets_of(df: pd.DataFrame) -> np.ndarray:
    return np.stack([df[h].map(lambda v, h=h: encode(h, v)).to_numpy() for h in HEADS], 1).astype(np.int64)


def class_weights(df: pd.DataFrame, alpha: float = 0.5) -> dict:
    """w_c proportional to n_c^-alpha, scaled so the sample-weighted mean weight is 1."""
    y = targets_of(df)
    out = {}
    for j, h in enumerate(HEADS):
        n = np.bincount(y[:, j][y[:, j] != IGNORE], minlength=len(CLASSES[h])).astype(np.float64)
        w = np.where(n > 0, np.maximum(n, 1) ** -alpha, 0.0)
        w = w * n.sum() / (w * n).sum()
        out[h] = torch.tensor(w, dtype=torch.float32)
    return out


def build_transform(img_size: int, mean, std, train: bool):
    """Train: small rotation, mild 16:9-ish random-resized crop, horizontal flip.
    No colour / brightness jitter: it can change the true label (dark day -> dusk, grey -> fog).
    Eval: the whole frame squashed to a square, matching the train-time geometry."""
    norm = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    if train:
        return T.Compose([
            T.RandomRotation(5, interpolation=T.InterpolationMode.BILINEAR),
            T.RandomResizedCrop(img_size, scale=(0.6, 1.0), ratio=(4 / 3, 7 / 3), antialias=True),
            T.RandomHorizontalFlip(),
            *norm,
        ])
    return T.Compose([T.Resize((img_size, img_size), antialias=True), *norm])


class BDDConditions(Dataset):
    def __init__(self, df: pd.DataFrame, root, img_size: int, transform, cache: Optional[str] = None):
        root = Path(root)
        cache = cache or CACHE_FOR_SIZE[img_size]
        self.paths = [str(root / "cache" / cache / s / n) for n, s in zip(df["name"], df["official_split"])]
        self.names = df["name"].tolist()
        self.targets = targets_of(df)
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(self.paths[i]) as im:
            img = im.convert("RGB")
        return self.transform(img), torch.from_numpy(self.targets[i])


def make_loader(df, root, img_size, mean, std, train: bool, batch_size: int, workers: int = 8,
                cache: Optional[str] = None, drop_last: Optional[bool] = None):
    ds = BDDConditions(df, root, img_size, build_transform(img_size, mean, std, train), cache)
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=workers,
                      pin_memory=True, drop_last=train if drop_last is None else drop_last,
                      persistent_workers=workers > 0, prefetch_factor=2 if workers > 0 else None)
