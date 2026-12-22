"""Training set: SA-1B 512x512 crops and their SD 2.1 autoencoder reconstructions.

Folder layout (made by scripts/build_train_set.py):
    <root>/real/<id>.png      512x512 center crop of the SA-1B photograph (label 0)
    <root>/sd21_x1/<id>.png   one encode-decode round trip with the SD 2.1 autoencoder (label 1)
    <root>/sd21_x2/<id>.png   two round trips (label 1)
"""
import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .transforms import FINAL_AUG, eval_preprocess, train_augment

LEVELS = (("real", 0.0), ("sd21_x1", 1.0), ("sd21_x2", 1.0))


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip()]


def _load(path):
    return np.asarray(Image.open(path).convert("RGB"), np.float32)


class RFATrainSet(Dataset):
    """Every id contributes three items: the real crop and its two reconstructions."""

    def __init__(self, root, ids, train=True, cfg=FINAL_AUG):
        self.root, self.train, self.cfg = root, train, cfg
        self.items = [(u, d, y) for u in ids for d, y in LEVELS]
        missing = [u for u in ids[:50] if not all(os.path.exists(self._path(d, u)) for d, _ in LEVELS)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} of the first 50 ids miss a file, e.g. {missing[0]} under {root}")

    def _path(self, d, u):
        return os.path.join(self.root, d, f"{u}.png")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        u, d, y = self.items[i]
        if not self.train:
            return eval_preprocess(Image.open(self._path(d, u)), self.cfg["crop"]), torch.tensor(y)
        a = _load(self._path(d, u))
        x = train_augment(a, fake=y > 0, src=lambda: _load(self._path("real", u)), cfg=self.cfg)
        return x, torch.tensor(y, dtype=torch.float32)
