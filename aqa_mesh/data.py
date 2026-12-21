from pathlib import Path

import torch
from torch.utils.data import Dataset

from .manifests import video_id


def load_tensor(path, shape):
    value = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
        raise ValueError(f"{path}: expected a finite tensor")
    if tuple(value.shape) != shape:
        if (
            len(shape) == 1 or (shape == (17, 240) and value.ndim >= 2 and value.shape[0] == 17)
        ) and value.numel() == torch.Size(shape).numel():
            value = value.reshape(shape)
        else:
            raise ValueError(f"{path}: expected shape {shape}, found {tuple(value.shape)}")
    return value.float()


def feature_shapes(widths, mesh, text):
    shapes = {"keypoint": (17, 3), "feature": (16, widths.video), "knowledge": (64, 40)}
    if mesh:
        shapes["mesh"] = (17, 240)
    if text:
        shapes["comment"] = (768,)
    return shapes


class FeatureDataset(Dataset):
    def __init__(self, records, root, cfg, widths, *, paired=False):
        self.records = records
        self.root = Path(root)
        self.paired = paired
        self.shapes = feature_shapes(widths, cfg.mesh, paired and cfg.text_branch)

    def __len__(self):
        return len(self.records)

    def _load(self, record):
        name, score = record
        item = {
            key: load_tensor(self.root / key / (video_id(name) + ".pt"), shape)
            for key, shape in self.shapes.items()
        }
        item["name"] = name
        if score is not None:
            item["score"] = float(score)
        return item

    def __getitem__(self, idx):
        row = self.records[idx]
        if self.paired:
            return self._load(row[0]), self._load(row[1])
        return self._load(row)

    def check(self):
        ids = {name for row in self.records for name, _ in (row if self.paired else (row,))}
        missing = [
            self.root / key / (video_id(name) + ".pt")
            for name in sorted(ids)
            for key in self.shapes
            if not (self.root / key / (name + ".pt")).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing feature files, first: {missing[0]}")
        self[0]
