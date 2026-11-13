"""HairSeg 10K data loading shared by smoke tests and future training."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


IMAGE_SIZE = (512, 512)
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
ALLOWED_LABELS = frozenset((0, 1, 2, 255))


class HairSegDataset(Dataset):
    """Read one non-test split from the release manifest without changing it."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        *,
        return_metadata: bool = False,
        sample_ids: list[str] | None = None,
        augmentation: Any | None = None,
        epoch: int = 0,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError("Only train and val are allowed; test is reserved for final evaluation")
        self.root = Path(root)
        self.split = split
        self.return_metadata = return_metadata
        self.augmentation = augmentation
        self.epoch = epoch
        manifest = self.root / "manifest.csv"
        with manifest.open(encoding="utf-8", newline="") as handle:
            self.rows = [row for row in csv.DictReader(handle) if row["split"] == split]
        if sample_ids is not None:
            if len(sample_ids) != len(set(sample_ids)):
                raise ValueError("sample_ids contains duplicates")
            by_id = {row["id"]: row for row in self.rows}
            missing = [sample_id for sample_id in sample_ids if sample_id not in by_id]
            if missing:
                raise ValueError(f"IDs are not present in split={split!r}: {missing}")
            self.rows = [by_id[sample_id] for sample_id in sample_ids]
        if not self.rows:
            raise ValueError(f"No rows found for split={split!r} in {manifest}")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        with Image.open(self.root / row["image"]) as source:
            image = np.asarray(source.convert("RGB"), dtype=np.uint8).copy()
        with Image.open(self.root / row["mask"]) as source:
            mask = np.asarray(source, dtype=np.uint8).copy()

        if image.shape[:2] != IMAGE_SIZE or mask.shape != IMAGE_SIZE:
            raise ValueError(
                f"{row['id']}: expected image/mask size {IMAGE_SIZE}, "
                f"got {image.shape[:2]} and {mask.shape}"
            )
        labels = set(np.unique(mask).tolist())
        if not labels <= ALLOWED_LABELS:
            raise ValueError(f"{row['id']}: unexpected mask labels {sorted(labels)}")

        mask_tensor = torch.from_numpy(mask.astype(np.int64, copy=False))
        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255.0)
        if self.augmentation is not None:
            image_tensor, mask_tensor = self.augmentation(
                image_tensor,
                mask_tensor,
                image_id=row["id"],
                epoch=self.epoch,
            )
        image_tensor = (image_tensor - IMAGENET_MEAN) / IMAGENET_STD
        if not self.return_metadata:
            return image_tensor, mask_tensor
        metadata = {
            "id": row["id"],
            "image_path": str(self.root / row["image"]),
            "mask_path": str(self.root / row["mask"]),
            "split": self.split,
        }
        return image_tensor, mask_tensor, metadata


def build_loader(
    root: str | Path,
    *,
    split: str,
    batch_size: int,
    workers: int,
    seed: int,
    return_metadata: bool = False,
    sample_ids: list[str] | None = None,
    augmentation: Any | None = None,
    epoch: int = 0,
    shuffle: bool | None = None,
) -> tuple[HairSegDataset, DataLoader]:
    dataset = HairSegDataset(
        root,
        split=split,
        return_metadata=return_metadata,
        sample_ids=sample_ids,
        augmentation=augmentation,
        epoch=epoch,
    )
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train") if shuffle is None else shuffle,
        num_workers=workers,
        pin_memory=True,
        drop_last=(split == "train"),
        persistent_workers=workers > 0,
        generator=generator,
    )
    return dataset, loader
