"""CBIS-DDSM mass datasets: full-only, ROI-only, and dual-input."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .paths import PROJECT_ROOT
from .roi_crop import crop_with_zero_pad
from .transforms import SyncedDualTransform, MammogramTransform


def load_split_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


class MammogramDataset(Dataset):
    """
    mode:
      - "full": returns full mammogram tensor
      - "roi": returns lesion-centered crop tensor
      - "dual": returns (full, roi) tensors
    """

    def __init__(
        self,
        df: pd.DataFrame,
        mode: str = "roi",
        full_size: int = 448,
        roi_size: int = 224,
        train: bool = False,
        crop_margin: float = 1.0,
    ) -> None:
        if mode not in {"full", "roi", "dual"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.df = df.reset_index(drop=True)
        self.mode = mode
        self.full_size = full_size
        self.roi_size = roi_size
        self.crop_margin = crop_margin
        self.train = train
        if mode == "dual":
            self.dual_tf = SyncedDualTransform(full_size, roi_size, train=train)
            self.single_tf = None
        elif mode == "full":
            self.single_tf = MammogramTransform(full_size, train=train)
            self.dual_tf = None
        else:
            self.single_tf = MammogramTransform(roi_size, train=train)
            self.dual_tf = None

    def __len__(self) -> int:
        return len(self.df)

    def _open_rgb(self, rel_path: str) -> Image.Image:
        path = PROJECT_ROOT / rel_path
        with Image.open(path) as im:
            return im.convert("RGB")

    def _roi_crop_from_row(self, row: pd.Series, full_img: Image.Image) -> Image.Image:
        cx = float(row["lesion_center_x"])
        cy = float(row["lesion_center_y"])
        side = int(max(int(row["crop_size"]) * self.crop_margin, 16))
        return crop_with_zero_pad(full_img, cx, cy, side)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        sample_id = str(row.get("record_id", idx))

        if self.mode == "full":
            full = self._open_rgb(row["full_image_path"])
            x = self.single_tf(full)
            return x, y, sample_id

        if self.mode == "roi":
            full = self._open_rgb(row["full_image_path"])
            roi = self._roi_crop_from_row(row, full)
            x = self.single_tf(roi)
            return x, y, sample_id

        # dual
        full = self._open_rgb(row["full_image_path"])
        roi = self._roi_crop_from_row(row, full)
        x_full, x_roi = self.dual_tf(full, roi)
        return (x_full, x_roi), y, sample_id
