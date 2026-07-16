"""Lesion-centered square crop helpers (zero-padding at borders)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class BBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(0, self.ymax - self.ymin)

    @property
    def is_empty(self) -> bool:
        return self.width <= 0 or self.height <= 0

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.xmin + self.xmax), 0.5 * (self.ymin + self.ymax))


def bbox_from_mask(mask: np.ndarray, threshold: float = 0.5) -> BBox | None:
    """Compute axis-aligned bbox from a binary/grayscale ROI mask."""
    if mask.ndim == 3:
        mask = mask.max(axis=2)
    binary = mask > (threshold * 255 if mask.dtype != np.bool_ else threshold)
    ys, xs = np.where(binary)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return BBox(
        xmin=int(xs.min()),
        ymin=int(ys.min()),
        xmax=int(xs.max()) + 1,
        ymax=int(ys.max()) + 1,
    )


def square_crop_coords(
    center_x: float,
    center_y: float,
    crop_size: int,
    image_w: int,
    image_h: int,
) -> tuple[int, int, int, int, int, int]:
    """
    Return (src_l, src_t, src_r, src_b, pad_l, pad_t) for a lesion-centered crop.

    Destination is always crop_size × crop_size with zero padding when needed.
    """
    half = crop_size / 2.0
    left = int(round(center_x - half))
    top = int(round(center_y - half))
    right = left + crop_size
    bottom = top + crop_size

    pad_l = max(0, -left)
    pad_t = max(0, -top)
    pad_r = max(0, right - image_w)
    pad_b = max(0, bottom - image_h)

    src_l = max(0, left)
    src_t = max(0, top)
    src_r = min(image_w, right)
    src_b = min(image_h, bottom)

    # Keep pads consistent if image is smaller than crop on one side
    _ = pad_r, pad_b  # documented for callers; applied in crop_with_zero_pad
    return src_l, src_t, src_r, src_b, pad_l, pad_t


def crop_with_zero_pad(image: Image.Image, center_x: float, center_y: float, crop_size: int) -> Image.Image:
    """Extract a square crop centered at (center_x, center_y) with zero padding."""
    w, h = image.size
    src_l, src_t, src_r, src_b, pad_l, pad_t = square_crop_coords(center_x, center_y, crop_size, w, h)
    patch = image.crop((src_l, src_t, src_r, src_b))

    mode = image.mode
    if mode == "L":
        fill = 0
    elif mode == "RGB":
        fill = (0, 0, 0)
    else:
        image = image.convert("RGB")
        mode = "RGB"
        fill = (0, 0, 0)
        patch = image.crop((src_l, src_t, src_r, src_b))

    canvas = Image.new(mode, (crop_size, crop_size), fill)
    canvas.paste(patch, (pad_l, pad_t))
    return canvas
