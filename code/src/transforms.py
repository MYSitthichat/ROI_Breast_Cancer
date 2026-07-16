"""Preprocessing transforms for CBIS-DDSM mammograms (Kaggle JPEG)."""

from __future__ import annotations

import random
from typing import Callable

import torch
import torchvision.transforms.functional as TF
from PIL import Image


def resize_with_pad(image: Image.Image, size: int, fill: int | tuple = 0) -> Image.Image:
    """Aspect-preserving resize then center-pad to size×size (no stretch)."""
    w, h = image.size
    if w == 0 or h == 0:
        return Image.new(image.mode, (size, size), fill)
    scale = size / float(max(w, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = image.resize((nw, nh), Image.BILINEAR)
    if image.mode == "L":
        canvas = Image.new("L", (size, size), fill if isinstance(fill, int) else 0)
    else:
        canvas = Image.new("RGB", (size, size), fill if isinstance(fill, tuple) else (0, 0, 0))
        if resized.mode != "RGB":
            resized = resized.convert("RGB")
    left = (size - nw) // 2
    top = (size - nh) // 2
    canvas.paste(resized, (left, top))
    return canvas


def to_rgb(image: Image.Image) -> Image.Image:
    if image.mode == "RGB":
        return image
    return image.convert("RGB")


class MammogramTransform:
    """
    Geometric + photometric transforms.

    Normalization: ToTensor → [0, 1] (matches manuscript).
    """

    def __init__(self, size: int, train: bool = False) -> None:
        self.size = size
        self.train = train

    def __call__(self, image: Image.Image) -> torch.Tensor:
        image = to_rgb(image)
        image = resize_with_pad(image, self.size, fill=(0, 0, 0))

        if self.train:
            if random.random() < 0.5:
                image = TF.hflip(image)
            angle = random.uniform(-10.0, 10.0)
            image = TF.rotate(image, angle, fill=[0, 0, 0])
            # mild zoom via resized crop
            if random.random() < 0.5:
                scale = random.uniform(0.9, 1.1)
                nw = max(1, int(self.size * scale))
                image = TF.resize(image, [nw, nw])
                image = resize_with_pad(image, self.size, fill=(0, 0, 0))
            # small shift via affine
            max_shift = int(0.05 * self.size)
            tx = random.randint(-max_shift, max_shift)
            ty = random.randint(-max_shift, max_shift)
            image = TF.affine(image, angle=0.0, translate=(tx, ty), scale=1.0, shear=0.0, fill=[0, 0, 0])
            if random.random() < 0.5:
                factor = random.uniform(0.85, 1.15)
                image = TF.adjust_contrast(image, factor)

        tensor = TF.to_tensor(image)  # [0, 1]
        return tensor


class SyncedDualTransform:
    """Apply the same geometric decisions to full and ROI images."""

    def __init__(self, full_size: int, roi_size: int, train: bool = False) -> None:
        self.full_size = full_size
        self.roi_size = roi_size
        self.train = train

    def __call__(self, full: Image.Image, roi: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
        full = resize_with_pad(to_rgb(full), self.full_size, fill=(0, 0, 0))
        roi = resize_with_pad(to_rgb(roi), self.roi_size, fill=(0, 0, 0))

        if self.train:
            do_flip = random.random() < 0.5
            angle = random.uniform(-10.0, 10.0)
            zoom = random.uniform(0.9, 1.1) if random.random() < 0.5 else 1.0
            contrast = random.uniform(0.85, 1.15) if random.random() < 0.5 else 1.0
            # Normalized shift in [-0.05, 0.05] of each image size
            shift_x = random.uniform(-0.05, 0.05)
            shift_y = random.uniform(-0.05, 0.05)

            def _apply(img: Image.Image, size: int) -> Image.Image:
                if do_flip:
                    img = TF.hflip(img)
                img = TF.rotate(img, angle, fill=[0, 0, 0])
                if zoom != 1.0:
                    nw = max(1, int(size * zoom))
                    img = TF.resize(img, [nw, nw])
                    img = resize_with_pad(img, size, fill=(0, 0, 0))
                tx = int(round(shift_x * size))
                ty = int(round(shift_y * size))
                img = TF.affine(
                    img, angle=0.0, translate=(tx, ty), scale=1.0, shear=0.0, fill=[0, 0, 0]
                )
                if contrast != 1.0:
                    img = TF.adjust_contrast(img, contrast)
                return img

            full = _apply(full, self.full_size)
            roi = _apply(roi, self.roi_size)

        return TF.to_tensor(full), TF.to_tensor(roi)


def build_single_transform(size: int, train: bool) -> Callable[[Image.Image], torch.Tensor]:
    return MammogramTransform(size=size, train=train)
