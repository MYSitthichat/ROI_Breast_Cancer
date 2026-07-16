"""Grad-CAM helpers for single-branch and dual-branch mammography models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


def find_last_conv(module: nn.Module) -> nn.Conv2d:
    last = None
    for m in module.modules():
        if isinstance(m, nn.Conv2d):
            last = m
    if last is None:
        raise RuntimeError("No Conv2d layer found for Grad-CAM")
    return last


def _tensor_to_uint8_rgb(x: torch.Tensor) -> np.ndarray:
    """x: (C,H,W) in [0,1] -> HxWx3 uint8."""
    arr = x.detach().float().cpu().clamp(0, 1).numpy()
    if arr.shape[0] == 1:
        arr = np.repeat(arr, 3, axis=0)
    arr = np.transpose(arr, (1, 2, 0))
    return (arr * 255.0).astype(np.uint8)


def overlay_cam_on_image(image_hwc: np.ndarray, cam_hw: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a [0,1] CAM onto an RGB uint8 image."""
    import matplotlib.cm as cm

    cam = cam_hw.astype(np.float32)
    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / cam.max()
    heatmap = cm.jet(cam)[:, :, :3]  # HxWx3 float
    base = image_hwc.astype(np.float32) / 255.0
    if base.ndim == 2:
        base = np.stack([base] * 3, axis=-1)
    blend = (1.0 - alpha) * base + alpha * heatmap
    return (np.clip(blend, 0, 1) * 255.0).astype(np.uint8)


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles = [
            target_layer.register_forward_hook(self._forward_hook),
        ]
        if hasattr(target_layer, "register_full_backward_hook"):
            self._handles.append(target_layer.register_full_backward_hook(self._backward_hook))
        else:  # pragma: no cover
            self._handles.append(target_layer.register_backward_hook(self._backward_hook))

    def _forward_hook(self, module, inputs, output) -> None:  # noqa: ANN001
        self.activations = output

    def _backward_hook(self, module, grad_input, grad_output) -> None:  # noqa: ANN001
        self.gradients = grad_output[0]

    def close(self) -> None:
        for h in self._handles:
            h.remove()

    def __call__(self, logits: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        if self.activations is None:
            raise RuntimeError("Forward pass required before Grad-CAM")
        self.model.zero_grad(set_to_none=True)
        score = logits if logits.ndim == 0 else logits.view(-1)[0]
        score.backward(retain_graph=True, create_graph=create_graph)
        if self.gradients is None:
            raise RuntimeError("Backward pass produced no gradients for Grad-CAM")

        grads = self.gradients  # (N,C,H,W)
        acts = self.activations
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = (weights * acts).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=acts.shape[-2:], mode="bilinear", align_corners=False)
        # normalize per-sample
        cam = cam - cam.amin(dim=(2, 3), keepdim=True)
        denom = cam.amax(dim=(2, 3), keepdim=True).clamp_min(1e-8)
        cam = cam / denom
        return cam.squeeze(0).squeeze(0)  # H,W for batch=1


def _forward_logits(model: nn.Module, x) -> torch.Tensor:
    if isinstance(x, (tuple, list)):
        return model(x[0], x[1])
    return model(x)


@torch.enable_grad()
def compute_branch_cams(
    model: nn.Module,
    x,
    device: torch.device,
) -> dict[str, np.ndarray]:
    """
    Return dict of CAM maps:
      single-branch -> {"main": HxW}
      dual-branch    -> {"full": HxW, "roi": HxW}
    """
    model.eval()
    cams: dict[str, np.ndarray] = {}

    if isinstance(x, (tuple, list)):
        x_full = x[0].unsqueeze(0).to(device).requires_grad_(True)
        x_roi = x[1].unsqueeze(0).to(device).requires_grad_(True)
        # Full branch
        layer_g = find_last_conv(model.global_encoder)
        gc_g = GradCAM(model, layer_g)
        logits = _forward_logits(model, (x_full, x_roi))
        cam_g = gc_g(logits)
        cams["full"] = cam_g.detach().cpu().numpy()
        gc_g.close()

        # ROI branch (second forward/backward)
        layer_l = find_last_conv(model.local_encoder)
        gc_l = GradCAM(model, layer_l)
        x_full2 = x[0].unsqueeze(0).to(device).requires_grad_(True)
        x_roi2 = x[1].unsqueeze(0).to(device).requires_grad_(True)
        logits2 = _forward_logits(model, (x_full2, x_roi2))
        cam_l = gc_l(logits2)
        cams["roi"] = cam_l.detach().cpu().numpy()
        gc_l.close()
        return cams

    x1 = x.unsqueeze(0).to(device).requires_grad_(True)
    layer = find_last_conv(model.encoder)
    gc = GradCAM(model, layer)
    logits = _forward_logits(model, x1)
    cam = gc(logits)
    cams["main"] = cam.detach().cpu().numpy()
    gc.close()
    return cams


def save_gradcam_figure(
    out_path: Path,
    *,
    title: str,
    images: dict[str, np.ndarray],
    cams: dict[str, np.ndarray],
    meta: dict,
) -> None:
    """
    images keys: 'full' and/or 'roi' and/or 'main' as HxWx3 uint8
    cams keys align with images / branch names
    """
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    panels: list[tuple[str, np.ndarray, np.ndarray | None]] = []

    if "full" in images:
        panels.append(("Full image", images["full"], cams.get("full")))
        if cams.get("full") is not None:
            ov = overlay_cam_on_image(images["full"], cams["full"])
            panels.append(("Full Grad-CAM", ov, None))
    if "roi" in images:
        panels.append(("ROI crop", images["roi"], cams.get("roi")))
        if cams.get("roi") is not None:
            ov = overlay_cam_on_image(images["roi"], cams["roi"])
            panels.append(("ROI Grad-CAM", ov, None))
    if "main" in images:
        panels.append(("Input", images["main"], cams.get("main")))
        if cams.get("main") is not None:
            ov = overlay_cam_on_image(images["main"], cams["main"])
            panels.append(("Grad-CAM", ov, None))

    n = max(len(panels), 1)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.4))
    if n == 1:
        axes = [axes]
    for ax, (name, img, _) in zip(axes, panels):
        ax.imshow(img if img.ndim == 3 else img, cmap=None if img.ndim == 3 else "gray")
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(
        f"{title} | y={meta.get('y_true')} pred={meta.get('y_pred')} p={meta.get('y_prob'):.3f}",
        fontsize=10,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def pick_confusion_examples(pred_df, max_per_class: int = 1) -> dict[str, list]:
    """Return record_ids for TP/TN/FP/FN from prediction dataframe."""
    df = pred_df.copy()
    df["case"] = "other"
    df.loc[(df["y_true"] == 1) & (df["y_pred"] == 1), "case"] = "true_malignant"
    df.loc[(df["y_true"] == 0) & (df["y_pred"] == 0), "case"] = "true_benign"
    df.loc[(df["y_true"] == 0) & (df["y_pred"] == 1), "case"] = "false_positive"
    df.loc[(df["y_true"] == 1) & (df["y_pred"] == 0), "case"] = "false_negative"

    out: dict[str, list] = {}
    for name in ("true_benign", "true_malignant", "false_positive", "false_negative"):
        sub = df[df["case"] == name]
        if name in ("true_malignant", "false_positive"):
            sub = sub.sort_values("y_prob", ascending=False)
        else:
            sub = sub.sort_values("y_prob", ascending=True)
        out[name] = sub["sample_id"].head(max_per_class).tolist()
    return out
