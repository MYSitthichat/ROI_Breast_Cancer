"""Generate manuscript-style Grad-CAM panels during Phase 3."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch

from ..datasets import MammogramDataset
from ..explain.gradcam import (
    compute_branch_cams,
    pick_confusion_examples,
    save_gradcam_figure,
    _tensor_to_uint8_rgb,
)
from ..models.registry import build_model


def _load_model(config_id: str, model_key: str, roi_size: int | None, results_root: Path, device: torch.device):
    ckpt = results_root / config_id / "best.ckpt"
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)
    model, spec = build_model(model_key, pretrained=False, roi_size=roi_size)
    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()
    return model, spec


def generate_gradcam_for_model(
    *,
    config_id: str,
    model_key: str,
    roi_size: int | None,
    test_df: pd.DataFrame,
    results_root: Path,
    device: torch.device,
    max_per_class: int = 1,
    force: bool = False,
) -> Path:
    """
    Create Grad-CAM panels for TP/TN/FP/FN under results/{config_id}/gradcam/.
    Dual models save full+ROI panels; single-branch saves one input panel.
    """
    out_dir = results_root / config_id / "gradcam"
    marker = out_dir / "_done.txt"
    if marker.exists() and not force:
        print(f"[skip gradcam] {config_id}")
        return out_dir

    pred_path = results_root / config_id / "test_predictions.csv"
    if not pred_path.exists():
        raise FileNotFoundError(f"Need test predictions before Grad-CAM: {pred_path}")

    pred = pd.read_csv(pred_path)
    examples = pick_confusion_examples(pred, max_per_class=max_per_class)
    model, spec = _load_model(config_id, model_key, roi_size, results_root, device)
    ds = MammogramDataset(
        test_df,
        mode=spec.mode,
        full_size=spec.full_size,
        roi_size=spec.roi_size,
        train=False,
    )
    id_to_idx = {str(ds.df.iloc[i]["record_id"]): i for i in range(len(ds))}

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for case_name, sample_ids in examples.items():
        for sid in sample_ids:
            if sid not in id_to_idx:
                continue
            idx = id_to_idx[sid]
            batch = ds[idx]
            x, y, _ = batch
            row = pred[pred["sample_id"] == sid].iloc[0]
            meta = {
                "y_true": int(row["y_true"]),
                "y_pred": int(row["y_pred"]),
                "y_prob": float(row["y_prob"]),
                "record_id": sid,
                "case": case_name,
            }

            cams = compute_branch_cams(model, x, device)
            images = {}
            if isinstance(x, (tuple, list)):
                images["full"] = _tensor_to_uint8_rgb(x[0])
                images["roi"] = _tensor_to_uint8_rgb(x[1])
                # Upsample cams to image size for overlay
                import torch.nn.functional as F

                for key, img in list(images.items()):
                    if key not in cams:
                        continue
                    cam_t = torch.from_numpy(cams[key]).unsqueeze(0).unsqueeze(0).float()
                    cam_up = F.interpolate(
                        cam_t,
                        size=(img.shape[0], img.shape[1]),
                        mode="bilinear",
                        align_corners=False,
                    )
                    cams[key] = cam_up.squeeze().numpy()
            else:
                images["main"] = _tensor_to_uint8_rgb(x)
                if "main" in cams:
                    import torch.nn.functional as F

                    cam_t = torch.from_numpy(cams["main"]).unsqueeze(0).unsqueeze(0).float()
                    cam_up = F.interpolate(
                        cam_t,
                        size=(images["main"].shape[0], images["main"].shape[1]),
                        mode="bilinear",
                        align_corners=False,
                    )
                    cams["main"] = cam_up.squeeze().numpy()

            out_path = out_dir / f"{case_name}_{sid}.png"
            save_gradcam_figure(
                out_path,
                title=f"{config_id} | {case_name}",
                images=images,
                cams=cams,
                meta=meta,
            )
            written.append(str(out_path))

    marker.write_text("\n".join(written) + "\n", encoding="utf-8")
    print(f"Grad-CAM saved -> {out_dir} ({len(written)} figures)")
    return out_dir
