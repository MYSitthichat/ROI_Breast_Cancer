"""Model registry for work2 experiments (E1–E4 + ROI baselines)."""

from __future__ import annotations

from dataclasses import dataclass

from .encoders import (
    AttentionFusionClassifier,
    ConcatFusionClassifier,
    SingleBranchClassifier,
)


@dataclass(frozen=True)
class ModelSpec:
    config_id: str
    mode: str  # full | roi | dual
    family: str  # e1 | e2 | e3 | e4 | baseline
    backbone: str
    full_size: int
    roi_size: int
    display_name: str


def _roi_baseline(backbone: str, roi_size: int) -> ModelSpec:
    short = {
        "resnet50": "resnet50",
        "densenet121": "densenet121",
        "efficientnet_b0": "effb0",
        "mobilenet_v2": "mobilenetv2",
    }[backbone]
    return ModelSpec(
        config_id=f"work2_base_{short}_roi_{roi_size}",
        mode="roi",
        family="baseline",
        backbone=backbone,
        full_size=448,
        roi_size=roi_size,
        display_name=f"{backbone} ROI-only @{roi_size}",
    )


MODEL_REGISTRY: dict[str, ModelSpec] = {
    # ROI size ablation (EfficientNetB0)
    "roi_effb0_224": ModelSpec(
        "work2_roi_effb0_224", "roi", "e2", "efficientnet_b0", 448, 224, "ROI EffB0 @224"
    ),
    "roi_effb0_299": ModelSpec(
        "work2_roi_effb0_299", "roi", "e2", "efficientnet_b0", 448, 299, "ROI EffB0 @299"
    ),
    "roi_effb0_448": ModelSpec(
        "work2_roi_effb0_448", "roi", "e2", "efficientnet_b0", 448, 448, "ROI EffB0 @448"
    ),
    "roi_effb0_598": ModelSpec(
        "work2_roi_effb0_598", "roi", "e2", "efficientnet_b0", 448, 598, "ROI EffB0 @598"
    ),
    # Baselines (default ROI size 224 until ablation chooses best)
    "base_resnet50": _roi_baseline("resnet50", 224),
    "base_densenet121": _roi_baseline("densenet121", 224),
    "base_effb0": _roi_baseline("efficientnet_b0", 224),
    "base_mobilenetv2": _roi_baseline("mobilenet_v2", 224),
    # Ablation E1–E4
    "e1_full_effb0": ModelSpec(
        "work2_e1_full_effb0", "full", "e1", "efficientnet_b0", 448, 224, "E1 full-only EffB0"
    ),
    "e2_roi_effb0": ModelSpec(
        "work2_e2_roi_effb0", "roi", "e2", "efficientnet_b0", 448, 224, "E2 ROI-only EffB0"
    ),
    "e3_concat_effb0": ModelSpec(
        "work2_e3_concat_effb0", "dual", "e3", "efficientnet_b0", 448, 224, "E3 concat EffB0"
    ),
    "e4_attn_effb0": ModelSpec(
        "work2_e4_attn_effb0", "dual", "e4", "efficientnet_b0", 448, 224, "E4 attention EffB0"
    ),
}


def build_model(model_key: str, pretrained: bool = True, roi_size: int | None = None):
    import re

    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model key: {model_key}. Choose from {list(MODEL_REGISTRY)}")
    spec = MODEL_REGISTRY[model_key]
    effective_roi = spec.roi_size if roi_size is None else roi_size
    if spec.mode in {"roi", "dual"}:
        # Stable folder names include ROI size for dual/roi models.
        base_id = re.sub(r"_\d+$", "", spec.config_id)
        if re.search(r"_\d+$", spec.config_id) and roi_size is None:
            new_id = spec.config_id
        else:
            new_id = f"{base_id}_{effective_roi}"
        spec = ModelSpec(
            config_id=new_id,
            mode=spec.mode,
            family=spec.family,
            backbone=spec.backbone,
            full_size=spec.full_size,
            roi_size=effective_roi,
            display_name=spec.display_name,
        )

    if spec.family in {"e1", "e2", "baseline"}:
        model = SingleBranchClassifier(backbone=spec.backbone, pretrained=pretrained)
    elif spec.family == "e3":
        model = ConcatFusionClassifier(backbone=spec.backbone, pretrained=pretrained)
    elif spec.family == "e4":
        model = AttentionFusionClassifier(backbone=spec.backbone, pretrained=pretrained)
    else:
        raise ValueError(f"Unknown family: {spec.family}")
    return model, spec


def all_model_keys() -> list[str]:
    return list(MODEL_REGISTRY.keys())
