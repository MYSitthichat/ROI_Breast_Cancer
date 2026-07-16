#!/usr/bin/env python3
"""Phase 3 — Independent test evaluation (run once after locking LR + ROI size)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.datasets import MammogramDataset, load_split_csv
from src.explain.run_gradcam import generate_gradcam_for_model
from src.models.registry import build_model
from src.paths import WORK2_ROOT, load_yaml, resolve_from_work2
from src.train.trainer import Trainer, evaluate_predictions, save_metrics_json
from src.utils.efficiency import build_efficiency_profile
from src.utils.figures import generate_all_figures
from src.utils.seed import set_seed


def _row_from_test_payload(label: str, config_id: str, payload: dict) -> dict:
    m = payload.get("metrics_test", {}) or {}
    eff = payload.get("efficiency", {}) or {}
    timing = payload.get("timing", {}) or {}
    fit = (timing.get("train_val") or {}).get("fit") or {}
    return {
        "Model": label,
        "config_id": config_id,
        "accuracy": m.get("accuracy"),
        "precision": m.get("precision"),
        "sensitivity": m.get("sensitivity"),
        "specificity": m.get("specificity"),
        "f1": m.get("f1"),
        "mcc": m.get("mcc"),
        "auc": m.get("auc"),
        "Time_s_per_image": payload.get("inference_seconds_per_image"),
        "latency_ms_per_image": eff.get("inference_latency_ms_per_image"),
        "total_params_m": eff.get("total_params_m"),
        "trainable_params_m": eff.get("trainable_params_m"),
        "checkpoint_size_mb": eff.get("checkpoint_size_mb"),
        "flops_m": eff.get("flops_m"),
        "train_seconds_total": fit.get("train_seconds_total"),
        "val_seconds_total": fit.get("val_seconds_total"),
        "epochs_completed": fit.get("epochs_completed"),
        "best_epoch": fit.get("best_epoch"),
    }


def _table8_jobs(best_roi: int) -> list[dict]:
    """Configs that appear in manuscript Table 8."""
    return [
        {"model_key": "base_resnet50", "roi_size": best_roi, "label": "ResNet50 ROI-only"},
        {"model_key": "base_densenet121", "roi_size": best_roi, "label": "DenseNet121 ROI-only"},
        {
            "model_key": f"roi_effb0_{best_roi}" if best_roi in (224, 299, 448, 598) else "e2_roi_effb0",
            "roi_size": best_roi,
            "label": "EfficientNetB0 ROI-only",
            "config_id_override": f"work2_roi_effb0_{best_roi}",
        },
        {"model_key": "base_mobilenetv2", "roi_size": best_roi, "label": "MobileNetV2 ROI-only"},
        {"model_key": "e1_full_effb0", "roi_size": None, "label": "Full-image branch only"},
        {
            "model_key": f"roi_effb0_{best_roi}" if best_roi in (224, 299, 448, 598) else "e2_roi_effb0",
            "roi_size": best_roi,
            "label": "ROI branch only",
            "config_id_override": f"work2_roi_effb0_{best_roi}",
        },
        {"model_key": "e3_concat_effb0", "roi_size": best_roi, "label": "Dual-branch concatenation"},
        {"model_key": "e4_attn_effb0", "roi_size": best_roi, "label": "Proposed attention fusion"},
    ]


def _resolve_config_id(model_key: str, roi_size: int | None, override: str | None) -> str:
    if override:
        return override
    _, spec = build_model(model_key, pretrained=False, roi_size=roi_size)
    return spec.config_id


def evaluate_one(
    *,
    config_id: str,
    model_key: str,
    roi_size: int | None,
    label: str,
    paths_cfg: dict,
    default_cfg: dict,
    device: torch.device,
    num_workers: int,
    smoke_test: bool,
    force: bool,
) -> dict | None:
    results_root = resolve_from_work2(paths_cfg.get("results_dir", "results"))
    out_dir = results_root / config_id
    ckpt = out_dir / "best.ckpt"
    test_metrics_path = out_dir / "metrics_test.json"

    if test_metrics_path.exists() and not force:
        print(f"[skip test] {config_id} already has metrics_test.json")
        return json.loads(test_metrics_path.read_text(encoding="utf-8"))

    if not ckpt.exists():
        print(f"[warn] missing checkpoint: {ckpt}")
        return None

    model, spec = build_model(model_key, pretrained=False, roi_size=roi_size)
    # Ensure config_id matches folder even if registry naming differs
    if spec.config_id != config_id and config_id.startswith("work2_"):
        pass

    state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    model.to(device)
    model.eval()

    splits_dir = resolve_from_work2(paths_cfg["splits_dir"])
    test_df = load_split_csv(splits_dir / "work2_cbis_mass_test.csv")
    test_ds = MammogramDataset(
        test_df,
        mode=spec.mode,
        full_size=spec.full_size,
        roi_size=spec.roi_size,
        train=False,
    )
    batch_size = 8 if smoke_test else int(default_cfg.get("training", {}).get("batch_size", 16))
    loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    # Reuse Trainer.predict_loader without fitting
    trainer = Trainer(
        model=model,
        device=device,
        train_loader=loader,
        val_loader=loader,
        max_epochs=1,
        patience=1,
        train_labels=test_df["label"].to_numpy(),
    )
    t0 = time.time()
    max_batches = 5 if smoke_test else None
    pred, test_timing = trainer.predict_loader(loader, max_batches=max_batches)
    elapsed = time.time() - t0
    pred.to_csv(out_dir / "test_predictions.csv", index=False)
    ev = evaluate_predictions(pred)
    ev["roc_df"].to_csv(out_dir / "roc_test.csv", index=False)

    efficiency = build_efficiency_profile(
        model,
        config_id=config_id,
        mode=spec.mode,
        full_size=spec.full_size,
        roi_size=spec.roi_size,
        device=device,
        checkpoint_path=ckpt,
        batch_size=1,
    )
    # Prefer train timing from metrics_val if present
    train_timing = {}
    val_metrics_path = out_dir / "metrics_val.json"
    if val_metrics_path.exists():
        prev = json.loads(val_metrics_path.read_text(encoding="utf-8"))
        train_timing = prev.get("timing") or {"fit": prev.get("fit")}
        if prev.get("efficiency"):
            # keep train-time params consistent
            efficiency = {**efficiency, **{k: prev["efficiency"].get(k, efficiency.get(k)) for k in (
                "total_params", "trainable_params", "total_params_m", "trainable_params_m", "checkpoint_size_mb"
            )}}

    n = max(len(pred), 1)
    payload = {
        "config_id": config_id,
        "label": label,
        "metrics_test": ev["metrics"],
        "timing": {
            "test_infer": test_timing,
            "test_wall_seconds": elapsed,
            "train_val": train_timing,
        },
        "efficiency": efficiency,
        "inference_seconds": test_timing.get("infer_seconds", elapsed),
        "inference_seconds_per_image": test_timing.get("seconds_per_image", elapsed / n),
        "n_test": int(len(pred)),
        "smoke_test": smoke_test,
    }
    save_metrics_json(test_metrics_path, payload)
    # Also refresh a combined efficiency snapshot used by summary tables
    save_metrics_json(out_dir / "efficiency.json", {"efficiency": efficiency, "timing": payload["timing"]})
    print(
        f"TEST {label}: auc={ev['metrics'].get('auc')} "
        f"sens={ev['metrics'].get('sensitivity')} mcc={ev['metrics'].get('mcc')} "
        f"params_m={efficiency.get('total_params_m'):.2f} "
        f"ms/img={efficiency.get('inference_latency_ms_per_image'):.2f}"
    )
    return payload


def run_phase3(
    *,
    best_lr: float,
    best_roi: int,
    device: str | None = None,
    num_workers: int | None = None,
    smoke_test: bool = False,
    force: bool = False,
    progress_bar: bool = False,
    skip_gradcam: bool = False,
) -> Path:
    _ = best_lr, progress_bar  # locked for provenance; inference does not train
    set_seed(42)
    paths_cfg = load_yaml(WORK2_ROOT / "configs" / "paths.yaml")
    default_cfg = load_yaml(WORK2_ROOT / "configs" / "work2_default.yaml")
    results_root = resolve_from_work2(paths_cfg.get("results_dir", "results"))

    torch_device = torch.device(device if device else ("cuda" if torch.cuda.is_available() else "cpu"))
    workers = 0 if torch_device.type == "cpu" else (num_workers if num_workers is not None else 4)

    splits_dir = resolve_from_work2(paths_cfg["splits_dir"])
    test_df = load_split_csv(splits_dir / "work2_cbis_mass_test.csv")

    rows = []
    seen_config: set[str] = set()
    for job in _table8_jobs(best_roi):
        config_id = _resolve_config_id(job["model_key"], job.get("roi_size"), job.get("config_id_override"))
        if config_id in seen_config:
            # Same checkpoint used for EffB0 ROI-only and ROI branch only rows
            existing = results_root / config_id / "metrics_test.json"
            if existing.exists():
                payload = json.loads(existing.read_text(encoding="utf-8"))
                rows.append(_row_from_test_payload(job["label"], config_id, payload))
            continue
        seen_config.add(config_id)
        payload = evaluate_one(
            config_id=config_id,
            model_key=job["model_key"],
            roi_size=job.get("roi_size"),
            label=job["label"],
            paths_cfg=paths_cfg,
            default_cfg=default_cfg,
            device=torch_device,
            num_workers=workers,
            smoke_test=smoke_test,
            force=force,
        )
        if payload is None:
            continue
        rows.append(_row_from_test_payload(job["label"], config_id, payload))

    summary_dir = results_root / "_summary"
    summary_dir.mkdir(parents=True, exist_ok=True)
    table8_path = summary_dir / "table8_test_comparison.csv"
    table7_path = summary_dir / "table7_roi_size.csv"
    pd.DataFrame(rows).to_csv(table8_path, index=False)

    # Also evaluate ROI size models on test for Table 7 final numbers
    for size in (224, 299, 448, 598):
        cid = f"work2_roi_effb0_{size}"
        evaluate_one(
            config_id=cid,
            model_key=f"roi_effb0_{size}",
            roi_size=size,
            label=f"ROI EffB0 @{size}",
            paths_cfg=paths_cfg,
            default_cfg=default_cfg,
            device=torch_device,
            num_workers=workers,
            smoke_test=smoke_test,
            force=force,
        )
    # Refresh table7 from test
    table7 = []
    for size in (224, 299, 448, 598):
        p = results_root / f"work2_roi_effb0_{size}" / "metrics_test.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        m = payload.get("metrics_test", {})
        table7.append(
            {
                "Input size": f"{size}x{size}",
                "Acc": m.get("accuracy"),
                "Sens": m.get("sensitivity"),
                "Spec": m.get("specificity"),
                "F1": m.get("f1"),
                "MCC": m.get("mcc"),
                "AUC": m.get("auc"),
                "Time": payload.get("inference_seconds_per_image"),
            }
        )
    pd.DataFrame(table7).to_csv(table7_path, index=False)

    # Efficiency / timing summary across Table 8 models
    eff_rows = []
    for row in rows:
        eff_rows.append(
            {
                "Model": row.get("Model"),
                "config_id": row.get("config_id"),
                "total_params_m": row.get("total_params_m"),
                "trainable_params_m": row.get("trainable_params_m"),
                "checkpoint_size_mb": row.get("checkpoint_size_mb"),
                "flops_m": row.get("flops_m"),
                "latency_ms_per_image": row.get("latency_ms_per_image"),
                "Time_s_per_image": row.get("Time_s_per_image"),
                "train_seconds_total": row.get("train_seconds_total"),
                "val_seconds_total": row.get("val_seconds_total"),
                "epochs_completed": row.get("epochs_completed"),
                "best_epoch": row.get("best_epoch"),
            }
        )
    eff_path = summary_dir / "table_efficiency_timing.csv"
    pd.DataFrame(eff_rows).to_csv(eff_path, index=False)

    print(f"Wrote {table8_path}")
    print(f"Wrote {table7_path}")
    print(f"Wrote {eff_path}")

    # Auto figures for quick result inspection (Fig 3/4 + table bars)
    print("\n===== Figures (Stage E) =====")
    figure_jobs = []
    seen_fig = set()
    for job in _table8_jobs(best_roi):
        config_id = _resolve_config_id(job["model_key"], job.get("roi_size"), job.get("config_id_override"))
        if config_id in seen_fig:
            continue
        seen_fig.add(config_id)
        figure_jobs.append({"config_id": config_id, "label": job["label"]})
    try:
        generate_all_figures(
            results_root=results_root,
            splits_dir=splits_dir,
            best_roi=best_roi,
            table8_jobs=figure_jobs,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] figure generation failed: {exc}")

    # Grad-CAM for manuscript Figure 5 (proposed E4) + E1/E2 context
    if not skip_gradcam:
        print("\n===== Grad-CAM (Stage E) =====")
        gradcam_jobs = [
            {
                "config_id": f"work2_e4_attn_effb0_{best_roi}",
                "model_key": "e4_attn_effb0",
                "roi_size": best_roi,
            },
            {
                "config_id": "work2_e1_full_effb0",
                "model_key": "e1_full_effb0",
                "roi_size": None,
            },
            {
                "config_id": f"work2_roi_effb0_{best_roi}",
                "model_key": f"roi_effb0_{best_roi}" if best_roi in (224, 299, 448, 598) else "e2_roi_effb0",
                "roi_size": best_roi,
            },
        ]
        # If e4 was trained without size suffix (roi default path), try fallback
        e4_dir = results_root / f"work2_e4_attn_effb0_{best_roi}"
        if not (e4_dir / "best.ckpt").exists():
            alt = results_root / "work2_e4_attn_effb0"
            if (alt / "best.ckpt").exists():
                gradcam_jobs[0]["config_id"] = "work2_e4_attn_effb0"

        for job in gradcam_jobs:
            try:
                generate_gradcam_for_model(
                    config_id=job["config_id"],
                    model_key=job["model_key"],
                    roi_size=job["roi_size"],
                    test_df=test_df,
                    results_root=results_root,
                    device=torch_device,
                    max_per_class=1 if not smoke_test else 1,
                    force=force,
                )
            except Exception as exc:  # noqa: BLE001
                print(f"[warn] Grad-CAM failed for {job['config_id']}: {exc}")

    return summary_dir


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Work2 Phase 3 independent test")
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument("--skip-gradcam", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    locked = load_yaml(WORK2_ROOT / "configs" / "work2_locked.yaml")
    if not locked.get("locked") or locked.get("best_lr") is None or locked.get("best_roi_size") is None:
        raise SystemExit("configs/work2_locked.yaml is not filled. Run script_run_all.py through Stage B first.")
    run_phase3(
        best_lr=float(locked["best_lr"]),
        best_roi=int(locked["best_roi_size"]),
        device=args.device,
        num_workers=args.num_workers,
        smoke_test=args.smoke_test,
        force=args.force,
        progress_bar=args.progress_bar,
        skip_gradcam=args.skip_gradcam,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
