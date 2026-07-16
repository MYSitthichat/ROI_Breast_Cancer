#!/usr/bin/env python3
"""Phase 2 — Train one work2 config (ROI baselines / E1–E4)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.datasets import MammogramDataset, load_split_csv
from src.models.registry import MODEL_REGISTRY, all_model_keys, build_model
from src.paths import WORK2_ROOT, load_yaml, resolve_from_work2
from src.train.trainer import Trainer, evaluate_predictions, save_metrics_json
from src.utils.efficiency import build_efficiency_profile
from src.utils.seed import set_seed


ARTIFACTS = (
    "best.ckpt",
    "metrics_val.json",
    "train_history.csv",
    "config_resolved.json",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Work2 Phase 2 training")
    p.add_argument("--model", default="roi_effb0_224", help=f"Model key or 'all'. Keys: {all_model_keys()}")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--roi-size", type=int, default=None, help="Override ROI input size")
    p.add_argument("--smoke-test", action="store_true", help="Few batches/epochs for pipeline check")
    p.add_argument("--resume", action="store_true", help="Skip if artifacts already exist")
    p.add_argument("--device", default=None, help="cuda or cpu")
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args()


def is_complete(out_dir: Path) -> bool:
    return all((out_dir / name).exists() for name in ARTIFACTS)


def run_one(model_key: str, args: argparse.Namespace, paths_cfg: dict, default_cfg: dict) -> None:
    set_seed(int(default_cfg.get("random_seed", 42)))
    model, spec = build_model(model_key, pretrained=args.pretrained, roi_size=args.roi_size)

    out_dir = resolve_from_work2(paths_cfg.get("results_dir", "results")) / spec.config_id
    if args.resume and is_complete(out_dir):
        print(f"[skip] {spec.config_id} already complete")
        return

    device = torch.device(args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Device: {device} | {model_key} -> {spec.config_id} | mode={spec.mode}")

    splits_dir = resolve_from_work2(paths_cfg["splits_dir"])
    train_df = load_split_csv(splits_dir / "work2_cbis_mass_train.csv")
    val_df = load_split_csv(splits_dir / "work2_cbis_mass_validation.csv")

    train_ds = MammogramDataset(
        train_df,
        mode=spec.mode,
        full_size=spec.full_size,
        roi_size=spec.roi_size,
        train=True,
    )
    val_ds = MammogramDataset(
        val_df,
        mode=spec.mode,
        full_size=spec.full_size,
        roi_size=spec.roi_size,
        train=False,
    )

    train_cfg = default_cfg.get("training", {})
    batch_size = args.batch_size or int(train_cfg.get("batch_size", 16))
    if args.smoke_test:
        batch_size = min(batch_size, 4)
    num_workers = args.num_workers
    if num_workers is None:
        # Windows + CUDA: start conservative to avoid DataLoader worker hangs
        if device.type == "cpu":
            num_workers = 0
        elif sys.platform.startswith("win"):
            num_workers = min(2, int(train_cfg.get("num_workers", 4)))
        else:
            num_workers = int(train_cfg.get("num_workers", 4))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    lr = args.lr if args.lr is not None else float(train_cfg.get("learning_rate_candidates", [1e-4])[1])
    max_epochs = args.epochs if args.epochs is not None else int(train_cfg.get("max_epochs", 50))
    patience = int(train_cfg.get("early_stopping_patience", 10))
    max_train_batches = 8 if args.smoke_test else None
    max_val_batches = 4 if args.smoke_test else None
    if args.smoke_test:
        max_epochs = min(max_epochs, 2)
        patience = 2

    resolved = {
        "model_key": model_key,
        "config_id": spec.config_id,
        "mode": spec.mode,
        "backbone": spec.backbone,
        "full_size": spec.full_size,
        "roi_size": spec.roi_size,
        "batch_size": batch_size,
        "lr": lr,
        "max_epochs": max_epochs,
        "patience": patience,
        "smoke_test": args.smoke_test,
        "device": str(device),
        "pretrained": args.pretrained,
        "seed": int(default_cfg.get("random_seed", 42)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_resolved.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")

    trainer = Trainer(
        model=model,
        device=device,
        train_loader=train_loader,
        val_loader=val_loader,
        lr=lr,
        max_epochs=max_epochs,
        patience=patience,
        max_train_batches=max_train_batches,
        max_val_batches=max_val_batches,
        show_progress=args.progress_bar,
        train_labels=train_df["label"].to_numpy(),
    )

    t0 = time.time()
    fit_info = trainer.fit()
    trainer.save_checkpoint(out_dir / "best.ckpt")
    trainer.save_history(out_dir / "train_history.csv")

    val_pred, val_timing = trainer.predict_loader(val_loader, max_batches=max_val_batches)
    val_pred.to_csv(out_dir / "val_predictions.csv", index=False)
    val_eval = evaluate_predictions(val_pred)
    val_eval["roc_df"].to_csv(out_dir / "roc_val.csv", index=False)

    efficiency = build_efficiency_profile(
        trainer.model,
        config_id=spec.config_id,
        mode=spec.mode,
        full_size=spec.full_size,
        roi_size=spec.roi_size,
        device=device,
        checkpoint_path=out_dir / "best.ckpt",
        batch_size=1,
    )
    timing = {
        "fit": fit_info,
        "val_infer": val_timing,
        "wall_seconds_phase2": time.time() - t0,
    }
    save_metrics_json(out_dir / "efficiency.json", {"efficiency": efficiency, "timing": timing})

    payload = {
        "config_id": spec.config_id,
        "metrics_val": val_eval["metrics"],
        "best_val_loss": trainer.best_val_loss,
        "fit": fit_info,
        "timing": timing,
        "efficiency": efficiency,
        "wall_seconds": time.time() - t0,
        "resolved": resolved,
    }
    save_metrics_json(out_dir / "metrics_val.json", payload)
    print(f"Saved -> {out_dir}")
    print(
        f"val_auc={val_eval['metrics'].get('auc')} val_mcc={val_eval['metrics'].get('mcc')} "
        f"params_m={efficiency.get('total_params_m'):.2f} "
        f"train_s={fit_info.get('train_seconds_total'):.1f} val_s={fit_info.get('val_seconds_total'):.1f}"
    )


def main() -> int:
    args = parse_args()
    paths_cfg = load_yaml(WORK2_ROOT / "configs" / "paths.yaml")
    default_cfg = load_yaml(WORK2_ROOT / "configs" / "work2_default.yaml")

    keys = all_model_keys() if args.model.lower() == "all" else [args.model]
    for key in keys:
        if key not in MODEL_REGISTRY and args.model.lower() != "all":
            raise SystemExit(f"Unknown model key: {key}")
        run_one(key, args, paths_cfg, default_cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
