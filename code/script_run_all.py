#!/usr/bin/env python3
"""
Run recommended Draft-2 pipeline end-to-end: Stages A -> E.

A  LR sweep (auto-lock best_lr by lowest val loss)
B  ROI size ablation (auto-lock best_roi by val AUC / MCC / Sens)
C  ROI baselines
D  E1 / E3 / E4  (E2 = ROI ablation winner)
E  Independent test once + summary tables (Phase 3)

Resume-friendly: skips completed train configs; Stage E skips models that
already have metrics_test.json unless --force-test.

Example (RTX 3080):
  python script_run_all.py --progress-bar
  python script_run_all.py --smoke-test   # pipeline check only
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path

import yaml

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from script_phase2_train import is_complete, run_one
from script_phase3_eval import run_phase3
from src.paths import WORK2_ROOT, load_yaml, resolve_from_work2


ROI_MODELS = {
    224: "roi_effb0_224",
    299: "roi_effb0_299",
    448: "roi_effb0_448",
    598: "roi_effb0_598",
}
LR_CANDIDATES = [1e-3, 1e-4, 1e-5]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Work2 run-all Stages A-E")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--progress-bar", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    p.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force-test", action="store_true", help="Re-run Phase 3 even if metrics_test exists")
    p.add_argument("--skip-gradcam", action="store_true", help="Skip Grad-CAM in Stage E")
    p.add_argument(
        "--stop-after",
        choices=["A", "B", "C", "D", "E"],
        default="E",
        help="Stop after this stage (default: run through E)",
    )
    return p.parse_args()


def _batch_for_roi(default_cfg: dict, roi_size: int, dual: bool = False) -> int:
    train_cfg = default_cfg.get("training", {})
    if dual:
        return int(train_cfg.get("batch_size_dual_224", 16) if roi_size <= 224 else 8)
    by = train_cfg.get("batch_size_by_roi") or {}
    if roi_size in by:
        return int(by[roi_size])
    if str(roi_size) in by:
        return int(by[str(roi_size)])
    return int(train_cfg.get("batch_size", 16))


def _train_args(base: argparse.Namespace, *, model: str, lr: float, batch_size: int, roi_size: int | None, resume: bool) -> Namespace:
    return Namespace(
        model=model,
        epochs=base.epochs,
        batch_size=batch_size,
        lr=lr,
        roi_size=roi_size,
        smoke_test=base.smoke_test,
        resume=resume,
        device=base.device,
        progress_bar=base.progress_bar,
        num_workers=base.num_workers,
        pretrained=base.pretrained,
    )


def _read_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _pick_best_lr(lr_dir: Path) -> tuple[float, dict]:
    best_lr = None
    best_loss = math.inf
    best_payload = {}
    for lr in LR_CANDIDATES:
        tag = f"lr_{lr:.0e}".replace("e-0", "e-").replace("e+0", "e+")
        # normalize tags we write: lr_1e-3, lr_1e-4, lr_1e-5
        if lr == 1e-3:
            tag = "lr_1e-3"
        elif lr == 1e-4:
            tag = "lr_1e-4"
        else:
            tag = "lr_1e-5"
        metrics_path = lr_dir / tag / "metrics_val.json"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing LR sweep metrics: {metrics_path}")
        payload = _read_metrics(metrics_path)
        loss = float(payload.get("best_val_loss", math.inf))
        if loss < best_loss:
            best_loss = loss
            best_lr = lr
            best_payload = payload
    assert best_lr is not None
    return best_lr, best_payload


def _score_roi(payload: dict) -> tuple[float, float, float]:
    m = payload.get("metrics_val", {})
    auc = float(m.get("auc") or float("nan"))
    mcc = float(m.get("mcc") or 0.0)
    sens = float(m.get("sensitivity") or 0.0)
    if math.isnan(auc):
        auc = -1.0
    return (auc, mcc, sens)


def _pick_best_roi(results_root: Path) -> tuple[int, dict]:
    best_size = None
    best_score = (-1.0, -1.0, -1.0)
    best_payload = {}
    for size, key in ROI_MODELS.items():
        path = results_root / f"work2_roi_effb0_{size}" / "metrics_val.json"
        if not path.exists():
            raise FileNotFoundError(f"Missing ROI ablation metrics: {path}")
        payload = _read_metrics(path)
        score = _score_roi(payload)
        if score > best_score:
            best_score = score
            best_size = size
            best_payload = payload
    assert best_size is not None
    return best_size, best_payload


def _write_locked(path: Path, best_lr: float, best_roi: int | None, notes: str) -> None:
    data = {
        "locked": best_lr is not None and best_roi is not None,
        "random_seed": 42,
        "best_lr": best_lr,
        "best_roi_size": best_roi,
        "selection_rule": (
            "LR: lowest best_val_loss on EffB0 ROI@224; "
            "ROI size: highest val AUC then MCC then Sensitivity"
        ),
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "notes": notes,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


def stage_a(args: argparse.Namespace, paths_cfg: dict, default_cfg: dict, results_root: Path) -> float:
    print("\n===== STAGE A: LR sweep =====")
    lr_dir = results_root / "lr_sweep"
    lr_dir.mkdir(parents=True, exist_ok=True)
    out = results_root / "work2_roi_effb0_224"
    bs = _batch_for_roi(default_cfg, 224)

    for lr in LR_CANDIDATES:
        if lr == 1e-3:
            tag = "lr_1e-3"
        elif lr == 1e-4:
            tag = "lr_1e-4"
        else:
            tag = "lr_1e-5"
        dst = lr_dir / tag
        if is_complete(dst):
            print(f"[skip] LR sweep {tag} already complete")
            continue
        if out.exists():
            shutil.rmtree(out)
        run_one(
            "roi_effb0_224",
            _train_args(args, model="roi_effb0_224", lr=lr, batch_size=bs, roi_size=None, resume=False),
            paths_cfg,
            default_cfg,
        )
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(out, dst)
        print(f"Copied LR result -> {dst}")

    best_lr, payload = _pick_best_lr(lr_dir)
    print(f"AUTO-LOCK best_lr={best_lr} (val_loss={payload.get('best_val_loss')})")

    # Sync best LR checkpoint into work2_roi_effb0_224 so Stage B does not
    # resume the last sweep LR (often 1e-5) by mistake.
    if best_lr == 1e-3:
        best_tag = "lr_1e-3"
    elif best_lr == 1e-4:
        best_tag = "lr_1e-4"
    else:
        best_tag = "lr_1e-5"
    best_src = lr_dir / best_tag
    if best_src.exists():
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(best_src, out)
        print(f"Synced best LR run -> {out} (from {best_tag})")
    return best_lr


def _force_retrain_if_lr_mismatch(out_dir: Path, best_lr: float) -> bool:
    """Delete incomplete/wrong-LR runs so --resume cannot reuse them."""
    cfg_path = out_dir / "config_resolved.json"
    if not cfg_path.exists():
        return False
    try:
        prev_lr = float(json.loads(cfg_path.read_text(encoding="utf-8")).get("lr"))
        if not math.isclose(prev_lr, float(best_lr), rel_tol=0.0, abs_tol=1e-12):
            print(f"[retrain] {out_dir.name}: lr {prev_lr} != best_lr {best_lr}")
            shutil.rmtree(out_dir)
            return True
    except Exception:
        return False
    return False


def stage_b(args: argparse.Namespace, paths_cfg: dict, default_cfg: dict, results_root: Path, best_lr: float) -> int:
    print("\n===== STAGE B: ROI size ablation =====")
    for size, model_key in ROI_MODELS.items():
        bs = _batch_for_roi(default_cfg, size)
        out = results_root / f"work2_roi_effb0_{size}"
        force = _force_retrain_if_lr_mismatch(out, best_lr)
        run_one(
            model_key,
            _train_args(
                args,
                model=model_key,
                lr=best_lr,
                batch_size=bs,
                roi_size=None,
                resume=(not force),
            ),
            paths_cfg,
            default_cfg,
        )
    best_roi, payload = _pick_best_roi(results_root)
    m = payload.get("metrics_val", {})
    print(
        f"AUTO-LOCK best_roi={best_roi} "
        f"(auc={m.get('auc')} mcc={m.get('mcc')} sens={m.get('sensitivity')})"
    )
    return best_roi


def stage_c(args: argparse.Namespace, paths_cfg: dict, default_cfg: dict, best_lr: float, best_roi: int) -> None:
    print("\n===== STAGE C: ROI baselines =====")
    from src.models.registry import build_model

    bs = _batch_for_roi(default_cfg, best_roi)
    results_root = resolve_from_work2("results")
    for model_key, batch in (
        ("base_resnet50", min(bs, 16)),
        ("base_densenet121", min(bs, 16)),
        ("base_mobilenetv2", bs),
    ):
        _, spec = build_model(model_key, pretrained=False, roi_size=best_roi)
        force = _force_retrain_if_lr_mismatch(results_root / spec.config_id, best_lr)
        run_one(
            model_key,
            _train_args(
                args,
                model=model_key,
                lr=best_lr,
                batch_size=batch,
                roi_size=best_roi,
                resume=(not force),
            ),
            paths_cfg,
            default_cfg,
        )


def stage_d(args: argparse.Namespace, paths_cfg: dict, default_cfg: dict, best_lr: float, best_roi: int) -> None:
    print("\n===== STAGE D: E1 / E3 / E4 =====")
    from src.models.registry import build_model

    # E2 is the ROI ablation winner folder work2_roi_effb0_{best_roi}
    full_bs = int(default_cfg.get("training", {}).get("batch_size_full_448", 16))
    dual_bs = _batch_for_roi(default_cfg, best_roi, dual=True)
    results_root = resolve_from_work2("results")
    jobs = [
        ("e1_full_effb0", full_bs, None),
        ("e3_concat_effb0", dual_bs, best_roi),
        ("e4_attn_effb0", dual_bs, best_roi),
    ]
    for model_key, batch, roi_size in jobs:
        _, spec = build_model(model_key, pretrained=False, roi_size=roi_size)
        force = _force_retrain_if_lr_mismatch(results_root / spec.config_id, best_lr)
        run_one(
            model_key,
            _train_args(
                args,
                model=model_key,
                lr=best_lr,
                batch_size=batch,
                roi_size=roi_size,
                resume=(not force),
            ),
            paths_cfg,
            default_cfg,
        )


def main() -> int:
    args = parse_args()
    paths_cfg = load_yaml(WORK2_ROOT / "configs" / "paths.yaml")
    default_cfg = load_yaml(WORK2_ROOT / "configs" / "work2_default.yaml")
    results_root = resolve_from_work2(paths_cfg.get("results_dir", "results"))
    results_root.mkdir(parents=True, exist_ok=True)
    locked_path = WORK2_ROOT / "configs" / "work2_locked.yaml"

    order = ["A", "B", "C", "D", "E"]
    stop = args.stop_after

    best_lr = None
    best_roi = None

    # Resume locks if present
    if locked_path.exists():
        locked = load_yaml(locked_path)
        if locked.get("best_lr") is not None:
            best_lr = float(locked["best_lr"])
        if locked.get("best_roi_size") is not None:
            best_roi = int(locked["best_roi_size"])

    if "A" in order[: order.index(stop) + 1]:
        best_lr = stage_a(args, paths_cfg, default_cfg, results_root)
        _write_locked(
            locked_path,
            best_lr,
            best_roi,  # may be None until Stage B
            notes="Stage A complete; ROI pending" if stop == "A" else "",
        )
        if stop == "A":
            return 0

    if best_lr is None:
        best_lr, _ = _pick_best_lr(results_root / "lr_sweep")

    if "B" in order[: order.index(stop) + 1]:
        best_roi = stage_b(args, paths_cfg, default_cfg, results_root, best_lr)
        _write_locked(locked_path, best_lr, best_roi, notes="Stage B complete; ready for C/D/E")
        if stop == "B":
            return 0

    if best_roi is None:
        best_roi, _ = _pick_best_roi(results_root)

    _write_locked(locked_path, best_lr, best_roi, notes="Auto-locked for Stages C-E")

    if "C" in order[: order.index(stop) + 1]:
        stage_c(args, paths_cfg, default_cfg, best_lr, best_roi)
        if stop == "C":
            return 0

    if "D" in order[: order.index(stop) + 1]:
        stage_d(args, paths_cfg, default_cfg, best_lr, best_roi)
        if stop == "D":
            return 0

    if "E" in order[: order.index(stop) + 1]:
        print("\n===== STAGE E: Independent test (once) =====")
        run_phase3(
            best_lr=best_lr,
            best_roi=best_roi,
            device=args.device,
            num_workers=args.num_workers,
            smoke_test=args.smoke_test,
            force=args.force_test,
            progress_bar=args.progress_bar,
            skip_gradcam=args.skip_gradcam,
        )

    print("\nAll requested stages finished.")
    print(f"Locked config: {locked_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
