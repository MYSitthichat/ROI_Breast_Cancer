#!/usr/bin/env python3
"""
Phase 1 — Build CBIS-DDSM mass metadata and patient-level 80/10/10 split.

Does NOT train models or copy images.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from src.cbis_metadata import metadata_summary, scan_cbis_mass_metadata
from src.paths import WORK2_ROOT, load_yaml, resolve_from_work2
from src.splits import assert_no_patient_leakage, create_patient_split, save_split_csvs, split_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Work2 Phase 1: CBIS mass metadata + patient split")
    parser.add_argument(
        "--config",
        type=Path,
        default=WORK2_ROOT / "configs" / "paths.yaml",
        help="Path to paths.yaml",
    )
    parser.add_argument(
        "--default-config",
        type=Path,
        default=WORK2_ROOT / "configs" / "work2_default.yaml",
        help="Path to work2_default.yaml",
    )
    parser.add_argument(
        "--skip-image-validation",
        action="store_true",
        help="Skip PIL verify (faster; not recommended for final run)",
    )
    return parser.parse_args()


def write_lines(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    args = parse_args()
    cfg = load_yaml(args.config)
    default_cfg = load_yaml(args.default_config)

    seed = int(default_cfg.get("random_seed", 42))
    split_cfg = default_cfg.get("split", {})
    train_ratio = float(split_cfg.get("train_ratio", 0.80))
    val_ratio = float(split_cfg.get("val_ratio", 0.10))
    test_ratio = float(split_cfg.get("test_ratio", 0.10))
    validate_images = not args.skip_image_validation

    metadata_dir = resolve_from_work2(cfg["metadata_dir"])
    splits_dir = resolve_from_work2(cfg["splits_dir"])
    logs_dir = resolve_from_work2(cfg["logs_dir"])
    metadata_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    cbis_root = resolve_from_work2(cfg["cbis_root"])
    jpeg_dir = cbis_root / cfg["cbis_jpeg_dir"]
    mass_train = cbis_root / cfg["cbis_mass_train_csv"]
    mass_test = cbis_root / cfg["cbis_mass_test_csv"]
    dicom_info = cbis_root / cfg["cbis_dicom_info"]

    report: list[str] = []
    report.append("Work2 Phase 1 Report")
    report.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    report.append(f"WORK2_ROOT: {WORK2_ROOT}")
    report.append(f"cbis_root: {cbis_root}")
    report.append("Image source: Kaggle JPEG conversion of CBIS-DDSM")
    report.append("Split unit: patient_id (patient-level)")
    report.append(f"seed: {seed}")
    report.append(f"validate_images: {validate_images}")
    report.append("NOTE: Ignoring Kaggle official train/test assignment for evaluation.")
    report.append("      Re-splitting all mass records by patient_id.")
    report.append("")

    for required in (cbis_root, jpeg_dir, mass_train, mass_test, dicom_info):
        if not required.exists():
            report.append(f"ERROR: missing path: {required}")
            write_lines(logs_dir / "phase1_report.txt", report)
            print("\n".join(report))
            return 1

    result = scan_cbis_mass_metadata(
        cbis_root=cbis_root,
        mass_train_csv=mass_train,
        mass_test_csv=mass_test,
        dicom_info_csv=dicom_info,
        jpeg_dir=jpeg_dir,
        validate_images=validate_images,
    )

    meta_out = metadata_dir / "cbis_ddsm_mass_metadata.csv"
    # split column filled after split; write intermediate then overwrite with split
    result.metadata.to_csv(meta_out, index=False)

    summary = metadata_summary(result.metadata)
    report.append("=== Metadata ===")
    report.append(f"metadata: {meta_out}")
    report.append(f"n_records: {summary['n_records']}")
    report.append(f"n_patients: {summary['n_patients']}")
    report.append(f"n_benign: {summary['n_benign']}")
    report.append(f"n_malignant: {summary['n_malignant']}")
    report.append(f"skipped: {len(result.skipped)}")
    report.append(f"warnings: {len(result.warnings)}")
    report.append("")

    if result.skipped:
        write_lines(logs_dir / "phase1_skipped.log", result.skipped)
        report.append(f"skipped log: {logs_dir / 'phase1_skipped.log'}")
    if result.warnings:
        write_lines(logs_dir / "phase1_warnings.log", result.warnings)
        report.append(f"warnings log: {logs_dir / 'phase1_warnings.log'}")

    if result.metadata.empty:
        report.append("ERROR: no usable mass records")
        write_lines(logs_dir / "phase1_report.txt", report)
        print("\n".join(report))
        return 1

    split_df = create_patient_split(
        result.metadata,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    assert_no_patient_leakage(split_df)
    split_df.to_csv(meta_out, index=False)
    written = save_split_csvs(split_df, splits_dir)

    report.append("=== Patient-level split ===")
    report.append(f"ratios: train={train_ratio}, val={val_ratio}, test={test_ratio}")
    for row in split_summary(split_df):
        report.append(
            f"{row['subset']}: patients={row['n_patients']} records={row['n_records']} "
            f"benign={row['n_benign']} malignant={row['n_malignant']}"
        )
    for name, path in written.items():
        report.append(f"split file [{name}]: {path}")
    report.append("")
    report.append("Phase 1 completed successfully.")

    write_lines(logs_dir / "phase1_report.txt", report)
    print("\n".join(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
