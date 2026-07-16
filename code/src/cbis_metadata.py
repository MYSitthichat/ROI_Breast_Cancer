"""Build CBIS-DDSM mass metadata from Kaggle JPEG release."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .paths import PROJECT_ROOT, to_project_relative
from .roi_crop import bbox_from_mask

PATHOLOGY_TO_LABEL = {
    "BENIGN": 0,
    "BENIGN_WITHOUT_CALLBACK": 0,
    "MALIGNANT": 1,
}


@dataclass
class MetadataScanResult:
    metadata: pd.DataFrame
    skipped: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _clean_csv_path(raw: str) -> str:
    return str(raw).replace("\\", "/").strip().strip('"').strip()


def _series_uid_from_case_path(dcm_path: str) -> str | None:
    """CSV path: CaseName / StudyUID / SeriesUID / file.dcm → SeriesUID (#2 UID)."""
    parts = [p for p in _clean_csv_path(dcm_path).split("/") if p]
    if len(parts) < 3:
        return None
    return parts[2]


def _case_name_from_path(dcm_path: str) -> str:
    parts = [p for p in _clean_csv_path(dcm_path).split("/") if p]
    return parts[0] if parts else ""


def _pick_jpeg_in_series(
    series_dir: Path,
    series_uid: str,
    dicom_info: pd.DataFrame,
    prefer_description: str,
) -> Path | None:
    """Pick a JPEG under jpeg/{SeriesUID}/ using dicom_info when available."""
    if not series_dir.is_dir():
        return None

    jpgs = sorted(series_dir.glob("*.jpg"))
    if not jpgs:
        return None

    info = dicom_info[dicom_info["SeriesInstanceUID"].astype(str) == str(series_uid)]
    if prefer_description and not info.empty:
        matched = info[info["SeriesDescription"].astype(str).str.strip() == prefer_description]
        for _, row in matched.iterrows():
            rel = str(row.get("image_path", "")).replace("\\", "/")
            name = Path(rel).name
            candidate = series_dir / name
            if candidate.is_file():
                return candidate
        # Some rows point at SeriesUID folder without exact filename — match by InstanceNumber suffix
        for _, row in matched.iterrows():
            inst = str(row.get("InstanceNumber", "")).strip()
            if not inst:
                continue
            for jpg in jpgs:
                if jpg.stem.startswith(f"{inst}-") or jpg.name.startswith(f"{inst}-"):
                    return jpg

    # Fallback: single file, or filename heuristic (mask often 2-*.jpg in Kaggle CBIS)
    if len(jpgs) == 1:
        return jpgs[0]
    if prefer_description == "ROI mask images":
        for jpg in jpgs:
            if jpg.name.startswith("2-"):
                return jpg
        return sorted(jpgs, key=lambda p: p.stat().st_size)[-1]
    if prefer_description == "cropped images":
        for jpg in jpgs:
            if jpg.name.startswith("1-"):
                return jpg
        return sorted(jpgs, key=lambda p: p.stat().st_size)[0]
    return jpgs[0]


def _load_dicom_info(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "SeriesInstanceUID" not in df.columns:
        raise ValueError(f"dicom_info missing SeriesInstanceUID: {path}")
    return df


def _read_mass_tables(train_csv: Path, test_csv: Path) -> pd.DataFrame:
    frames = []
    for split_name, path in (("kaggle_train", train_csv), ("kaggle_test", test_csv)):
        df = pd.read_csv(path)
        df["kaggle_official_split"] = split_name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def scan_cbis_mass_metadata(
    cbis_root: Path,
    mass_train_csv: Path,
    mass_test_csv: Path,
    dicom_info_csv: Path,
    jpeg_dir: Path,
    validate_images: bool = True,
) -> MetadataScanResult:
    """
    Build one row per mass abnormality with full image + ROI mask paths and bbox.
    """
    cases = _read_mass_tables(mass_train_csv, mass_test_csv)
    dicom_info = _load_dicom_info(dicom_info_csv)

    rows: list[dict] = []
    skipped: list[str] = []
    warnings: list[str] = []

    for idx, rec in cases.iterrows():
        patient_id = str(rec["patient_id"]).strip()
        pathology_original = str(rec["pathology"]).strip().upper()
        label = PATHOLOGY_TO_LABEL.get(pathology_original)
        if label is None:
            skipped.append(f"row={idx} patient={patient_id}: unknown pathology '{pathology_original}'")
            continue

        full_csv = str(rec["image file path"])
        roi_csv = str(rec["ROI mask file path"])
        crop_csv = str(rec.get("cropped image file path", ""))

        full_uid = _series_uid_from_case_path(full_csv)
        roi_uid = _series_uid_from_case_path(roi_csv)
        crop_uid = _series_uid_from_case_path(crop_csv) if crop_csv else None

        if not full_uid or not roi_uid:
            skipped.append(f"row={idx} patient={patient_id}: cannot parse Series UID from CSV paths")
            continue

        full_dir = jpeg_dir / full_uid
        roi_dir = jpeg_dir / roi_uid

        full_path = _pick_jpeg_in_series(full_dir, full_uid, dicom_info, "full mammogram images")
        roi_path = _pick_jpeg_in_series(roi_dir, roi_uid, dicom_info, "ROI mask images")
        crop_path = None
        if crop_uid:
            crop_path = _pick_jpeg_in_series(jpeg_dir / crop_uid, crop_uid, dicom_info, "cropped images")

        if full_path is None or roi_path is None:
            skipped.append(
                f"row={idx} patient={patient_id}: missing jpeg "
                f"(full_uid={full_uid} exists={full_dir.is_dir()}, "
                f"roi_uid={roi_uid} exists={roi_dir.is_dir()})"
            )
            continue

        case_id = _case_name_from_path(roi_csv) or _case_name_from_path(full_csv)
        view = str(rec.get("image view", "")).strip()
        breast_side = str(rec.get("left or right breast", "")).strip()
        abnormality_id = int(rec.get("abnormality id", 1))

        bbox_xmin = bbox_ymin = bbox_xmax = bbox_ymax = ""
        lesion_cx = lesion_cy = ""
        image_w = image_h = ""
        crop_size = ""

        try:
            with Image.open(roi_path) as mask_im:
                mask_im = mask_im.convert("L")
                mask_arr = np.array(mask_im)
                mask_w, mask_h = mask_im.size

            with Image.open(full_path) as full_im:
                image_w, image_h = full_im.size

            bbox = bbox_from_mask(mask_arr)
            if bbox is None or bbox.is_empty:
                skipped.append(f"row={idx} patient={patient_id} case={case_id}: empty ROI mask bbox")
                continue

            # Scale bbox into full-image coordinates when mask geometry differs
            if (mask_w, mask_h) != (image_w, image_h):
                sx = image_w / float(mask_w)
                sy = image_h / float(mask_h)
                bbox = type(bbox)(
                    xmin=int(round(bbox.xmin * sx)),
                    ymin=int(round(bbox.ymin * sy)),
                    xmax=int(round(bbox.xmax * sx)),
                    ymax=int(round(bbox.ymax * sy)),
                )
                # Clamp to image bounds
                bbox = type(bbox)(
                    xmin=max(0, min(bbox.xmin, image_w - 1)),
                    ymin=max(0, min(bbox.ymin, image_h - 1)),
                    xmax=max(1, min(bbox.xmax, image_w)),
                    ymax=max(1, min(bbox.ymax, image_h)),
                )
                warnings.append(
                    f"row={idx} patient={patient_id} case={case_id}: "
                    f"mask size {mask_w}x{mask_h} != full {image_w}x{image_h}; bbox scaled"
                )

            if bbox.is_empty:
                skipped.append(f"row={idx} patient={patient_id} case={case_id}: empty bbox after scale")
                continue

            bbox_xmin, bbox_ymin, bbox_xmax, bbox_ymax = bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax
            lesion_cx, lesion_cy = bbox.center
            crop_size = int(max(bbox.width, bbox.height))

            if validate_images:
                with Image.open(full_path) as im:
                    im.verify()
                with Image.open(roi_path) as im:
                    im.verify()
        except Exception as exc:  # noqa: BLE001 — log and skip bad records
            skipped.append(f"row={idx} patient={patient_id} case={case_id}: {type(exc).__name__}: {exc}")
            continue

        rows.append(
            {
                "patient_id": patient_id,
                "case_id": case_id,
                "abnormality_id": abnormality_id,
                "full_image_path": to_project_relative(full_path),
                "roi_mask_path": to_project_relative(roi_path),
                "cropped_image_path": to_project_relative(crop_path) if crop_path else "",
                "view": view,
                "breast_side": breast_side,
                "pathology_original": pathology_original,
                "label": int(label),
                "bbox_xmin": int(bbox_xmin),
                "bbox_ymin": int(bbox_ymin),
                "bbox_xmax": int(bbox_xmax),
                "bbox_ymax": int(bbox_ymax),
                "lesion_center_x": float(lesion_cx),
                "lesion_center_y": float(lesion_cy),
                "crop_size": int(crop_size),
                "image_width": int(image_w),
                "image_height": int(image_h),
                "full_series_uid": full_uid,
                "roi_series_uid": roi_uid,
                "kaggle_official_split": rec["kaggle_official_split"],
                "split": "",
                "source_dataset": "CBIS-DDSM-mass-kaggle-jpeg",
            }
        )

    meta = pd.DataFrame(rows)
    if not meta.empty:
        # Stable unique key per lesion record
        meta.insert(
            0,
            "record_id",
            meta.apply(
                lambda r: f"{r['case_id']}_abn{r['abnormality_id']}",
                axis=1,
            ),
        )
        dup = meta["record_id"].duplicated(keep=False)
        if dup.any():
            warnings.append(f"duplicate record_id count={int(dup.sum())}")

    return MetadataScanResult(metadata=meta, skipped=skipped, warnings=warnings)


def metadata_summary(df: pd.DataFrame) -> dict:
    return {
        "n_records": int(len(df)),
        "n_patients": int(df["patient_id"].nunique()) if len(df) else 0,
        "n_benign": int((df["label"] == 0).sum()) if len(df) else 0,
        "n_malignant": int((df["label"] == 1).sum()) if len(df) else 0,
        "n_size_mismatch_warnings_hint": "see phase1 log warnings",
    }
