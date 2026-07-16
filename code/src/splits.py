"""Patient-level 80/10/10 split for CBIS-DDSM mass (seed=42)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def _patient_labels(metadata: pd.DataFrame) -> pd.DataFrame:
    """One row per patient; malignant if any lesion is malignant."""
    patients = (
        metadata.groupby("patient_id")
        .agg(
            n_records=("record_id", "count"),
            n_malignant=("label", lambda s: int((s == 1).sum())),
            n_benign=("label", lambda s: int((s == 0).sum())),
        )
        .reset_index()
    )
    patients["patient_label"] = (patients["n_malignant"] > 0).astype(int)
    return patients


def create_patient_split(
    metadata: pd.DataFrame,
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1")

    patients = _patient_labels(metadata)
    ids = patients["patient_id"].to_numpy()
    labels = patients["patient_label"].to_numpy()

    try:
        train_ids, temp_ids, train_y, temp_y = train_test_split(
            ids,
            labels,
            test_size=(val_ratio + test_ratio),
            random_state=seed,
            stratify=labels,
        )
    except ValueError:
        train_ids, temp_ids, train_y, temp_y = train_test_split(
            ids,
            labels,
            test_size=(val_ratio + test_ratio),
            random_state=seed,
            shuffle=True,
        )

    relative_test = test_ratio / (val_ratio + test_ratio)
    try:
        val_ids, test_ids = train_test_split(
            temp_ids,
            test_size=relative_test,
            random_state=seed,
            stratify=temp_y,
        )
    except ValueError:
        val_ids, test_ids = train_test_split(
            temp_ids,
            test_size=relative_test,
            random_state=seed,
            shuffle=True,
        )

    train_set, val_set, test_set = set(train_ids), set(val_ids), set(test_ids)
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)

    out = metadata.copy()

    def assign(pid: str) -> str:
        if pid in train_set:
            return "train"
        if pid in val_set:
            return "validation"
        if pid in test_set:
            return "test"
        raise KeyError(f"patient_id not assigned: {pid}")

    out["split"] = out["patient_id"].map(assign)
    return out


def assert_no_patient_leakage(df: pd.DataFrame) -> None:
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        pa = set(df.loc[df["split"] == a, "patient_id"])
        pb = set(df.loc[df["split"] == b, "patient_id"])
        overlap = pa & pb
        if overlap:
            raise AssertionError(f"patient overlap {a}/{b}: {sorted(overlap)[:5]}")


def split_summary(df: pd.DataFrame) -> list[dict]:
    rows = []
    for subset in ("train", "validation", "test"):
        sub = df[df["split"] == subset]
        rows.append(
            {
                "subset": subset,
                "n_patients": int(sub["patient_id"].nunique()),
                "n_records": int(len(sub)),
                "n_benign": int((sub["label"] == 0).sum()),
                "n_malignant": int((sub["label"] == 1).sum()),
            }
        )
    return rows


def save_split_csvs(df: pd.DataFrame, splits_dir: Path) -> dict[str, Path]:
    splits_dir.mkdir(parents=True, exist_ok=True)
    mapping = {
        "train": splits_dir / "work2_cbis_mass_train.csv",
        "validation": splits_dir / "work2_cbis_mass_validation.csv",
        "test": splits_dir / "work2_cbis_mass_test.csv",
    }
    for subset, path in mapping.items():
        df[df["split"] == subset].to_csv(path, index=False)
    return mapping
