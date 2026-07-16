"""Auto-generate manuscript-oriented figures after Phase 3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _safe_float(x, default: float = float("nan")) -> float:
    try:
        v = float(x)
        if np.isnan(v):
            return default
        return v
    except (TypeError, ValueError):
        return default


def write_table2_summary(splits_dir: Path, out_csv: Path) -> pd.DataFrame:
    rows = []
    for subset, fname in (
        ("Training", "work2_cbis_mass_train.csv"),
        ("Validation", "work2_cbis_mass_validation.csv"),
        ("Testing", "work2_cbis_mass_test.csv"),
    ):
        path = splits_dir / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        n_benign = int((df["label"] == 0).sum())
        n_mal = int((df["label"] == 1).sum())
        rows.append(
            {
                "Subset": subset,
                "Benign cases": n_benign,
                "Malignant cases": n_mal,
                "Total cases": int(len(df)),
                "Patients": int(df["patient_id"].nunique()),
            }
        )
    out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def plot_table2_bars(table2: pd.DataFrame, out_png: Path) -> None:
    import matplotlib.pyplot as plt

    if table2.empty:
        return
    x = np.arange(len(table2))
    width = 0.35
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(x - width / 2, table2["Benign cases"], width, label="Benign", color="#4C78A8")
    ax.bar(x + width / 2, table2["Malignant cases"], width, label="Malignant", color="#E45756")
    ax.set_xticks(x)
    ax.set_xticklabels(table2["Subset"])
    ax.set_ylabel("Number of lesion records")
    ax.set_title("Dataset summary (patient-level split)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_roc_comparison(
    results_root: Path,
    jobs: list[dict],
    out_png: Path,
) -> None:
    """Figure 3-style multi-model ROC from test_predictions.csv."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, roc_curve

    fig, ax = plt.subplots(figsize=(7.2, 6.0))
    plotted = 0
    for job in jobs:
        config_id = job["config_id"]
        label = job["label"]
        pred_path = results_root / config_id / "test_predictions.csv"
        if not pred_path.exists():
            continue
        df = pd.read_csv(pred_path)
        if df["y_true"].nunique() < 2:
            continue
        fpr, tpr, _ = roc_curve(df["y_true"].to_numpy(), df["y_prob"].to_numpy())
        score = auc(fpr, tpr)
        ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC={score:.3f})")
        plotted += 1

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC curve comparison (independent test)")
    if plotted:
        ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    results_root: Path,
    config_id: str,
    out_png: Path,
    title: str = "Confusion matrix (proposed model)",
) -> None:
    """Figure 4-style 2x2 confusion matrix from metrics_test or predictions."""
    import matplotlib.pyplot as plt

    metrics_path = results_root / config_id / "metrics_test.json"
    pred_path = results_root / config_id / "test_predictions.csv"
    tp = tn = fp = fn = None
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8")).get("metrics_test", {})
        tp, tn, fp, fn = m.get("tp"), m.get("tn"), m.get("fp"), m.get("fn")
    if None in (tp, tn, fp, fn) and pred_path.exists():
        df = pd.read_csv(pred_path)
        yt = df["y_true"].to_numpy()
        yp = df["y_pred"].to_numpy()
        tn = int(((yt == 0) & (yp == 0)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        tp = int(((yt == 1) & (yp == 1)).sum())
    if None in (tp, tn, fp, fn):
        return

    mat = np.array([[tn, fp], [fn, tp]], dtype=float)
    # Compact for two-column papers: rotate Y tick labels only; no in-figure title.
    fig, ax = plt.subplots(figsize=(3.4, 3.4))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Benign", "Malignant"])  # X stays horizontal
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Benign", "Malignant"], rotation=90, va="center", ha="right")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{int(mat[i, j])}", ha="center", va="center", fontsize=14, color="black")
    _ = title  # kept for API compatibility; caption belongs in LaTeX
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(
    table_csv: Path,
    out_png: Path,
    *,
    label_col: str,
    metrics: list[str],
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    if not table_csv.exists():
        return
    df = pd.read_csv(table_csv)
    if df.empty or label_col not in df.columns:
        return
    use_metrics = [m for m in metrics if m in df.columns]
    if not use_metrics:
        return

    x = np.arange(len(df))
    width = 0.8 / max(len(use_metrics), 1)
    fig, ax = plt.subplots(figsize=(max(8.0, 0.9 * len(df) + 3), 4.8))
    for i, metric in enumerate(use_metrics):
        vals = [_safe_float(v, 0.0) for v in df[metric].tolist()]
        ax.bar(x + (i - (len(use_metrics) - 1) / 2) * width, vals, width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(df[label_col].astype(str).tolist(), rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(
    *,
    results_root: Path,
    splits_dir: Path,
    best_roi: int,
    table8_jobs: list[dict],
) -> Path:
    """
    Write summary CSVs/PNGs under results/_summary/figures/
    for quick inspection after A-E.
    """
    summary = results_root / "_summary"
    fig_dir = summary / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    table2 = write_table2_summary(splits_dir, summary / "table2_dataset_summary.csv")
    plot_table2_bars(table2, fig_dir / "fig_table2_dataset_bars.png")

    # Resolve unique config list for ROC (dedupe EffB0 ROI rows)
    roc_jobs = []
    seen = set()
    for job in table8_jobs:
        cid = job["config_id"]
        if cid in seen:
            continue
        seen.add(cid)
        roc_jobs.append(job)
    plot_roc_comparison(results_root, roc_jobs, fig_dir / "fig3_roc_comparison.png")

    e4_id = f"work2_e4_attn_effb0_{best_roi}"
    if not (results_root / e4_id / "test_predictions.csv").exists():
        alt = "work2_e4_attn_effb0"
        if (results_root / alt / "test_predictions.csv").exists():
            e4_id = alt
    plot_confusion_matrix(
        results_root,
        e4_id,
        fig_dir / "fig4_confusion_matrix_proposed.png",
        title=f"Confusion matrix — proposed attention fusion ({e4_id})",
    )

    plot_metric_bars(
        summary / "table7_roi_size.csv",
        fig_dir / "fig_table7_roi_size_bars.png",
        label_col="Input size",
        metrics=["Acc", "Sens", "Spec", "F1", "MCC", "AUC"],
        title="ROI input-size analysis (test)",
    )
    plot_metric_bars(
        summary / "table8_test_comparison.csv",
        fig_dir / "fig_table8_model_bars.png",
        label_col="Model",
        metrics=["accuracy", "sensitivity", "specificity", "f1", "mcc", "auc"],
        title="Final test comparison (selected metrics)",
    )

    # Efficiency bars if available
    eff_csv = summary / "table_efficiency_timing.csv"
    if eff_csv.exists():
        plot_metric_bars(
            eff_csv,
            fig_dir / "fig_params_m.png",
            label_col="Model",
            metrics=["total_params_m"],
            title="Model size (million parameters)",
        )
        # Custom dual-axis-ish simple bars for timing
        try:
            import matplotlib.pyplot as plt

            edf = pd.read_csv(eff_csv)
            if not edf.empty and "latency_ms_per_image" in edf.columns:
                fig, ax = plt.subplots(figsize=(max(8.0, 0.9 * len(edf) + 3), 4.8))
                x = np.arange(len(edf))
                ax.bar(x, edf["latency_ms_per_image"].fillna(0.0), color="#F58518")
                ax.set_xticks(x)
                ax.set_xticklabels(edf["Model"].astype(str).tolist(), rotation=20, ha="right")
                ax.set_ylabel("Inference latency (ms / image)")
                ax.set_title("Inference time comparison")
                ax.grid(axis="y", alpha=0.3)
                fig.tight_layout()
                fig.savefig(fig_dir / "fig_inference_latency.png", dpi=160, bbox_inches="tight")
                plt.close(fig)
        except Exception:
            pass

    # Quick text index for the user
    index = summary / "FIGURES_README.txt"
    index.write_text(
        "\n".join(
            [
                "Auto-generated figures (edit freely if style needs change)",
                "",
                "table2_dataset_summary.csv",
                "table_efficiency_timing.csv",
                "figures/fig_table2_dataset_bars.png",
                "figures/fig3_roc_comparison.png          <- manuscript Fig 3",
                "figures/fig4_confusion_matrix_proposed.png <- manuscript Fig 4",
                "figures/fig_table7_roi_size_bars.png",
                "figures/fig_table8_model_bars.png",
                "figures/fig_params_m.png",
                "figures/fig_inference_latency.png",
                "Grad-CAM panels: results/*/gradcam/*.png   <- manuscript Fig 5",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"Figures written -> {fig_dir}")
    return fig_dir
