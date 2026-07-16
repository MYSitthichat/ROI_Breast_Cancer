"""Generate manuscript Fig 1 (workflow) and Fig 2 (architecture) for Draft 2."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "results" / "_summary" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# Print-friendly palette (no purple)
C_BOX = "#FFFFFF"
C_EDGE = "#1F2A37"
C_ACCENT = "#1F6F8B"
C_ACCENT2 = "#C45C26"
C_SOFT = "#E8EEF2"
C_TEXT = "#1F2A37"
C_MUTED = "#5B6775"


def _rounded(ax, xy, w, h, text, *, fc=C_BOX, ec=C_EDGE, fontsize=9, weight="medium", sub=None):
    x, y = xy
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=1.2,
        facecolor=fc,
        edgecolor=ec,
        mutation_aspect=0.3,
    )
    ax.add_patch(box)
    if sub:
        ax.text(
            x + w / 2,
            y + h * 0.62,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            color=C_TEXT,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            sub,
            ha="center",
            va="center",
            fontsize=max(7, fontsize - 1.5),
            color=C_MUTED,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            fontsize=fontsize,
            fontweight=weight,
            color=C_TEXT,
        )
    return (x + w / 2, y + h / 2)


def _arrow(ax, p0, p1, color=C_EDGE):
    ax.annotate(
        "",
        xy=p1,
        xytext=p0,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, mutation_scale=12),
    )


def make_fig1_workflow() -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 3.6)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    stages = [
        (0.25, 2.15, 2.2, 1.1, "CBIS-DDSM\nmass subset", "Full + ROI mask\n(Kaggle JPEG)", C_SOFT),
        (2.75, 2.15, 2.2, 1.1, "Metadata &\nROI mapping", "BBox / center crop\nzero-pad if needed", C_BOX),
        (5.25, 2.15, 2.2, 1.1, "Patient-level\nsplit 80/10/10", "Seed 42\nno patient leakage", C_BOX),
        (7.75, 2.15, 2.0, 1.1, "Dual-branch\nlearning", "Full 448 + ROI 224\nEffNet-B0", C_BOX),
        (10.05, 2.15, 1.7, 1.1, "Benign /\nMalignant", "Independent\ntest once", "#F3E6DE"),
    ]
    centers = []
    for x, y, w, h, t, s, fc in stages:
        c = _rounded(ax, (x, y), w, h, t, fc=fc, fontsize=8.5, sub=s)
        centers.append(c)

    for a, b in zip(centers, centers[1:]):
        _arrow(ax, (a[0] + 1.05, a[1]), (b[0] - 1.05, b[1]), C_ACCENT)

    _rounded(
        ax,
        (7.55, 0.35),
        2.4,
        1.35,
        "Attention fusion (E4)",
        fc="#E7F2F6",
        ec=C_ACCENT,
        fontsize=8.5,
        sub="Concat [Fg; Fl] → gate → ŷ",
    )
    ax.annotate(
        "",
        xy=(8.75, 2.15),
        xytext=(8.75, 1.75),
        arrowprops=dict(arrowstyle="-|>", color=C_ACCENT, lw=1.2, mutation_scale=11),
    )

    _rounded(
        ax,
        (0.25, 0.35),
        4.7,
        1.35,
        "Repeatable artifacts",
        fc=C_SOFT,
        fontsize=8.5,
        sub="metadata CSV · split files · configs · checkpoints · predictions",
    )
    _arrow(ax, (5.05, 1.0), (7.5, 1.0), C_MUTED)

    out = OUT / "fig1_workflow.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def make_fig2_architecture() -> Path:
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=220)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6.2)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    _rounded(ax, (0.3, 4.35), 2.1, 1.25, "Full mammogram", fc=C_SOFT, fontsize=9, sub="448 × 448")
    _rounded(ax, (0.3, 1.55), 2.1, 1.25, "ROI crop", fc=C_SOFT, fontsize=9, sub="224 × 224")

    _rounded(ax, (3.0, 4.35), 2.4, 1.25, "EfficientNet-B0", fc=C_BOX, ec=C_ACCENT, fontsize=9, sub="Global branch")
    _rounded(ax, (3.0, 1.55), 2.4, 1.25, "EfficientNet-B0", fc=C_BOX, ec=C_ACCENT2, fontsize=9, sub="Local branch")

    _rounded(ax, (5.9, 4.55), 1.5, 0.85, r"$F_g$", fc="#E7F2F6", fontsize=12, weight="bold")
    _rounded(ax, (5.9, 1.75), 1.5, 0.85, r"$F_l$", fc="#F8EADF", fontsize=12, weight="bold")

    _arrow(ax, (2.4, 4.95), (3.0, 4.95), C_ACCENT)
    _arrow(ax, (2.4, 2.15), (3.0, 2.15), C_ACCENT2)
    _arrow(ax, (5.4, 4.95), (5.9, 4.95), C_ACCENT)
    _arrow(ax, (5.4, 2.15), (5.9, 2.15), C_ACCENT2)

    _rounded(
        ax,
        (7.7, 2.85),
        1.7,
        1.5,
        r"$F_c = [F_g; F_l]$",
        fc=C_BOX,
        fontsize=9,
        sub="Concatenate",
    )
    _arrow(ax, (7.4, 4.95), (8.55, 4.35), C_ACCENT)
    _arrow(ax, (7.4, 2.15), (8.55, 2.85), C_ACCENT2)

    _rounded(
        ax,
        (9.7, 3.95),
        2.0,
        1.35,
        "Attention gate",
        fc="#E7F2F6",
        ec=C_ACCENT,
        fontsize=9,
        sub=r"$A=\sigma(W_2\delta(W_1 F_c))$",
    )
    _rounded(
        ax,
        (9.7, 2.15),
        2.0,
        1.2,
        r"$F_r = A \odot F_c$",
        fc=C_BOX,
        fontsize=10,
        sub="Feature refinement",
    )
    _arrow(ax, (9.4, 3.6), (9.7, 4.55), C_EDGE)
    _arrow(ax, (10.7, 3.95), (10.7, 3.35), C_EDGE)

    _rounded(
        ax,
        (9.7, 0.45),
        2.0,
        1.2,
        r"$\hat{y}=\sigma(W_o F_r+b_o)$",
        fc="#F3E6DE",
        ec=C_ACCENT2,
        fontsize=9,
        sub="Benign / Malignant",
    )
    _arrow(ax, (10.7, 2.15), (10.7, 1.65), C_EDGE)

    ax.text(
        0.3,
        0.35,
        "Separate ImageNet-initialized weights per branch  ·  Proposed model = E4 attention fusion",
        fontsize=8,
        color=C_MUTED,
        ha="left",
        va="center",
    )

    ax.text(0.15, 5.0, "Global", fontsize=8, color=C_ACCENT, rotation=90, va="center", ha="center", fontweight="bold")
    ax.text(0.15, 2.2, "Local", fontsize=8, color=C_ACCENT2, rotation=90, va="center", ha="center", fontweight="bold")

    out = OUT / "fig2_architecture.png"
    fig.savefig(out, dpi=260, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = make_fig1_workflow()
    p2 = make_fig2_architecture()
    print(p1)
    print(p2)
