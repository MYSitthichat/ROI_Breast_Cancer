"""Render the two publication figures for the ROI-guided mammography paper.

    python code/figures/make_paper_figures.py

Outputs (300 dpi PNG, 170 mm print width):
    Latex/figures/fig1_workflow.png
    Latex/figures/fig2_architecture.png

The architecture drawn here mirrors src/models/encoders.py::AttentionFusionClassifier
(E4): two separately initialised EfficientNet-B0 encoders, concat, a
sigmoid-gated attention vector, element-wise refinement, linear output.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

from figstyle import (  # noqa: E402
    BG, INK, INK_SOFT, INK_FAINT, LINE, LINE_D, WHITE,
    TEAL, TEAL_D, TEAL_M, TEAL_L, TEAL_L2,
    TERRA, TERRA_D, TERRA_M, TERRA_L, TERRA_L2,
    SAND, SAND_L, SLATE_L, SLATE_L2,
    page, card, stack_card, pill, badge, arrow, line, soft_shadow,
    file_icon, image_panel, feature_bar,
    mammogram, roi_mask, roi_crop, LESION, LES_R,
)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "Latex", "figures")

MASK_CMAP = LinearSegmentedColormap.from_list("mask", ["#0F2529", "#5FCCC3"])
MONO = "DejaVu Sans Mono"


def T(ax, x, y, s, fs=6.4, color=INK, weight="normal", ha="left", va="center",
      z=8, family=None, style="normal", alpha=1.0):
    kw = dict(fontsize=fs, color=color, weight=weight, ha=ha, va=va, zorder=z,
              style=style, alpha=alpha)
    if family:
        kw["family"] = family
    return ax.text(x, y, s, **kw)


def eq(ax, x, y, s, fs=10.5, color=INK, ha="center", va="center", z=9):
    return ax.text(x, y, s, fontsize=fs, color=color, ha=ha, va=va, zorder=z)


def inline_pill(ax, cx, cy, label, w=15.0, h=5.0, fc="#FFFFFF", tc=TEAL_D,
                fs=6.0, alpha=0.90, z=9):
    """Small translucent tag laid on top of an image panel."""
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2), w, h,
            boxstyle=f"round,pad=0,rounding_size={h / 2}",
            fc=fc, ec="none", alpha=alpha, zorder=z,
        )
    )
    T(ax, cx, cy, label, fs=fs, color=tc, weight="bold", ha="center", z=z + 1)


def dashed_box(ax, cx, cy, half_w, half_h, color=TEAL, lw=0.9, z=9):
    ax.add_patch(
        Rectangle(
            (cx - half_w, cy - half_h), 2 * half_w, 2 * half_h,
            fill=False, ec=color, lw=lw, ls=(0, (2.2, 1.6)), zorder=z,
        )
    )


# =============================================================================
# FIGURE 1 — end-to-end pipeline
# =============================================================================
def figure1(path):
    W, H = 170.0, 228.0
    fig, ax = page(W, H)

    X0, X1 = 6.0, 110.0          # main flow column
    XC = (X0 + X1) / 2           # 58
    R0, R1 = 118.0, 164.0        # artifact rail

    mam = mammogram(320, seed=7)[0]
    msk = roi_mask(320, seed=7)
    crp = roi_crop(300, seed=7)

    # ---- title -------------------------------------------------------------
    T(ax, X0, 221, "ROI-guided mammography classification pipeline",
      fs=10.5, color=INK, weight="bold")
    T(ax, X0, 215.5,
      "CBIS-DDSM mass subset  ·  dual EfficientNet-B0  ·  attention fusion (E4)",
      fs=6.6, color=INK_SOFT)

    def stage_card(y0, y1, tint=False):
        return card(ax, X0, y0, X1 - X0, y1 - y0, r=3.0, top=WHITE,
                    bot=SAND_L if tint else SLATE_L2, ec=LINE, z=2)

    # ---- 1. dataset --------------------------------------------------------
    stage_card(182, 208)
    badge(ax, 13, 201, 1)
    T(ax, 19.5, 203, "CBIS-DDSM mass subset", fs=8.0, weight="bold")
    T(ax, 19.5, 197.5, "Full mammogram + ROI mask (Kaggle JPEG)",
      fs=6.4, color=INK_SOFT)
    T(ax, 19.5, 191.5, "Curated mass cases with pathology labels",
      fs=6.0, color=INK_FAINT)
    image_panel(ax, 70, 185, 18, 18, mam, cmap="gray", ec=LINE, z=6)
    image_panel(ax, 90, 185, 18, 18, msk, cmap=MASK_CMAP, ec=LINE, z=6)
    T(ax, 79, 183.2, "full mammogram", fs=5.6, color=INK_SOFT, ha="center")
    T(ax, 99, 183.2, "ROI mask", fs=5.6, color=INK_SOFT, ha="center")
    arrow(ax, (XC, 182), (XC, 176.4))

    # ---- 2. metadata + crop ------------------------------------------------
    stage_card(154, 176)
    badge(ax, 13, 165, 2)
    T(ax, 19.5, 171, "Metadata extraction + ROI mapping", fs=8.0, weight="bold")
    T(ax, 19.5, 165.5, "Lesion-centered crop from the ROI mask bounding box",
      fs=6.4, color=INK_SOFT)
    T(ax, 19.5, 160.0, "Zero-pad if the crop exceeds the image boundary",
      fs=6.4, color=INK_SOFT)
    image_panel(ax, 88, 155, 20, 20, mam, cmap="gray", ec=LINE, z=6)
    dashed_box(ax, 88 + LESION[0] * 20, 155 + LESION[1] * 20, 0.16 * 20, 0.16 * 20)
    arrow(ax, (XC, 154), (XC, 148.4))

    # ---- 3. patient-level split -------------------------------------------
    stage_card(126, 148)
    badge(ax, 13, 137, 3)
    T(ax, 19.5, 143.5, "Patient-level split 80/10/10", fs=8.0, weight="bold")
    pill(ax, 72, 140.2, 18, 6.6, "seed 42", fc=SAND_L, ec=SAND, tc="#7A6034", fs=6.2)
    pill(ax, 19.5, 130.0, 23.5, 7.0, "train  80%", fc=TEAL_L, ec=TEAL_M, tc=TEAL_D)
    pill(ax, 45.5, 130.0, 20.5, 7.0, "val  10%", fc=SLATE_L, ec=LINE_D, tc=INK_SOFT)
    pill(ax, 68.5, 130.0, 21.5, 7.0, "test  10%", fc=TERRA_L, ec=TERRA_M, tc=TERRA_D)
    T(ax, 19.5, 127.6, "No patient leakage across train / val / test",
      fs=5.8, color=INK_FAINT)
    arrow(ax, (XC, 126), (XC, 120.4))

    # ---- 4. dual-branch learning ------------------------------------------
    stage_card(70, 120)
    badge(ax, 13, 113.5, 4)
    T(ax, 19.5, 113.5, "Dual-branch learning", fs=8.0, weight="bold")

    def branch_row(yc, img, tint, dark, mid, light, label, size_tag, fsym, seed):
        T(ax, 11, yc + 9.5, label, fs=6.2, color=dark, weight="bold")
        image_panel(ax, 11, yc - 8, 16, 16, img, cmap="gray", ec=LINE, z=6)
        inline_pill(ax, 19, yc - 5.4, size_tag, w=13.5, h=4.2, tc=dark, fs=5.8)
        arrow(ax, (28, yc), (32.2, yc), color=mid)
        pill(ax, 33, yc - 4.5, 32, 9.0, "EfficientNet-B0", fc=light, ec=mid,
             tc=dark, fs=6.6)
        T(ax, 49, yc - 7.3, "ImageNet init  (separate weights)", fs=5.6,
          color=INK_FAINT, ha="center")
        arrow(ax, (65.8, yc), (70.2, yc), color=mid)
        feature_bar(ax, 71, yc - 2.5, 28, 5, seed=seed, cmap_lo=light,
                    cmap_hi=dark, ec=mid)
        eq(ax, 103, yc, fsym, fs=9.5, color=dark, ha="left")

    branch_row(98.5, mam, TEAL_L2, TEAL_D, TEAL_M, TEAL_L,
               "Global branch  —  full image", "448 × 448", "$F_g$", 3)
    branch_row(78.5, crp, TERRA_L2, TERRA_D, TERRA_M, TERRA_L,
               "Local branch  —  ROI crop", "224 × 224", "$F_l$", 11)

    arrow(ax, (XC, 70), (XC, 64.4))

    # ---- 5. attention fusion ----------------------------------------------
    card(ax, X0, 26, X1 - X0, 38, r=3.0, top=WHITE, bot=TEAL_L2, ec=TEAL_M,
         lw=0.8, z=2)
    badge(ax, 13, 59, 5)
    T(ax, 19.5, 59, "Attention fusion  (proposed E4)", fs=8.0, weight="bold",
      color=TEAL_D)

    cells = [
        (10, 43, "(1)  CONCATENATION", r"$F_c = [\,F_g\,;\,F_l\,]$"),
        (59, 43, "(2)  ATTENTION WEIGHTS", r"$A = \sigma(W_2\,\delta(W_1 F_c))$"),
        (10, 30, "(3)  FEATURE REFINEMENT", r"$F_r = A \odot F_c$"),
        (59, 30, "(4)  MALIGNANCY PROBABILITY", r"$\hat{y} = \sigma(W_o F_r + b_o)$"),
    ]
    for cx0, cy0, cap, e in cells:
        card(ax, cx0, cy0, 47, 11, r=2.0, top=WHITE, bot="#EEF7F6", ec="#BFE0DC",
             lw=0.6, z=4, shadow_alpha=0.035)
        T(ax, cx0 + 3, cy0 + 8.5, cap, fs=5.4, color=TEAL, weight="bold")
        eq(ax, cx0 + 23.5, cy0 + 3.6, e, fs=9.5, color=INK)

    T(ax, XC, 27.5,
      r"$\delta(\cdot)$ = ReLU        $\sigma(\cdot)$ = sigmoid        "
      r"$\odot$ = element-wise multiply",
      fs=5.8, color=INK_SOFT, ha="center")
    arrow(ax, (XC, 26), (XC, 20.4))

    # ---- 6. output ---------------------------------------------------------
    card(ax, X0, 6, X1 - X0, 14, r=3.0, top=WHITE, bot=SLATE_L2, ec=LINE, z=2)
    badge(ax, 13, 13, 6)
    T(ax, 19.5, 15.4, "Benign vs Malignant", fs=8.0, weight="bold")
    T(ax, 19.5, 10.0, "Independent test evaluation once", fs=6.0, color=INK_SOFT)
    pill(ax, 62, 9.5, 22, 7.0, "Benign", fc=TEAL_L, ec=TEAL_M, tc=TEAL_D, fs=6.6)
    pill(ax, 86, 9.5, 22, 7.0, "Malignant", fc=TERRA_L, ec=TERRA_M, tc=TERRA_D, fs=6.6)

    # ---- repeatable artifacts rail ----------------------------------------
    card(ax, R0, 6, R1 - R0, 202, r=3.0, top=WHITE, bot=SAND_L, ec=SAND, z=2)
    T(ax, 123, 199, "Repeatable artifacts", fs=7.2, weight="bold", color="#7A6034")
    T(ax, 123, 194, "Written once, re-used by every run", fs=5.6, color=INK_FAINT)
    line(ax, (123, 190), (159, 190), color=SAND, lw=0.8)

    items = [
        (161, "Metadata CSV", ["cbis_ddsm_mass_metadata.csv"], 165),
        (133, "Split files", ["work2_cbis_mass_train.csv",
                              "+ _validation.csv, _test.csv"], 137),
        (95, "Configs", ["work2_locked.yaml", "config_resolved.json"], 95),
        (45, "Checkpoints", ["best.ckpt", "train_history.csv"], 45),
        (16, "Predictions", ["test_predictions.csv",
                             "metrics_test.json, roc_test.csv"], 13),
    ]
    for yc, title, files, y_from in items:
        file_icon(ax, 123, yc - 1.0, 3.6, 4.6, fc=WHITE, ec="#C9AE7C",
                  accent="#F2E6CD")
        T(ax, 129, yc + 1.3, title, fs=6.2, weight="bold", color=INK)
        for k, fname in enumerate(files):
            T(ax, 123, yc - 4.4 - 3.4 * k, fname, fs=5.3, color=INK_SOFT,
              family=MONO)
        arrow(ax, (X1, y_from), (R0 - 0.6, yc), color="#C9AE7C", lw=0.7,
              ls=(0, (2.0, 1.6)), ms=5, rad=0.0, z=3)

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor=BG)
    print("wrote", path)


# =============================================================================
# FIGURE 2 — dual-branch attention architecture
# =============================================================================
def figure2(path):
    W, H = 170.0, 160.0
    fig, ax = page(W, H)

    mam = mammogram(320, seed=7)[0]
    crp = roi_crop(300, seed=7)

    T(ax, 6, 152.5, "Dual-branch attention fusion architecture  (E4)",
      fs=10.5, weight="bold", color=INK)
    T(ax, 6, 147, "ROI-guided mammography classification  ·  benign vs malignant",
      fs=6.6, color=INK_SOFT)

    # ---- branches ----------------------------------------------------------
    def branch(yc, img, label, size_tag, dark, mid, light, light2, fsym, dim_txt,
               seed):
        T(ax, 6, yc + 19.5, label, fs=7.2, weight="bold", color=dark)
        image_panel(ax, 6, yc - 16, 32, 32, img, cmap="gray", ec=LINE, z=6)
        inline_pill(ax, 15.5, yc - 12.5, size_tag, w=16, h=5.0, tc=dark, fs=6.2)

        arrow(ax, (39, yc), (43.2, yc), color=mid, lw=1.3, ms=8)

        stack_card(ax, 44, yc - 12, 38, 24, r=2.6, n=3, off=1.0, top=WHITE,
                   bot=light2, ec=mid, z=5)
        T(ax, 63, yc + 3.0, "EfficientNet-B0", fs=7.4, weight="bold", color=dark,
          ha="center")
        T(ax, 63, yc - 2.0, "ImageNet-initialized", fs=5.8, color=INK_SOFT,
          ha="center")
        T(ax, 63, yc - 6.5, "separate weights", fs=5.8, color=INK_SOFT,
          ha="center")

        arrow(ax, (85.2, yc), (89.2, yc), color=mid, lw=1.3, ms=8)

        card(ax, 90, yc - 12, 16, 24, r=2.4, top=WHITE, bot=light2, ec=mid, z=5)
        eq(ax, 98, yc + 6.0, fsym, fs=11.0, color=dark)
        feature_bar(ax, 92, yc - 2.5, 12, 5, seed=seed, cmap_lo=light,
                    cmap_hi=dark, ec=mid, z=6)
        T(ax, 98, yc - 8.0, dim_txt, fs=5.6, color=INK_SOFT, ha="center")

    branch(118, mam, "Global branch", "448 × 448", TEAL_D, TEAL_M, TEAL_L,
           TEAL_L2, "$F_g$", "1280-d", 3)
    branch(44, crp, "Local branch", "224 × 224", TERRA_D, TERRA_M, TERRA_L,
           TERRA_L2, "$F_l$", "1280-d", 11)

    # ROI provenance: crop box on the full mammogram -> local branch input
    lx = 6 + LESION[0] * 32
    ly = 102 + LESION[1] * 32
    dashed_box(ax, lx, ly, 0.16 * 32, 0.16 * 32, color=TERRA, lw=1.0)
    T(ax, lx, ly + 6.4, "ROI", fs=5.6, color=TERRA_D, weight="bold", ha="center")
    arrow(ax, (lx + 4.5, ly - 5.4), (33.0, 60.8), color=TERRA_M, lw=0.8,
          ls=(0, (2.2, 1.6)), ms=6, rad=0.18, z=7)

    # ---- fusion module -----------------------------------------------------
    FX0, FX1 = 110.0, 164.0
    card(ax, FX0, 26, FX1 - FX0, 116, r=3.2, top=WHITE, bot=TEAL_L2, ec=TEAL_M,
         lw=0.9, z=2)
    FC = (FX0 + FX1) / 2
    T(ax, FC, 136.5, "Attention fusion", fs=8.0, weight="bold", color=TEAL_D,
      ha="center")
    T(ax, FC, 131, "proposed model  ·  E4", fs=5.8, color=INK_SOFT, ha="center")

    panels = [
        (102, 22, "(1)  CONCATENATION", r"$F_c = [\,F_g\,;\,F_l\,]$", 10.5,
         ["2560-d  (1280 + 1280)"]),
        (74, 24, "(2)  ATTENTION WEIGHT VECTOR",
         r"$A = \sigma(W_2\,\delta(W_1 F_c))$", 10.5,
         [r"$W_1, W_2$ : trainable weights",
          r"$\delta(\cdot)$ = ReLU        $\sigma(\cdot)$ = sigmoid"]),
        (50, 20, "(3)  FEATURE REFINEMENT", r"$F_r = A \odot F_c$", 10.5,
         [r"$\odot$ = element-wise multiplication"]),
        (28, 18, "(4)  MALIGNANCY PROBABILITY",
         r"$\hat{y} = \sigma(W_o F_r + b_o)$", 10.5,
         [r"$W_o, b_o$ : output-layer parameters"]),
    ]
    for y0, hh, cap, e, fs_eq, notes in panels:
        card(ax, 114, y0, 46, hh, r=2.2, top=WHITE, bot="#EDF7F6", ec="#BCDFDB",
             lw=0.65, z=4, shadow_alpha=0.04)
        T(ax, 117, y0 + hh - 3.4, cap, fs=5.6, color=TEAL, weight="bold")
        y_eq = y0 + hh - 3.4 - 6.6 if len(notes) > 1 else y0 + hh - 3.4 - 6.2
        eq(ax, FC, y_eq, e, fs=fs_eq, color=INK)
        for k, nt in enumerate(notes):
            T(ax, FC, y0 + 2.6 + (len(notes) - 1 - k) * 3.6, nt, fs=5.5,
              color=INK_SOFT, ha="center")

    for y_top, y_bot in ((102, 98.2), (74, 70.2), (50, 46.2)):
        arrow(ax, (FC, y_top), (FC, y_bot), color=TEAL_M, lw=1.0, ms=6, z=6)

    # feature vectors -> concatenation panel
    arrow(ax, (106.5, 118), (113.2, 116.5), color=TEAL_M, lw=1.3, ms=8, rad=0.12,
          z=7)
    arrow(ax, (106.5, 44), (113.2, 108.5), color=TERRA_M, lw=1.3, ms=8, rad=-0.22,
          z=7)

    # ---- output ------------------------------------------------------------
    arrow(ax, (FC, 26), (FC, 20.8), color=TEAL_M, lw=1.3, ms=8)
    card(ax, FX0, 2, FX1 - FX0, 18, r=3.0, top=WHITE, bot=SLATE_L2, ec=LINE, z=2)
    T(ax, FC, 16.2, "Output", fs=5.8, color=INK_FAINT, ha="center", weight="bold")
    pill(ax, 114, 5.0, 22, 7.6, "Benign", fc=TEAL_L, ec=TEAL_M, tc=TEAL_D, fs=7.0)
    pill(ax, 138, 5.0, 22, 7.6, "Malignant", fc=TERRA_L, ec=TERRA_M, tc=TERRA_D,
         fs=7.0)

    # ---- footer note -------------------------------------------------------
    T(ax, 6, 13, "Separate ImageNet-initialized weights per branch",
      fs=6.4, color=INK_SOFT)
    T(ax, 6, 7.5, "Proposed model = E4 attention fusion", fs=6.4, color=INK_SOFT)

    os.makedirs(OUT, exist_ok=True)
    fig.savefig(path, dpi=300, facecolor=BG)
    print("wrote", path)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figure1(os.path.join(OUT, "fig1_workflow.png"))
    figure2(os.path.join(OUT, "fig2_architecture.png"))
