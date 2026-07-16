"""Shared drawing primitives and palette for the work2 paper figures.

Coordinates are millimetres: every figure uses a full-bleed axes whose data
limits equal the physical page size, so 1 data unit == 1 mm and font sizes in
points map directly onto the printed page.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

MM = 1.0 / 25.4

# ----------------------------------------------------------------------------
# Palette: print-safe teal / terracotta / slate / warm sand. No neon gradients.
# ----------------------------------------------------------------------------
BG = "#FBFAF7"
INK = "#1F2937"
INK_SOFT = "#64748B"
INK_FAINT = "#94A3B8"

TEAL_D = "#0E5B58"
TEAL = "#12807A"
TEAL_M = "#3EA39C"
TEAL_L = "#E2F1EF"
TEAL_L2 = "#F3FAF9"

TERRA_D = "#96442A"
TERRA = "#C2603A"
TERRA_M = "#D98A62"
TERRA_L = "#FAE9DE"
TERRA_L2 = "#FEF7F2"

SAND = "#E8DCC8"
SAND_L = "#FAF5EA"
SLATE_L = "#EDF1F5"
SLATE_L2 = "#F8FAFC"
LINE = "#D3DBE3"
LINE_D = "#9AA8B8"

WHITE = "#FFFFFF"


def set_rc() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "mathtext.fontset": "dejavusans",
            "mathtext.default": "it",
            "savefig.dpi": 300,
            "figure.dpi": 300,
            "savefig.facecolor": BG,
            "pdf.fonttype": 42,
        }
    )


def page(width_mm: float, height_mm: float):
    """Full-bleed axes in millimetre coordinates."""
    set_rc()
    fig = plt.figure(figsize=(width_mm * MM, height_mm * MM), facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width_mm)
    ax.set_ylim(0, height_mm)
    ax.set_autoscale_on(False)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0),
            width_mm,
            height_mm,
            boxstyle="square,pad=0",
            fc=BG,
            ec="none",
            zorder=-10,
        )
    )
    return fig, ax


# ----------------------------------------------------------------------------
# Soft-depth primitives
# ----------------------------------------------------------------------------
def soft_shadow(ax, x, y, w, h, r, z=1.0, dx=0.3, dy=-0.8, layers=9, spread=1.7,
                alpha=0.055, color="#334155"):
    """Layered translucent offsets approximating a gaussian drop shadow."""
    for i in range(layers, 0, -1):
        t = i / layers
        pad = spread * t
        ax.add_patch(
            FancyBboxPatch(
                (x + dx - pad, y + dy - pad),
                w + 2 * pad,
                h + 2 * pad,
                boxstyle=f"round,pad=0,rounding_size={r + pad}",
                fc=color,
                ec="none",
                alpha=alpha * (1 - t) ** 1.2 + 0.005,
                zorder=z,
            )
        )


def card(ax, x, y, w, h, r=2.4, top=WHITE, bot=SLATE_L2, ec=LINE, lw=0.7, z=2,
         shadow=True, shadow_alpha=0.055):
    """Rounded glass/card panel with a vertical gradient fill and soft shadow."""
    if shadow:
        soft_shadow(ax, x, y, w, h, r, z=z - 0.6, alpha=shadow_alpha)
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc="none",
        ec=ec,
        lw=lw,
        zorder=z + 0.4,
    )
    ax.add_patch(patch)
    grad = np.linspace(0, 1, 256).reshape(-1, 1)
    cmap = LinearSegmentedColormap.from_list("card", [bot, top])
    im = ax.imshow(
        grad,
        extent=(x, x + w, y, y + h),
        origin="lower",
        cmap=cmap,
        aspect="auto",
        zorder=z,
        interpolation="bicubic",
    )
    im.set_clip_path(patch)
    return patch


def stack_card(ax, x, y, w, h, r=2.2, n=3, off=1.3, top=WHITE, bot=SLATE_L2,
               ec=LINE, z=2):
    """A card with offset sheets behind it: reads as a stack/volume of scans."""
    for i in range(n - 1, 0, -1):
        ax.add_patch(
            FancyBboxPatch(
                (x + i * off, y + i * off),
                w,
                h,
                boxstyle=f"round,pad=0,rounding_size={r}",
                fc="#FFFFFF",
                ec=ec,
                lw=0.55,
                zorder=z - 0.1 * (i + 1),
                alpha=0.95,
            )
        )
    return card(ax, x, y, w, h, r=r, top=top, bot=bot, ec=ec, z=z)


def pill(ax, x, y, w, h, label, fc=TEAL_L, ec=TEAL_M, tc=TEAL_D, fs=6.2,
         weight="bold", z=6, lw=0.6):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0,rounding_size={h / 2}",
            fc=fc,
            ec=ec,
            lw=lw,
            zorder=z,
        )
    )
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fs,
            color=tc, weight=weight, zorder=z + 1)


def badge(ax, cx, cy, num, r=3.0, fc=TEAL, tc=WHITE, fs=7.0, z=6):
    soft_shadow(ax, cx - r, cy - r, 2 * r, 2 * r, r, z=z - 0.6, layers=6,
                spread=1.0, alpha=0.07)
    ax.add_patch(Circle((cx, cy), r, fc=fc, ec="none", zorder=z))
    ax.text(cx, cy - 0.05, str(num), ha="center", va="center", fontsize=fs,
            color=tc, weight="bold", zorder=z + 1)


def arrow(ax, p0, p1, color=LINE_D, lw=1.1, rad=0.0, z=5, ms=7, ls="-",
          shrinkA=1.0, shrinkB=1.0):
    a = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-|>",
        mutation_scale=ms,
        lw=lw,
        color=color,
        zorder=z,
        shrinkA=shrinkA,
        shrinkB=shrinkB,
        linestyle=ls,
        capstyle="round",
        joinstyle="round",
    )
    ax.add_patch(a)
    return a


def line(ax, p0, p1, color=LINE, lw=0.8, z=4, ls="-", rad=0.0):
    a = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle="-",
        lw=lw,
        color=color,
        zorder=z,
        shrinkA=0,
        shrinkB=0,
        linestyle=ls,
        capstyle="round",
    )
    ax.add_patch(a)
    return a


def file_icon(ax, x, y, w=3.4, h=4.4, fc=WHITE, ec=TEAL_M, accent=TEAL_L, z=7):
    """Small document glyph with a folded corner."""
    fold = w * 0.38
    body = Polygon(
        [
            (x, y),
            (x, y + h),
            (x + w - fold, y + h),
            (x + w, y + h - fold),
            (x + w, y),
        ],
        closed=True,
        fc=fc,
        ec=ec,
        lw=0.6,
        zorder=z,
        joinstyle="round",
    )
    ax.add_patch(body)
    ax.add_patch(
        Polygon(
            [(x + w - fold, y + h), (x + w - fold, y + h - fold), (x + w, y + h - fold)],
            closed=True,
            fc=accent,
            ec=ec,
            lw=0.5,
            zorder=z + 1,
        )
    )
    for i, fy in enumerate((0.30, 0.48, 0.66)):
        ax.add_patch(
            FancyBboxPatch(
                (x + w * 0.18, y + h * fy),
                w * (0.5 if i == 2 else 0.62),
                h * 0.055,
                boxstyle="round,pad=0,rounding_size=0.15",
                fc=accent,
                ec="none",
                zorder=z + 1,
            )
        )


# ----------------------------------------------------------------------------
# Synthetic mammogram / ROI imagery (procedural, no dataset files touched)
# ----------------------------------------------------------------------------
def _blur1d(a, r, axis):
    if r < 1:
        return a
    a = np.moveaxis(a, axis, 0)
    pad = np.pad(a, ((r + 1, r), (0, 0)), mode="edge")
    cs = np.cumsum(pad, axis=0)
    out = (cs[2 * r + 1:] - cs[: -(2 * r + 1)]) / (2 * r + 1)
    return np.moveaxis(out, 0, axis)


def blur(a, r, passes=2):
    for _ in range(passes):
        a = _blur1d(a, r, 0)
        a = _blur1d(a, r, 1)
    return a


LESION = (0.60, 0.60)  # (x, y) in normalised image coords, shared by both figures
LES_R = 0.085


def mammogram(n=320, seed=7):
    """Stylised full mammogram: soft tissue cone + texture + one bright mass."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1.0)
    yy = 1.0 - yy  # origin lower

    d = np.sqrt(((xx - 0.02) / 0.92) ** 2 + ((yy - 0.5) / 0.47) ** 2)
    breast = np.clip((1.02 - d) * 3.2, 0, 1)
    breast = blur(breast, max(1, n // 90))

    tex = np.zeros((n, n))
    for cells, amp in ((4, 0.55), (9, 0.30), (18, 0.18), (36, 0.10)):
        f = rng.normal(size=(cells, cells))
        rep = int(np.ceil(n / cells))
        f = np.kron(f, np.ones((rep, rep)))[:n, :n]
        tex += amp * blur(f, max(1, n // (cells * 3)))
    tex = (tex - tex.min()) / (np.ptp(tex) + 1e-9)

    img = breast * (0.42 + 0.44 * tex)
    img += 0.16 * blur(breast, n // 12)

    lx, ly = LESION
    rr = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2)
    mass = np.exp(-(rr ** 2) / (2 * (LES_R * 0.72) ** 2))
    spic = np.zeros((n, n))
    ang = np.arctan2(yy - ly, xx - lx)
    spic += 0.35 * np.exp(-(rr ** 2) / (2 * (LES_R * 1.9) ** 2)) * (
        0.5 + 0.5 * np.cos(9 * ang)
    )
    img += breast * (0.62 * mass + 0.20 * spic)

    img = np.clip(img, 0, 1) ** 0.92
    return np.clip(img / (img.max() + 1e-9), 0, 1), breast


def roi_mask(n=320, seed=7):
    _, breast = mammogram(n=n, seed=seed)
    yy, xx = np.mgrid[0:n, 0:n] / (n - 1.0)
    yy = 1.0 - yy
    lx, ly = LESION
    rr = np.sqrt((xx - lx) ** 2 + (yy - ly) ** 2)
    lobes = LES_R * (1.0 + 0.16 * np.cos(5 * np.arctan2(yy - ly, xx - lx)))
    m = (rr < lobes).astype(float)
    return np.clip(blur(m, max(1, n // 120)), 0, 1)


def roi_crop(n=320, seed=7, half=0.16):
    """Lesion-centred crop of the stylised mammogram, resampled to n x n."""
    big, _ = mammogram(n=n * 2, seed=seed)
    m = big.shape[0]
    lx, ly = LESION
    cx = lx * (m - 1)
    cy = (1.0 - ly) * (m - 1)  # array rows run top-down
    hp = half * m
    x0, x1 = int(round(cx - hp)), int(round(cx + hp))
    y0, y1 = int(round(cy - hp)), int(round(cy + hp))
    # zero-pad when the crop window leaves the image (mirrors src/roi_crop.py)
    pad = max(0, -x0, -y0, x1 - m, y1 - m)
    if pad:
        big = np.pad(big, pad, mode="constant")
        x0 += pad; x1 += pad; y0 += pad; y1 += pad
    sub = big[y0:y1, x0:x1]
    idx = np.linspace(0, sub.shape[0] - 1, n)
    gy, gx = np.meshgrid(idx, idx, indexing="ij")
    sub = sub[np.round(gy).astype(int), np.round(gx).astype(int)]
    return np.clip(sub / (sub.max() + 1e-9), 0, 1)


def image_panel(ax, x, y, w, h, arr, cmap="gray", r=1.8, ec=LINE, z=6, lw=0.7,
                shadow=True, vmin=0.0, vmax=1.0):
    if shadow:
        soft_shadow(ax, x, y, w, h, r, z=z - 0.6, layers=7, spread=1.2, alpha=0.06)
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc="none",
        ec=ec,
        lw=lw,
        zorder=z + 1,
    )
    ax.add_patch(patch)
    im = ax.imshow(
        arr,
        extent=(x, x + w, y, y + h),
        cmap=cmap,
        aspect="auto",
        zorder=z,
        interpolation="bilinear",
        vmin=vmin,
        vmax=vmax,
    )
    im.set_clip_path(patch)
    return patch


def feature_bar(ax, x, y, w, h, seed=3, cmap_lo=TEAL_L, cmap_hi=TEAL_D, n=44,
                r=0.9, z=6, ec=None):
    """A feature-vector glyph: a row of varying-intensity cells."""
    rng = np.random.default_rng(seed)
    vals = rng.random(n) ** 1.4
    cmap = LinearSegmentedColormap.from_list("f", [cmap_lo, cmap_hi])
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        fc="none",
        ec=ec if ec else "none",
        lw=0.6,
        zorder=z + 1,
    )
    ax.add_patch(patch)
    im = ax.imshow(
        vals.reshape(1, -1),
        extent=(x, x + w, y, y + h),
        cmap=cmap,
        aspect="auto",
        zorder=z,
        interpolation="nearest",
        vmin=0,
        vmax=1,
    )
    im.set_clip_path(patch)
    return patch
