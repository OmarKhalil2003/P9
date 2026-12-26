"""Build an ultra-easy, airy, light-theme, visual 11-slide PowerPoint for Project 9."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "presentation"
ASSET_DIR = OUT_DIR / "assets"
PPTX_PATH = OUT_DIR / "Project9_Easy_Presentation.pptx"
TSNE_FIG = ROOT / "paper" / "figures" / "fig2_alignment_tsne.png"

# Soft, eye-appealing light palette
BG_HEX = "#FAFBFD"
WHITE_HEX = "#FFFFFF"
BORDER_HEX = "#E2E8F0"
SLATE_HEX = "#1E293B"
BODY_HEX = "#475569"
MUTED_HEX = "#64748B"

TEAL_HEX = "#0F766E"
TEAL_BG = "#CCFBF1"
TEAL_SOFT = "#F0FDFA"

BLUE_HEX = "#2563EB"
BLUE_BG = "#DBEAFE"
BLUE_SOFT = "#EFF6FF"

GREEN_HEX = "#15803D"
GREEN_BG = "#DCFCE7"
GREEN_SOFT = "#F0FDF4"

CORAL_HEX = "#DC2626"
CORAL_BG = "#FEE2E2"
CORAL_SOFT = "#FEF2F2"

AMBER_HEX = "#B45309"
AMBER_BG = "#FEF3C7"
AMBER_SOFT = "#FFFBEB"

LAV_HEX = "#6D28D9"
LAV_BG = "#EDE9FE"
LAV_SOFT = "#F5F3FF"


def rgb(hex_str: str) -> RGBColor:
    h = hex_str.lstrip("#")
    return RGBColor(int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": BORDER_HEX,
        "axes.linewidth": 0.9,
        "figure.facecolor": WHITE_HEX,
        "axes.facecolor": WHITE_HEX,
    }
)


# ---------------------------------------------------------------------------
# 1. Light-Theme Matplotlib Visual Assets
# ---------------------------------------------------------------------------

def make_slide1_bridge(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    ax.set_xlim(0, 5.8)
    ax.set_ylim(0, 4.4)
    ax.axis("off")
    fig.patch.set_facecolor(BG_HEX)
    ax.set_facecolor(BG_HEX)

    # Soft decorative halo circles
    ax.add_patch(Circle((2.9, 2.3), 1.85, fc=TEAL_SOFT, ec=TEAL_BG, lw=1.8, zorder=0))
    ax.add_patch(Circle((2.9, 2.3), 1.25, fc=BLUE_SOFT, ec=BLUE_BG, lw=1.2, zorder=0))

    # Left card: English
    ax.add_patch(FancyBboxPatch((0.25, 1.55), 1.85, 1.55, boxstyle="round,pad=0.06,rounding_size=0.18",
                                fc=WHITE_HEX, ec=BLUE_BG, lw=2.0, zorder=2))
    ax.text(1.17, 2.62, "EN", ha="center", va="center", fontsize=22, fontweight="bold", color=BLUE_HEX, zorder=3)
    ax.text(1.17, 2.15, "English News", ha="center", va="center", fontsize=10.5, fontweight="bold", color=SLATE_HEX, zorder=3)
    ax.text(1.17, 1.80, "Lots of expert labels\n(FakeHealth)", ha="center", va="center", fontsize=8.3, color=MUTED_HEX, zorder=3)

    # Right card: Swahili
    ax.add_patch(FancyBboxPatch((3.70, 1.55), 1.85, 1.55, boxstyle="round,pad=0.06,rounding_size=0.18",
                                fc=WHITE_HEX, ec=TEAL_BG, lw=2.0, zorder=2))
    ax.text(4.62, 2.62, "SW", ha="center", va="center", fontsize=22, fontweight="bold", color=TEAL_HEX, zorder=3)
    ax.text(4.62, 2.15, "Swahili Claims", ha="center", va="center", fontsize=10.5, fontweight="bold", color=SLATE_HEX, zorder=3)
    ax.text(4.62, 1.80, "0 labeled examples\nneeded to start!", ha="center", va="center", fontsize=8.3, color=MUTED_HEX, zorder=3)

    # Center shield badge
    ax.add_patch(Circle((2.9, 2.32), 0.56, fc=WHITE_HEX, ec=TEAL_HEX, lw=2.2, zorder=4))
    ax.text(2.9, 2.43, "AI", ha="center", va="center", fontsize=14.5, fontweight="bold", color=TEAL_HEX, zorder=5)
    ax.text(2.9, 2.08, "Bridge", ha="center", va="center", fontsize=8.8, fontweight="bold", color=SLATE_HEX, zorder=5)

    # Gentle curved transfer arrows
    ax.add_patch(FancyArrowPatch((1.35, 3.18), (4.45, 3.18), connectionstyle="arc3,rad=-0.28",
                                 arrowstyle="-|>,head_length=0.65,head_width=0.4", lw=2.3, color=TEAL_HEX, zorder=3))
    ax.text(2.9, 3.82, "Transfer Knowledge Safely", ha="center", va="center",
            fontsize=10, fontweight="bold", color=TEAL_HEX,
            bbox=dict(boxstyle="round,pad=0.3", fc=WHITE_HEX, ec=TEAL_BG, lw=1.2))

    # Bottom pill: CPU friendly
    ax.add_patch(FancyBboxPatch((1.15, 0.38), 3.5, 0.56, boxstyle="round,pad=0.04,rounding_size=0.28",
                                fc=GREEN_SOFT, ec=GREEN_BG, lw=1.5, zorder=3))
    ax.text(2.9, 0.66, "Checks Health Rumors  •  Runs on CPU", ha="center", va="center",
            fontsize=9.2, fontweight="bold", color=GREEN_HEX, zorder=4)

    plt.tight_layout(pad=0.1)
    plt.savefig(out_path, dpi=300, facecolor=BG_HEX, bbox_inches="tight")
    plt.close(fig)


def make_slide3_data_splits(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.45), gridspec_kw={"width_ratios": [1.0, 1.85]})
    fig.patch.set_facecolor(WHITE_HEX)

    # Donut: Real vs Fake balance
    sizes = [1487, 748]
    colors = ["#60A5FA", "#F87171"]
    wedges, _ = ax1.pie(
        sizes,
        colors=colors,
        startangle=90,
        wedgeprops=dict(width=0.38, edgecolor=WHITE_HEX, linewidth=3),
    )
    ax1.text(0, 0.08, "2,235", ha="center", va="center", fontsize=20, fontweight="bold", color=SLATE_HEX)
    ax1.text(0, -0.18, "unique articles", ha="center", va="center", fontsize=8.8, color=MUTED_HEX)
    ax1.set_title("Article Balance", fontsize=11.5, fontweight="bold", color=SLATE_HEX, pad=6)
    ax1.legend(
        wedges,
        ["Reliable (66.5%)", "Misinfo (33.5%)"],
        loc="lower center",
        bbox_to_anchor=(0.5, -0.16),
        frameon=False,
        fontsize=9.2,
    )

    # Horizontal clean bars for the 4 disjoint splits
    labels = [
        "Final Exam (SW)\nStrictly locked!",
        "Practice Quiz (SW)\nPick best settings",
        "Unlabeled Pool (SW)\nNo answers shown",
        "Study Book (EN)\nOnly labeled set",
    ]
    vals = [336, 112, 670, 1117]
    pcts = ["15%", "5%", "30%", "50%"]
    bcolors = ["#34D399", "#FBBF24", "#A78BFA", "#60A5FA"]
    y = np.arange(len(labels))
    bars = ax2.barh(y, vals, color=bcolors, height=0.58, edgecolor=WHITE_HEX, linewidth=1.2)
    for bar, v, p in zip(bars, vals, pcts):
        ax2.text(v + 25, bar.get_y() + bar.get_height() / 2, f"{v:,} articles ({p})",
                 va="center", fontsize=9.8, fontweight="bold", color=SLATE_HEX)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=9.5, color=SLATE_HEX)
    ax2.set_xlim(0, 1520)
    ax2.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("How We Split the Articles (Zero Overlap!)", fontsize=11.5, fontweight="bold", color=SLATE_HEX, pad=8)

    plt.tight_layout(w_pad=2.4, pad=0.8)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_slide5_lora_analogy(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.35), gridspec_kw={"width_ratios": [1.1, 1.0]})
    fig.patch.set_facecolor(WHITE_HEX)

    # Panel 1: Heavy textbook vs LoRA sticky notes
    names = ["LoRA (Ours)\nSticky Notes", "Full Fine-Tune\nRewrite Whole Book"]
    vals_m = [0.30, 278.34]
    cols = ["#14B8A6", "#CBD5E1"]
    bars = ax1.barh([0, 1], vals_m, color=cols, height=0.52, edgecolor=WHITE_HEX)
    ax1.text(8, 0, "0.3M params  (0.11%!)", va="center", fontsize=10.2, fontweight="bold", color=TEAL_HEX)
    ax1.text(278.34 + 8, 1, "278M\n(huge!)", va="center", fontsize=9.2, fontweight="bold", color=MUTED_HEX)
    ax1.set_yticks([0, 1])
    ax1.set_yticklabels(names, fontsize=9.8, fontweight="bold", color=SLATE_HEX)
    ax1.set_xlim(0, 355)
    ax1.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax1.spines[sp].set_visible(False)
    ax1.set_title("Why It Fits a Normal Laptop\n(Parameters Updated)", fontsize=11, fontweight="bold", color=SLATE_HEX, pad=10)

    # Panel 2: GTX 1660 Ti Speedup discovery
    modes = ["Default FP16\n+ Checkpointing", "Our Tuned FP32\n(No Checkpointing)"]
    secs = [169.4, 25.9]
    scols = ["#FCA5A5", "#34D399"]
    bars2 = ax2.bar([0, 1], secs, color=scols, width=0.52, edgecolor=WHITE_HEX)
    ax2.text(0, 169.4 + 6, "169.4 s\nper round", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=CORAL_HEX)
    ax2.text(1, 25.9 + 6, "25.9 s\n(6.5× FASTER!)", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=GREEN_HEX)
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(modes, fontsize=9.2, color=SLATE_HEX, fontweight="bold")
    ax2.set_ylim(0, 225)
    ax2.set_yticks([])
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("Smart Tuning on GTX 1660 Ti\n(Seconds per Training Round)", fontsize=11, fontweight="bold", color=SLATE_HEX, pad=10)

    plt.tight_layout(w_pad=2.4, pad=0.8)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_slide6_pseudolabel(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 3.05))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.05)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE_HEX)

    steps = [
        (0.25, 0.72, 2.1, 1.55, BLUE_SOFT, BLUE_HEX, "STEP 1", "English AI Guesses", "Teacher scores 670\nunlabeled Swahili\nhealth articles"),
        (2.85, 0.72, 2.1, 1.55, AMBER_SOFT, AMBER_HEX, "STEP 2", "Confidence Filter", "Keep the most sure\nguesses (gate τ = 0.53)\nfrom BOTH classes"),
        (5.45, 0.72, 2.1, 1.55, TEAL_SOFT, TEAL_HEX, "STEP 3", "Balanced Study Pack", "Cap ratios so Fake &\nReal stay balanced\n(never all-Fake!)"),
        (8.05, 0.72, 1.9, 1.55, GREEN_SOFT, GREEN_HEX, "STEP 4", "Retrain & Repeat", "Mix with English data\n& practice 2 rounds\n(warm-started)"),
    ]
    for x, y, w, h, bg, accent, tag, title, desc in steps:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.14",
                                    fc=bg, ec=accent, lw=1.6))
        ax.text(x + w / 2, y + h - 0.25, tag, ha="center", va="center", fontsize=7.8, fontweight="bold", color=accent)
        ax.text(x + w / 2, y + h - 0.58, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color=SLATE_HEX)
        ax.text(x + w / 2, y + 0.48, desc, ha="center", va="center", fontsize=8.3, color=BODY_HEX, linespacing=1.3)

    for x1, x2 in [(2.42, 2.80), (5.02, 5.40), (7.62, 8.00)]:
        ax.add_patch(FancyArrowPatch((x1, 1.50), (x2, 1.50),
                                     arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=2.0, color=MUTED_HEX))

    # Loop-back arrow neatly UNDERNEATH all 4 step boxes
    ax.add_patch(FancyArrowPatch((9.0, 0.65), (1.3, 0.65), connectionstyle="arc3,rad=-0.08",
                                 arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.7,
                                 linestyle="--", color=GREEN_HEX))
    ax.text(5.15, 0.08, "Repeat Round 2 with the improved student AI (self-training!)",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=GREEN_HEX,
            bbox=dict(boxstyle="round,pad=0.22", fc=WHITE_HEX, ec=GREEN_BG, lw=1.0))

    plt.tight_layout(pad=0.15)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_slide7_tug_of_war(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.8, 3.45))
    ax.set_xlim(0, 9.8)
    ax.set_ylim(0, 3.45)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE_HEX)

    # Input pills
    ax.add_patch(FancyBboxPatch((0.25, 2.10), 1.85, 0.80, boxstyle="round,pad=0.05,rounding_size=0.16",
                                fc=BLUE_SOFT, ec=BLUE_HEX, lw=1.5))
    ax.text(1.17, 2.50, "English Article\n(EN)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=BLUE_HEX)

    ax.add_patch(FancyBboxPatch((0.25, 0.65), 1.85, 0.80, boxstyle="round,pad=0.05,rounding_size=0.16",
                                fc=TEAL_SOFT, ec=TEAL_HEX, lw=1.5))
    ax.text(1.17, 1.05, "Swahili Article\n(SW)", ha="center", va="center", fontsize=9.5, fontweight="bold", color=TEAL_HEX)

    # Shared Brain
    ax.add_patch(FancyBboxPatch((2.65, 0.95), 2.25, 1.65, boxstyle="round,pad=0.06,rounding_size=0.18",
                                fc=LAV_SOFT, ec=LAV_HEX, lw=2.0))
    ax.text(3.77, 2.02, "Shared AI Brain", ha="center", va="center", fontsize=11.5, fontweight="bold", color=LAV_HEX)
    ax.text(3.77, 1.50, "XLM-RoBERTa\n+ LoRA", ha="center", va="center", fontsize=9.2, color=SLATE_HEX)
    ax.text(3.77, 1.12, "(turns text into numbers)", ha="center", va="center", fontsize=8.0, color=MUTED_HEX)

    ax.add_patch(FancyArrowPatch((2.16, 2.48), (2.59, 2.05), arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=1.8, color=BLUE_HEX))
    ax.add_patch(FancyArrowPatch((2.16, 1.08), (2.59, 1.50), arrowstyle="-|>,head_length=0.5,head_width=0.3", lw=1.8, color=TEAL_HEX))

    # Top Branch: Fact Checker (cooperate!)
    ax.add_patch(FancyBboxPatch((6.10, 2.05), 3.35, 1.02, boxstyle="round,pad=0.05,rounding_size=0.16",
                                fc=GREEN_SOFT, ec=GREEN_HEX, lw=1.8))
    ax.text(7.77, 2.71, "Player 1: Fact Checker", ha="center", va="center", fontsize=10.5, fontweight="bold", color=GREEN_HEX)
    ax.text(7.77, 2.34, "\"Is this health claim Fake or Real?\"   →  HELP IT WIN!", ha="center", va="center", fontsize=8.4, color=BODY_HEX)
    ax.add_patch(FancyArrowPatch((4.96, 2.15), (6.04, 2.52), arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=2.0, color=GREEN_HEX))

    # Flip Signal (GRL)
    ax.add_patch(FancyBboxPatch((5.20, 0.72), 1.15, 0.86, boxstyle="round,pad=0.04,rounding_size=0.14",
                                fc=AMBER_SOFT, ec=AMBER_HEX, lw=1.8))
    ax.text(5.77, 1.24, "GRL", ha="center", va="center", fontsize=10.5, fontweight="bold", color=AMBER_HEX)
    ax.text(5.77, 0.92, "Flip Signal!\n(× −λ)", ha="center", va="center", fontsize=7.8, color=SLATE_HEX)

    # Bottom Branch: Language Detective (fool it!)
    ax.add_patch(FancyBboxPatch((6.75, 0.62), 2.70, 1.06, boxstyle="round,pad=0.05,rounding_size=0.16",
                                fc=CORAL_SOFT, ec=CORAL_HEX, lw=1.8))
    ax.text(8.10, 1.32, "Player 2: Language Detective", ha="center", va="center", fontsize=9.8, fontweight="bold", color=CORAL_HEX)
    ax.text(8.10, 0.93, "\"Is this EN or SW?\"\n→  CONFUSE IT!", ha="center", va="center", fontsize=8.3, color=BODY_HEX)

    ax.add_patch(FancyArrowPatch((4.96, 1.38), (5.16, 1.20), arrowstyle="-|>,head_length=0.45,head_width=0.3", lw=2.0, color=AMBER_HEX))
    ax.add_patch(FancyArrowPatch((6.40, 1.15), (6.70, 1.15), arrowstyle="-|>,head_length=0.45,head_width=0.3", lw=2.0, color=CORAL_HEX))

    ax.text(4.90, 0.18, "Result: The AI stops caring about the language and focuses ONLY on misinformation clues!",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=SLATE_HEX,
            bbox=dict(boxstyle="round,pad=0.25", fc=TEAL_SOFT, ec=TEAL_BG, lw=1.2))

    plt.tight_layout(pad=0.15)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_slide9_results(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.85))
    fig.patch.set_facecolor(WHITE_HEX)

    models = [
        "mBERT Zero-Shot (raw)",
        "XLM-R + PL (raw)",
        "XLM-R + PL + GRL (raw)",
        "XLM-R Zero-Shot (raw)",
        "XLM-R + PL (val-cal)",
        "XLM-R Zero-Shot (val-cal)",
        "mBERT Zero-Shot (val-cal)",
        "XLM-R + PL + GRL (val-cal)",
        "LaBSE + Simple Linear (ZS)",
    ]
    scores = [46.0, 47.9, 48.5, 50.4, 52.9, 53.6, 54.4, 57.1, 60.4]
    colors = ["#CBD5E1", "#93C5FD", "#6EE7B7", "#93C5FD", "#60A5FA", "#60A5FA", "#94A3B8", "#0F766E", "#2563EB"]

    y = np.arange(len(models))
    bars = ax.barh(y, scores, color=colors, height=0.62, edgecolor=WHITE_HEX, linewidth=0.8)
    for bar, s in zip(bars, scores):
        ax.text(s + 0.7, bar.get_y() + bar.get_height() / 2, f"{s:.1f}%",
                va="center", fontsize=9.2, fontweight="bold", color=SLATE_HEX)

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontsize=9.1, color=SLATE_HEX)
    ax.set_xlim(0, 72)
    ax.set_xlabel("Macro-F1 Score on Held-Out Swahili Exam (336 Articles)", fontsize=9.5, color=BODY_HEX, fontweight="bold")
    ax.grid(axis="x", color="#E2E8F0", linestyle="--", linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Higher Is Better  •  5-Seed Average (except LaBSE: 1 run)", fontsize=10.5, fontweight="bold", color=SLATE_HEX, pad=10)

    plt.tight_layout(pad=0.6)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_slide10_metaphors_chart(out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.05), gridspec_kw={"width_ratios": [1.05, 1.2]})
    fig.patch.set_facecolor(WHITE_HEX)

    # Left: Overall Macro-F1 on 25 native Swahili metaphors
    mods = ["mBERT\nZS", "XLM-R\nZS", "XLM-R\nPL+GRL", "XLM-R\nPL"]
    vals = [35.9, 37.5, 54.0, 61.8]
    cols = ["#CBD5E1", "#FCA5A5", "#34D399", "#0F766E"]
    bars = ax1.bar(mods, vals, color=cols, width=0.58, edgecolor=WHITE_HEX)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1.8, f"{v:.1f}%", ha="center", fontsize=9.6, fontweight="bold", color=SLATE_HEX)
    ax1.set_ylim(0, 78)
    ax1.set_yticks([])
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.set_title("25 Native Swahili Metaphors\n(Macro-F1 — Big Jump!)", fontsize=10.5, fontweight="bold", color=SLATE_HEX, pad=8)

    # Right: Category accuracy for EXP-07
    cats = ["Benign Figurative\n(False-Alarm Traps)", "EN–SW\nCode-Switching", "Sensational\nClickbait Idioms", "Bodily-Impurity\nFolk Idioms", "Herbal / Traditional\nMetaphors"]
    acc = [40, 40, 60, 60, 100]
    ccols = ["#F87171", "#F87171", "#FBBF24", "#FBBF24", "#34D399"]
    bars2 = ax2.barh(cats, acc, color=ccols, height=0.58, edgecolor=WHITE_HEX)
    for b, a in zip(bars2, acc):
        lbl = f"{a//20}/5 ({a}%)"
        ax2.text(a + 2.5, b.get_y() + b.get_height() / 2, lbl, va="center", fontsize=9.0, fontweight="bold", color=SLATE_HEX)
    ax2.set_xlim(0, 128)
    ax2.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("Accuracy by Category (EXP-07)\nWhat Is Easy vs Hard?", fontsize=10.5, fontweight="bold", color=SLATE_HEX, pad=8)

    plt.tight_layout(w_pad=2.5, pad=0.6)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. PowerPoint Layout Helpers (Airy Light Theme)
# ---------------------------------------------------------------------------

FONT = "Segoe UI"


def set_bg(slide, hex_color: str = BG_HEX) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(hex_color)


def add_header(slide, kicker: str, title: str, subtitle: str, slide_num: int, total_slides: int = 11) -> None:
    # Subtle thin pastel top ribbon
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(TEAL_HEX)
    bar.line.fill.background()

    # Kicker pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(0.32), Inches(2.6), Inches(0.30))
    pill.adjustments[0] = 0.45
    pill.fill.solid()
    pill.fill.fore_color.rgb = rgb(TEAL_SOFT)
    pill.line.color.rgb = rgb(TEAL_BG)
    pill.line.width = Pt(1)
    tf = pill.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = kicker.upper()
    r.font.name = FONT
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = rgb(TEAL_HEX)

    # Title
    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.66), Inches(11.9), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT
    r.font.size = Pt(26)
    r.font.bold = True
    r.font.color.rgb = rgb(SLATE_HEX)

    # Subtitle
    sb = slide.shapes.add_textbox(Inches(0.65), Inches(1.20), Inches(12.0), Inches(0.38))
    tf = sb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = subtitle
    r.font.name = FONT
    r.font.size = Pt(13)
    r.font.color.rgb = rgb(MUTED_HEX)

    # Clean footer
    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.05), Inches(9.5), Inches(0.30))
    p = ft.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "Project 9  •  Cross-Lingual Health Misinformation Detection (EN → Swahili)"
    r.font.name = FONT
    r.font.size = Pt(9)
    r.font.color.rgb = rgb("#94A3B8")

    pg = slide.shapes.add_textbox(Inches(11.8), Inches(7.05), Inches(0.9), Inches(0.30))
    p = pg.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = f"{slide_num} / {total_slides}"
    r.font.name = FONT
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = rgb(MUTED_HEX)


def add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    fill_hex: str = WHITE_HEX,
    border_hex: str = BORDER_HEX,
    accent_hex: str | None = None,
    accent_side: str = "top",
    radius: float = 0.06,
):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = radius
    card.fill.solid()
    card.fill.fore_color.rgb = rgb(fill_hex)
    card.line.color.rgb = rgb(border_hex)
    card.line.width = Pt(1.0)
    card.shadow.inherit = False

    if accent_hex:
        if accent_side == "top":
            strip = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(left + 0.14), Inches(top + 0.01), Inches(width - 0.28), Inches(0.06)
            )
        else:
            strip = slide.shapes.add_shape(
                MSO_SHAPE.RECTANGLE, Inches(left + 0.01), Inches(top + 0.14), Inches(0.07), Inches(height - 0.28)
            )
        strip.fill.solid()
        strip.fill.fore_color.rgb = rgb(accent_hex)
        strip.line.fill.background()
    return card


def add_text(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    text: str,
    size: float = 13,
    bold: bool = False,
    italic: bool = False,
    color_hex: str = BODY_HEX,
    align=PP_ALIGN.LEFT,
    line_spacing: float = 1.22,
):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Inches(0.03)
    for idx, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        r.font.name = FONT
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = rgb(color_hex)
    return tb


def add_pill(slide, left: float, top: float, width: float, height: float, text: str, bg_hex: str, fg_hex: str, border_hex: str):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    sh.adjustments[0] = 0.45
    sh.fill.solid()
    sh.fill.fore_color.rgb = rgb(bg_hex)
    sh.line.color.rgb = rgb(border_hex)
    sh.line.width = Pt(1.0)
    tf = sh.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name = FONT
    r.font.size = Pt(10.5)
    r.font.bold = True
    r.font.color.rgb = rgb(fg_hex)


def add_notes(slide, note_text: str) -> None:
    ns = slide.notes_slide
    ns.notes_text_frame.text = note_text


def build_deck() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    make_slide1_bridge(ASSET_DIR / "slide1_bridge.png")
    make_slide3_data_splits(ASSET_DIR / "slide3_data_splits.png")
    make_slide5_lora_analogy(ASSET_DIR / "slide5_lora_analogy.png")
    make_slide6_pseudolabel(ASSET_DIR / "slide6_pseudolabel.png")
    make_slide7_tug_of_war(ASSET_DIR / "slide7_tug_of_war.png")
    make_slide9_results(ASSET_DIR / "slide9_results.png")
    make_slide10_metaphors_chart(ASSET_DIR / "slide10_metaphors_chart.png")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # -----------------------------------------------------------------------
    # SLIDE 1 — Cover
    # -----------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    set_bg(s1)
    top_bar = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    top_bar.fill.solid()
    top_bar.fill.fore_color.rgb = rgb(TEAL_HEX)
    top_bar.line.fill.background()

    add_pill(s1, 0.75, 1.30, 3.05, 0.36, "PROJECT 9  •  PUBLIC HEALTH AI", TEAL_SOFT, TEAL_HEX, TEAL_BG)
    add_text(
        s1, 0.75, 1.88, 6.2, 2.0,
        "Spotting Fake Health News\nin Low-Resource Languages",
        size=34, bold=True, color_hex=SLATE_HEX, line_spacing=1.12,
    )
    add_text(
        s1, 0.75, 3.88, 5.9, 1.0,
        "Teaching an AI using ONLY English labeled news\nso it can detect health misinformation in Swahili —\nfast, honest, and easy to run on a normal laptop.",
        size=14.8, color_hex=BODY_HEX, line_spacing=1.35,
    )

    add_pill(s1, 0.75, 5.08, 1.85, 0.38, "English → Swahili", BLUE_SOFT, BLUE_HEX, BLUE_BG)
    add_pill(s1, 2.75, 5.08, 1.85, 0.38, "Low-GPU (<4 GB)", LAV_SOFT, LAV_HEX, LAV_BG)
    add_pill(s1, 4.75, 5.08, 1.85, 0.38, "CPU-Only Demo", GREEN_SOFT, GREEN_HEX, GREEN_BG)

    add_text(s1, 0.75, 6.35, 6.0, 0.45,
             "MSc AI Research Project  •  Simple Visual Walkthrough  •  2026",
             size=11, color_hex=MUTED_HEX)

    s1.shapes.add_picture(str(ASSET_DIR / "slide1_bridge.png"), Inches(6.95), Inches(1.45), width=Inches(5.8))
    add_notes(s1, (
        "Welcome! This project is super simple to understand: we teach an AI to spot fake health news in Swahili "
        "WITHOUT having any human-labeled Swahili training data. We only give it English labeled news plus "
        "unlabeled Swahili articles, and it runs smoothly on a regular laptop."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 2 — The Problem (Super Simple!)
    # -----------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    set_bg(s2)
    add_header(s2, "The Problem", "Why Do We Need This Project?",
               "Health misinformation spreads in every language, but AI mostly speaks English.", 2)

    # Left card: English
    add_card(s2, 0.75, 1.95, 5.55, 3.20, WHITE_HEX, BLUE_BG, BLUE_HEX, "top")
    add_pill(s2, 1.10, 2.25, 2.05, 0.34, "HIGH-RESOURCE", BLUE_SOFT, BLUE_HEX, BLUE_BG)
    add_text(s2, 1.10, 2.75, 4.85, 0.55, "English Health News", size=22, bold=True, color_hex=SLATE_HEX)
    add_text(
        s2, 1.10, 3.38, 4.85, 1.5,
        "✓  Thousands of articles already checked by doctors\n"
        "✓  Many AI fact-checkers already work well\n"
        "✓  Easy to find datasets & benchmarks",
        size=14, color_hex=BODY_HEX, line_spacing=1.55,
    )

    # Right card: Swahili
    add_card(s2, 7.03, 1.95, 5.55, 3.20, WHITE_HEX, CORAL_BG, CORAL_HEX, "top")
    add_pill(s2, 7.38, 2.25, 2.05, 0.34, "LOW-RESOURCE", CORAL_SOFT, CORAL_HEX, CORAL_BG)
    add_text(s2, 7.38, 2.75, 4.85, 0.55, "Swahili Health Claims", size=22, bold=True, color_hex=SLATE_HEX)
    add_text(
        s2, 7.38, 3.38, 4.85, 1.5,
        "✗  Almost NO expert-labeled datasets exist\n"
        "✗  Paying doctors to label everything is slow & costly\n"
        "✗  False miracle-cure rumors spread unchecked",
        size=14, color_hex=BODY_HEX, line_spacing=1.55,
    )

    # Arrow between
    add_text(s2, 6.28, 3.20, 0.77, 0.6, "VS", size=16, bold=True, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)

    # Bottom Goal Banner
    add_card(s2, 0.75, 5.50, 11.83, 1.15, TEAL_SOFT, TEAL_BG, TEAL_HEX, "left")
    add_text(s2, 1.15, 5.69, 11.1, 0.34, "OUR BIG QUESTION", size=10.5, bold=True, color_hex=TEAL_HEX)
    add_text(
        s2, 1.15, 6.00, 11.1, 0.52,
        "Can we train an AI on English health news ONLY, and still catch fake health claims in Swahili?",
        size=17.5, bold=True, color_hex=SLATE_HEX,
    )
    add_notes(s2, (
        "Think of it like this: English has lots of school textbooks for AI (expert-labeled health news). "
        "Swahili has almost none. Paying doctors to label thousands of Swahili posts takes too long while "
        "fake cures and vaccine myths spread online. So our goal is: learn from English, detect in Swahili."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 3 — Data & "No Cheating" Rule
    # -----------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    set_bg(s3)
    add_header(s3, "The Data", "2,235 Real Health Articles — With a Strict 'No Cheating' Rule",
               "Source: FakeHealth (HealthStory + HealthRelease), translated offline to Swahili.", 3)

    add_card(s3, 0.70, 1.80, 11.93, 3.55, WHITE_HEX, BORDER_HEX)
    pic3 = s3.shapes.add_picture(str(ASSET_DIR / "slide3_data_splits.png"), Inches(0), Inches(1.94), height=Inches(3.26))
    pic3.left = int((Inches(13.333) - pic3.width) / 2)

    cards3 = [
        (0.70, "1. Original News Only", "We kept ONLY the real headline + opening paragraph (≤160 words).", BLUE_HEX, BLUE_BG),
        (4.80, "2. Zero Spoilers", "We DELETED all doctor review summaries so the AI can't cheat!", CORAL_HEX, CORAL_BG),
        (8.90, "3. Offline Translation", "Used MarianMT (en→sw) on our PC. 0 empty rows, 100% repeatable.", TEAL_HEX, TEAL_BG),
    ]
    for x, t, d, ac, bd in cards3:
        add_card(s3, x, 5.56, 3.73, 1.20, WHITE_HEX, bd, ac, "left")
        add_text(s3, x + 0.25, 5.71, 3.32, 0.34, t, size=12.8, bold=True, color_hex=SLATE_HEX)
        add_text(s3, x + 0.25, 6.06, 3.32, 0.62, d, size=11.0, color_hex=BODY_HEX, line_spacing=1.22)

    add_notes(s3, (
        "FakeHealth gives us 2,235 real health news articles rated by doctors (under 3 stars = fake/misinfo, "
        "3+ stars = reliable). Many careless projects accidentally feed the doctor's review summary into the AI, "
        "which is cheating! We threw those away completely and split the articles with zero overlap so the "
        "Final Exam (336 Swahili articles) is 100% fair."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 4 — How Our System Works (4 Easy Steps)
    # -----------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    set_bg(s4)
    add_header(s4, "Big Picture", "How Our System Works in 4 Simple Steps",
               "No complicated math needed — just four commonsense ideas stacked together.", 4)

    flow = [
        (0.65, "1", "Learn from\nEnglish", "Train a smart\nmultilingual AI\n(XLM-RoBERTa)\non 1,117 labeled\nEnglish articles.", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (3.68, "2", "Self-Practice\nin Swahili", "Let it guess 670\nunlabeled Swahili\narticles & study its\nmost confident picks.", AMBER_HEX, AMBER_SOFT, AMBER_BG),
        (6.71, "3", "Ignore the\nLanguage", "Play a tug-of-war\ngame (GRL) so it\nfocuses on truth,\nnot EN vs SW words.", LAV_HEX, LAV_SOFT, LAV_BG),
        (9.74, "4", "Test & Run\non CPU", "Grade it on 336\nSwahili articles + 25\nmetaphors. Run demo\nwith 0 MB GPU!", GREEN_HEX, GREEN_SOFT, GREEN_BG),
    ]
    for x, num, title, body, fg, soft, bd in flow:
        add_card(s4, x, 2.15, 2.75, 3.65, WHITE_HEX, bd, fg, "top")
        badge = s4.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.97), Inches(2.50), Inches(0.80), Inches(0.80))
        badge.fill.solid()
        badge.fill.fore_color.rgb = rgb(soft)
        badge.line.color.rgb = rgb(fg)
        badge.line.width = Pt(2)
        p = badge.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = num
        r.font.name = FONT
        r.font.size = Pt(24)
        r.font.bold = True
        r.font.color.rgb = rgb(fg)

        add_text(s4, x + 0.18, 3.48, 2.39, 0.72, title, size=16.5, bold=True, color_hex=SLATE_HEX, align=PP_ALIGN.CENTER, line_spacing=1.1)
        add_text(s4, x + 0.22, 4.30, 2.31, 1.35, body, size=11.8, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.32)

    for ax_x in [3.43, 6.46, 9.49]:
        add_text(s4, ax_x, 3.72, 0.24, 0.45, "→", size=20, bold=True, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)

    add_card(s4, 0.65, 6.08, 11.85, 0.68, TEAL_SOFT, TEAL_BG)
    add_text(s4, 0.90, 6.26, 11.35, 0.36,
             "Bonus: We also tested simpler baselines (mBERT & LaBSE) and few-shot learning so every comparison is fair!",
             size=12.5, bold=True, color_hex=TEAL_HEX, align=PP_ALIGN.CENTER)

    add_notes(s4, (
        "Here is the entire project in four steps. First, learn what fake health news looks like in English. "
        "Second, practice on unlabeled Swahili articles using the most confident guesses (pseudo-labeling). "
        "Third, force the AI to ignore which language a sentence is in (adversarial debiasing). "
        "Fourth, test honestly on Swahili and launch a lightweight demo on CPU."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 5 — Low-GPU / Normal Laptop Friendly!
    # -----------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    set_bg(s5)
    add_header(s5, "Laptop-Friendly", "How We Ran Everything With Almost No GPU Power",
               "Think of LoRA as adding tiny sticky notes instead of rewriting a 1,000-page textbook.", 5)

    add_card(s5, 0.70, 1.82, 11.93, 3.65, WHITE_HEX, BORDER_HEX)
    pic5 = s5.shapes.add_picture(str(ASSET_DIR / "slide5_lora_analogy.png"), Inches(0), Inches(1.96), height=Inches(3.34))
    pic5.left = int((Inches(13.333) - pic5.width) / 2)

    kpis = [
        (0.70, "0.11%", "Only 296K of 278M\nparameters updated (LoRA)", TEAL_HEX, TEAL_SOFT, TEAL_BG),
        (4.80, "1.3 – 3.7 GB", "Peak GPU memory during\ntraining (fits tiny GPUs!)", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (8.90, "0 MB GPU", "Live demo runs 100%\non regular CPU (248 ms)", GREEN_HEX, GREEN_SOFT, GREEN_BG),
    ]
    for x, big, sub, fg, bg, bd in kpis:
        add_card(s5, x, 5.65, 3.73, 1.15, bg, bd)
        add_text(s5, x + 0.15, 5.77, 3.43, 0.48, big, size=24, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s5, x + 0.15, 6.26, 3.43, 0.46, sub, size=10.8, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.18)

    add_notes(s5, (
        "Most tutorials say you need a $10,000 A100 GPU. We proved you don't! "
        "Using LoRA, we froze 99.89% of the model and only trained tiny 'sticky notes' (0.11%). "
        "Plus we caught a cool hardware trick: on a GTX 1660 Ti, turning off FP16 AMP & checkpointing made "
        "training 6.5× faster while still using under 3.7 GB VRAM. And the final demo needs ZERO GPU."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 6 — Secret Sauce #1: Pseudo-Labeling
    # -----------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    set_bg(s6)
    add_header(s6, "Secret Sauce #1", "Pseudo-Labeling: Learning Without Swahili Answer Keys",
               "The AI safely creates its own practice sheet from its highest-confidence guesses.", 6)

    add_card(s6, 0.65, 1.85, 12.03, 3.45, WHITE_HEX, BORDER_HEX)
    pic6 = s6.shapes.add_picture(str(ASSET_DIR / "slide6_pseudolabel.png"), Inches(0), Inches(1.96), height=Inches(3.20))
    pic6.left = int((Inches(13.333) - pic6.width) / 2)

    add_card(s6, 0.65, 5.52, 5.80, 1.24, GREEN_SOFT, GREEN_BG, GREEN_HEX, "left")
    add_text(s6, 0.92, 5.66, 5.30, 0.30, "WHY BALANCE MATTERS", size=10.5, bold=True, color_hex=GREEN_HEX)
    add_text(s6, 0.92, 5.96, 5.30, 0.68,
             "Early on, one seed guessed 670 Fake / 0 Real (collapse!).\nOur rank-based balance rule keeps BOTH classes healthy.",
             size=11.8, color_hex=BODY_HEX, line_spacing=1.28)

    add_card(s6, 6.88, 5.52, 5.80, 1.24, AMBER_SOFT, AMBER_BG, AMBER_HEX, "left")
    add_text(s6, 7.15, 5.66, 5.30, 0.30, "HONEST CHECK: HOW NOISY WERE THE GUESSES?", size=10.5, bold=True, color_hex=AMBER_HEX)
    add_text(s6, 7.15, 5.96, 5.30, 0.68,
             "Higher confidence = cleaner labels: noise dropped from\n37.0% (τ=0.53) to 28.8% (τ=0.59) — still noisy, so we report it!",
             size=11.8, color_hex=BODY_HEX, line_spacing=1.28)

    add_notes(s6, (
        "Pseudo-labeling is just self-practice! Imagine a student who learned English health facts trying to "
        "read 670 Swahili articles. They only write down the answers they feel most confident about, keeping "
        "a balanced mix of Fake and Real, and then study again for 2 rounds. We also checked secretly afterward "
        "how noisy those self-labels were: around 29% to 43% error — that honesty explains our final F1 limits."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 7 — Secret Sauce #2: Adversarial Debiasing (GRL)
    # -----------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    set_bg(s7)
    add_header(s7, "Secret Sauce #2", "Adversarial Debiasing: A Friendly Two-Player Game",
               "Teaching the AI to care about the MEANING of a health claim — not whether it's English or Swahili.", 7)

    add_card(s7, 0.70, 1.85, 11.93, 3.85, WHITE_HEX, BORDER_HEX)
    s7.shapes.add_picture(str(ASSET_DIR / "slide7_tug_of_war.png"), Inches(1.12), Inches(2.00), width=Inches(11.05))

    bullets7 = [
        (0.70, "What Problem It Solves", "Without this, XLM-R puts English & Swahili in two separate corners of its brain.", CORAL_HEX, CORAL_BG),
        (4.80, "The Clever Trick (GRL)", "A tiny switch multiplies the detective's feedback by −λ (negative!) so it confuses the language clue.", AMBER_HEX, AMBER_BG),
        (8.90, "Real Payoff", "Swahili & English moved 4.7× closer, boosting Fake-F1, top-10 triage, and stability!", TEAL_HEX, TEAL_BG),
    ]
    for x, t, d, ac, bd in bullets7:
        add_card(s7, x, 5.86, 3.73, 0.98, WHITE_HEX, bd, ac, "left")
        add_text(s7, x + 0.24, 5.98, 3.30, 0.28, t, size=11.5, bold=True, color_hex=SLATE_HEX)
        add_text(s7, x + 0.24, 6.26, 3.30, 0.50, d, size=10.3, color_hex=BODY_HEX, line_spacing=1.2)

    add_notes(s7, (
        "This sounds fancy ('Gradient Reversal Layer') but it's just a tug-of-war game! "
        "Player 1 tries to catch fake health news. Player 2 tries to guess whether the text is English or Swahili. "
        "Because of the GRL flip switch, the shared AI brain gets REWARDED for helping Player 1 and "
        "for fooling Player 2. That pushes English and Swahili together into one language-blind space!"
    ))

    # -----------------------------------------------------------------------
    # SLIDE 8 — Visual Proof: t-SNE Language Map
    # -----------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    set_bg(s8)
    add_header(s8, "Visual Proof", "Inside the AI's Brain: Do English & Swahili Overlap?",
               "Blue dots = English articles. Red triangles = exact Swahili translations. Closer = Better!", 8)

    add_card(s8, 0.55, 1.78, 12.23, 3.98, WHITE_HEX, BORDER_HEX)
    if TSNE_FIG.exists():
        pic8 = s8.shapes.add_picture(str(TSNE_FIG), Inches(0), Inches(1.90), height=Inches(3.74))
        pic8.left = int((Inches(13.333) - pic8.width) / 2)

    caps8 = [
        (0.55, "(a) LaBSE Reference", "Dots sit right on top of each other!\n99.7% matched • silhouette 0.043", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (4.74, "(b) XLM-R Before GRL", "Two separate islands — the AI\nclearly sees EN ≠ SW! (sil 0.553)", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (8.93, "(c) XLM-R After GRL", "Islands pull together! Gap 4.7×\nbigger • R@1 +25% • sil 0.490", GREEN_HEX, GREEN_SOFT, GREEN_BG),
    ]
    for x, t, d, fg, soft, bd in caps8:
        add_card(s8, x, 5.90, 3.85, 0.96, soft, bd)
        add_text(s8, x + 0.16, 6.02, 3.53, 0.28, t, size=12, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s8, x + 0.16, 6.32, 3.53, 0.48, d, size=10.4, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.2)

    add_notes(s8, (
        "This is my favorite slide — you can literally SEE the AI's brain! "
        "Each blue dot is an English article and its matching red triangle is the exact same article in Swahili. "
        "On the left, LaBSE puts them right on top of each other. In the middle, zero-shot XLM-R splits them into "
        "two completely separate islands. On the right, after our GRL tug-of-war game, the gap closes noticeably!"
    ))

    # -----------------------------------------------------------------------
    # SLIDE 9 — Swahili Exam Results
    # -----------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    set_bg(s9)
    add_header(s9, "Real Results", "How Well Did Each AI Score on the Swahili Final Exam?",
               "336 held-out Swahili articles — showing both raw (t=0.50) and validation-calibrated Macro-F1.", 9)

    add_card(s9, 0.65, 1.82, 7.85, 4.95, WHITE_HEX, BORDER_HEX)
    s9.shapes.add_picture(str(ASSET_DIR / "slide9_results.png"), Inches(0.80), Inches(2.22), width=Inches(7.55))

    right9 = [
        (1.82, "1. XLM-R Beats mBERT", "Higher across every zero-shot metric:\n+4.3% Macro-F1, +7.2% Fake-F1,\n+5.5% AUC (0.634 vs 0.579).", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (3.52, "2. GRL Wins Key Metrics", "EXP-07 (PL+GRL) hits #1 Fake-F1\n(52.2%), #1 Top-10 Triage (58.0%),\nand #1 transformer val-cal F1 (57.1%!).", TEAL_HEX, TEAL_SOFT, TEAL_BG),
        (5.22, "3. Simple LaBSE Is Strong!", "Pre-aligned LaBSE + a simple linear\nclassifier gets 60.4% raw Macro-F1\nbecause its EN↔SW map is so tight.", LAV_HEX, LAV_SOFT, LAV_BG),
    ]
    for y, t, d, fg, soft, bd in right9:
        add_card(s9, 8.78, y, 3.90, 1.50, WHITE_HEX, bd, fg, "left")
        add_text(s9, 9.05, y + 0.16, 3.45, 0.32, t, size=13, bold=True, color_hex=fg)
        add_text(s9, 9.05, y + 0.52, 3.45, 0.88, d, size=11.0, color_hex=BODY_HEX, line_spacing=1.28)

    add_notes(s9, (
        "Here are our real exam scores on 336 unseen Swahili articles! "
        "Note two honest points: First, why are scores in the 50–60% range, not 95%? Because we strictly banned "
        "doctor review spoilers — even English-only 5-fold CV gets 54.5%! Second, once calibrated on the tiny "
        "validation quiz, our full GRL model reaches 57.1% (+3.5 pts over zero-shot XLM-R, +4.2 pts over "
        "pseudo-labeling alone), though with 5 seeds the paired t-test p-value is 0.225 (not yet <0.05)."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 10 — Cultural Metaphors (Real Swahili Examples!)
    # -----------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    set_bg(s10)
    add_header(s10, "Error Analysis", "The Real-World Test: 25 Native Swahili Metaphors",
               "No translation used! Zero-shot XLM-R panicked and called ALL 25 'Fake' — our pipeline fixed that.", 10)

    add_card(s10, 0.65, 1.78, 12.03, 3.18, WHITE_HEX, BORDER_HEX)
    pic10 = s10.shapes.add_picture(str(ASSET_DIR / "slide10_metaphors_chart.png"), Inches(0), Inches(1.90), height=Inches(2.94))
    pic10.left = int((Inches(13.333) - pic10.width) / 2)

    quotes = [
        (0.65, "✅ CAUGHT  (CM-01 • Herbal)", "\"Dawa ya kienyeji... inasafisha tumbo na kutibu moyo.\"", "“Wild roots cleanse the stomach & cure heart disease.”  →  EXP-07: 83% Fake", GREEN_HEX, GREEN_SOFT, GREEN_BG),
        (4.74, "❌ MISSED  (CM-11 • Mixed Lang)", "\"Hii vaccine mpya... side effects kali... big pharma.\"", "Code-switching EN+SW anti-vaccine claim.  →  EXP-07: only 25% Fake!", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (8.83, "❌ FALSE ALARM  (CM-22 • Metaphor)", "\"Usingizi mzuri ni mafuta ya ubongo... saa 7–8.\"", "“Good sleep is fuel for the brain” (TRUE advice!)  →  EXP-07: 78% Fake!", AMBER_HEX, AMBER_SOFT, AMBER_BG),
    ]
    for x, tag, sw, en, fg, soft, bd in quotes:
        add_card(s10, x, 5.18, 3.85, 1.62, soft, bd, fg, "top")
        add_text(s10, x + 0.18, 5.34, 3.50, 0.28, tag, size=10.2, bold=True, color_hex=fg)
        add_text(s10, x + 0.18, 5.64, 3.50, 0.56, sw, size=10.5, bold=True, italic=True, color_hex=SLATE_HEX, line_spacing=1.18)
        add_text(s10, x + 0.18, 6.22, 3.50, 0.48, en, size=9.6, color_hex=BODY_HEX, line_spacing=1.18)

    add_notes(s10, (
        "This slide makes the audience really smile! We wrote 25 realistic Swahili health claims using local "
        "idioms and mixed English-Swahili slang. Zero-shot XLM-R panicked and flagged ALL 25 as Fake! "
        "Pseudo-labeling jumped +24.3 points to 61.8%. It nailed herbal cure-all claims 5 out of 5! "
        "Where it still struggled: mixed English-Swahili posts (like 'vaccine... big pharma') and true "
        "health advice that uses cute metaphors (like 'good sleep is fuel for the brain')."
    ))

    # -----------------------------------------------------------------------
    # SLIDE 11 — Summary, Honest Limits & Live Demo
    # -----------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    set_bg(s11)
    add_header(s11, "Takeaways", "What We Learned, Honest Limits & Live Demo",
               "Everything is reproducible, tested (7/7 pytest), Dockerized, and ready to run on CPU.", 11)

    # Card 1: What worked
    add_card(s11, 0.65, 1.92, 3.82, 3.70, WHITE_HEX, GREEN_BG, GREEN_HEX, "top")
    add_text(s11, 0.92, 2.22, 3.30, 0.40, "✅  What Worked", size=17, bold=True, color_hex=GREEN_HEX)
    add_text(
        s11, 0.92, 2.74, 3.30, 2.6,
        "• Built a fair EN → Swahili\n  pipeline with zero cheating\n"
        "• GRL pulled EN & SW 4.7×\n  closer & hit #1 Fake-F1 (52.2%)\n  & Top-10 triage (58.0%)\n"
        "• Broke all-Fake collapse on\n  native Swahili metaphors (+24 pts)\n"
        "• Ran smoothly on a normal GPU\n  (6.5× speedup, <3.7 GB VRAM)",
        size=11.4, color_hex=BODY_HEX, line_spacing=1.28,
    )

    # Card 2: Honest limits
    add_card(s11, 4.75, 1.92, 3.82, 3.70, WHITE_HEX, AMBER_BG, AMBER_HEX, "top")
    add_text(s11, 5.02, 2.22, 3.30, 0.40, "⚠️  Honest Limits", size=17, bold=True, color_hex=AMBER_HEX)
    add_text(
        s11, 5.02, 2.74, 3.30, 2.6,
        "• Swahili training text came\n  from MT (quirks like 'Alzheimer\n  Nebula' & 'KAMITUGA, KIVU')\n"
        "• Self-labels had 29–43% noise;\n  5-seed gains not yet p < 0.05\n"
        "• Dynamic INT8 hurt accuracy\n  (59.8% → 26.5%) — kept FP32!\n"
        "• Next: Combine LaBSE + XLM-R\n  & add real native reviewers",
        size=11.4, color_hex=BODY_HEX, line_spacing=1.28,
    )

    # Card 3: Live demo
    add_card(s11, 8.85, 1.92, 3.82, 3.70, WHITE_HEX, TEAL_BG, TEAL_HEX, "top")
    add_text(s11, 9.12, 2.22, 3.30, 0.40, "🚀  Try It Live (CPU)", size=17, bold=True, color_hex=TEAL_HEX)
    add_text(
        s11, 9.12, 2.78, 3.30, 1.25,
        "Paste any Swahili or English\nhealth claim in our web app.\n"
        "Runs 100% on CPU (0 MB GPU)!",
        size=12.5, color_hex=BODY_HEX, line_spacing=1.35,
    )
    add_card(s11, 9.12, 4.05, 3.28, 0.72, TEAL_SOFT, TEAL_BG)
    add_text(s11, 9.20, 4.24, 3.12, 0.36, "streamlit run app/demo.py",
             size=12.5, bold=True, color_hex=TEAL_HEX, align=PP_ALIGN.CENTER)
    add_text(s11, 9.12, 4.92, 3.28, 0.45, "Docker:  docker compose up --build",
             size=10.5, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)

    # Closing bar
    add_card(s11, 0.65, 5.88, 12.02, 0.85, BLUE_SOFT, BLUE_BG)
    add_text(s11, 0.90, 6.08, 11.52, 0.45,
             "Thank You!  Questions?   •   Research prototype only — not a medical tool. Raw FakeHealth text is not redistributed.",
             size=13, bold=True, color_hex=BLUE_HEX, align=PP_ALIGN.CENTER)

    add_notes(s11, (
        "To wrap up: we built an honest, reproducible system that learns ONLY from English health news "
        "and works on Swahili with zero native labels — all on a normal laptop! "
        "We openly documented where it works well and where it still needs human help. "
        "If there is time, let's launch the live CPU web demo and test a Swahili claim together!"
    ))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(PPTX_PATH)
    print(f"[PPT] Saved {len(prs.slides)}-slide presentation to: {PPTX_PATH}")


if __name__ == "__main__":
    build_deck()
