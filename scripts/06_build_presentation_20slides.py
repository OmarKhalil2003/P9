"""Build an ultra-easy, airy, light-theme, one-idea-per-slide 20-slide PowerPoint for Project 9."""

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
OLD_ASSETS = OUT_DIR / "assets"
ASSET_DIR = OUT_DIR / "assets20"
PPTX_PATH = OUT_DIR / "Project9_Easy_20Slides.pptx"
TSNE_FIG = ROOT / "paper" / "figures" / "fig2_alignment_tsne.png"

# Calm, light, eye-appealing pastel palette
BG_HEX = "#FAFBFD"
WHITE_HEX = "#FFFFFF"
BORDER_HEX = "#E2E8F0"
SLATE_HEX = "#1E293B"
BODY_HEX = "#475569"
MUTED_HEX = "#64748B"

TEAL_HEX, TEAL_BG, TEAL_SOFT = "#0F766E", "#CCFBF1", "#F0FDFA"
BLUE_HEX, BLUE_BG, BLUE_SOFT = "#2563EB", "#DBEAFE", "#EFF6FF"
GREEN_HEX, GREEN_BG, GREEN_SOFT = "#15803D", "#DCFCE7", "#F0FDF4"
CORAL_HEX, CORAL_BG, CORAL_SOFT = "#DC2626", "#FEE2E2", "#FEF2F2"
AMBER_HEX, AMBER_BG, AMBER_SOFT = "#B45309", "#FEF3C7", "#FFFBEB"
LAV_HEX, LAV_BG, LAV_SOFT = "#6D28D9", "#EDE9FE", "#F5F3FF"

FONT = "Segoe UI"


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
# Custom Light-Theme Matplotlib Visuals (One Clear Idea Each)
# ---------------------------------------------------------------------------

def make_analogy_visual(out_path: Path) -> None:
    """Slide 4: Everyday analogy for Cross-Lingual Transfer."""
    fig, ax = plt.subplots(figsize=(10.4, 3.2))
    ax.set_xlim(0, 10.4)
    ax.set_ylim(0, 3.2)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE_HEX)

    # Box 1: Learn in English
    ax.add_patch(FancyBboxPatch((0.35, 0.72), 2.75, 1.85, boxstyle="round,pad=0.06,rounding_size=0.18",
                                fc=BLUE_SOFT, ec=BLUE_HEX, lw=1.8))
    ax.text(1.72, 2.15, "Step A  •  English", ha="center", va="center", fontsize=9.2, fontweight="bold", color=BLUE_HEX)
    ax.text(1.72, 1.62, "Spot Fake Clues", ha="center", va="center", fontsize=13.5, fontweight="bold", color=SLATE_HEX)
    ax.text(1.72, 1.08, "\"Miracle cure in 3 days!\"\n\"No side effects ever!\"\n(exaggeration patterns)", ha="center", va="center", fontsize=8.8, color=BODY_HEX, linespacing=1.32)

    # Middle Badge: Shared Meaning
    ax.add_patch(Circle((5.2, 1.64), 0.88, fc=LAV_SOFT, ec=LAV_HEX, lw=2.0))
    ax.text(5.2, 1.84, "Same", ha="center", va="center", fontsize=12.5, fontweight="bold", color=LAV_HEX)
    ax.text(5.2, 1.50, "Meaning", ha="center", va="center", fontsize=12.5, fontweight="bold", color=LAV_HEX)
    ax.text(5.2, 1.16, "Space!", ha="center", va="center", fontsize=10.5, color=MUTED_HEX)

    # Box 2: Recognize in Swahili
    ax.add_patch(FancyBboxPatch((7.30, 0.72), 2.75, 1.85, boxstyle="round,pad=0.06,rounding_size=0.18",
                                fc=TEAL_SOFT, ec=TEAL_HEX, lw=1.8))
    ax.text(8.67, 2.15, "Step B  •  Swahili", ha="center", va="center", fontsize=9.2, fontweight="bold", color=TEAL_HEX)
    ax.text(8.67, 1.62, "Same Red Flags!", ha="center", va="center", fontsize=13.5, fontweight="bold", color=SLATE_HEX)
    ax.text(8.67, 1.08, "\"Tiba ya muujiza!\"\n\"Bila kwenda hospitali!\"\n(caught automatically!)", ha="center", va="center", fontsize=8.8, color=BODY_HEX, linespacing=1.32)

    ax.add_patch(FancyArrowPatch((3.18, 1.64), (4.24, 1.64), arrowstyle="-|>,head_length=0.6,head_width=0.38", lw=2.2, color=BLUE_HEX))
    ax.add_patch(FancyArrowPatch((6.16, 1.64), (7.22, 1.64), arrowstyle="-|>,head_length=0.6,head_width=0.38", lw=2.2, color=TEAL_HEX))

    ax.text(5.2, 0.25, "Analogy: If you learn to spot a scam email in English, you can still spot the SAME scam trick in another language!",
            ha="center", va="center", fontsize=9.4, fontweight="bold", color=SLATE_HEX,
            bbox=dict(boxstyle="round,pad=0.25", fc=AMBER_SOFT, ec=AMBER_BG, lw=1.2))

    plt.tight_layout(pad=0.15)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_donut_and_stars(out_path: Path) -> None:
    """Slide 5: FakeHealth donut + 0-5 doctor star rating visual."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.25), gridspec_kw={"width_ratios": [1.0, 1.45]})
    fig.patch.set_facecolor(WHITE_HEX)

    # Left: Donut
    wedges, _ = ax1.pie(
        [1487, 748],
        colors=["#60A5FA", "#F87171"],
        startangle=90,
        wedgeprops=dict(width=0.38, edgecolor=WHITE_HEX, linewidth=3),
    )
    ax1.text(0, 0.08, "2,235", ha="center", va="center", fontsize=21, fontweight="bold", color=SLATE_HEX)
    ax1.text(0, -0.18, "unique articles", ha="center", va="center", fontsize=9.0, color=MUTED_HEX)
    ax1.set_title("Our Real Dataset Balance", fontsize=11.5, fontweight="bold", color=SLATE_HEX, pad=4)
    ax1.legend(wedges, ["Reliable: 1,487 (66.5%)", "Misinfo: 748 (33.5%)"],
               loc="lower center", bbox_to_anchor=(0.5, -0.17), frameon=False, fontsize=9.2)

    # Right: Star rating visual bar
    ax2.set_xlim(0, 6.2)
    ax2.set_ylim(0, 3.2)
    ax2.axis("off")
    ax2.text(3.1, 2.75, "How Doctors Graded Each Article (0–5 Stars)",
             ha="center", va="center", fontsize=11.5, fontweight="bold", color=SLATE_HEX)

    for s in range(6):
        is_fake = s < 3
        bg = CORAL_SOFT if is_fake else GREEN_SOFT
        ec = CORAL_HEX if is_fake else GREEN_HEX
        x = 0.28 + s * 0.96
        ax2.add_patch(FancyBboxPatch((x, 1.25), 0.78, 1.05, boxstyle="round,pad=0.04,rounding_size=0.14",
                                     fc=bg, ec=ec, lw=1.8))
        ax2.text(x + 0.39, 1.90, f"{s}", ha="center", va="center", fontsize=20, fontweight="bold", color=ec)
        ax2.text(x + 0.39, 1.48, "★" if s > 0 else "0★", ha="center", va="center", fontsize=10, color=ec)

    # Bracket labels with generous side padding
    ax2.add_patch(FancyBboxPatch((0.24, 0.44), 2.78, 0.58, boxstyle="round,pad=0.04,rounding_size=0.14",
                                 fc=CORAL_BG, ec=CORAL_HEX, lw=1.2))
    ax2.text(1.63, 0.73, "0–2 Stars = FAKE / Misinfo\n(Label 1)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color=CORAL_HEX, linespacing=1.18)

    ax2.add_patch(FancyBboxPatch((3.12, 0.44), 2.78, 0.58, boxstyle="round,pad=0.04,rounding_size=0.14",
                                 fc=GREEN_BG, ec=GREEN_HEX, lw=1.2))
    ax2.text(4.51, 0.73, "3–5 Stars = REAL / Reliable\n(Label 0)",
             ha="center", va="center", fontsize=8.0, fontweight="bold", color=GREEN_HEX, linespacing=1.18)

    plt.tight_layout(w_pad=1.8, pad=0.5)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_nocheat_visual(out_path: Path) -> None:
    """Slide 6: What we KEEP vs what we DELETE (zero spoilers!)."""
    fig, ax = plt.subplots(figsize=(10.2, 3.3))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(0, 3.3)
    ax.axis("off")
    fig.patch.set_facecolor(WHITE_HEX)

    # Left: Kept (Original Article)
    ax.add_patch(FancyBboxPatch((0.35, 0.45), 4.45, 2.45, boxstyle="round,pad=0.06,rounding_size=0.16",
                                fc=GREEN_SOFT, ec=GREEN_HEX, lw=2.0))
    ax.text(2.57, 2.55, "✓   KEPT  (Given to the AI)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=GREEN_HEX)
    ax.add_patch(FancyBboxPatch((0.65, 1.68), 3.85, 0.58, boxstyle="round,pad=0.03,rounding_size=0.1",
                                fc=WHITE_HEX, ec=GREEN_BG, lw=1.2))
    ax.text(2.57, 1.97, "Original News Headline", ha="center", va="center", fontsize=10.5, fontweight="bold", color=SLATE_HEX)
    ax.add_patch(FancyBboxPatch((0.65, 0.78), 3.85, 0.72, boxstyle="round,pad=0.03,rounding_size=0.1",
                                fc=WHITE_HEX, ec=GREEN_BG, lw=1.2))
    ax.text(2.57, 1.14, "First ~160 words of the actual article\n(URLs, emails & footers cleaned out)", ha="center", va="center", fontsize=9.2, color=BODY_HEX, linespacing=1.3)

    # Right: Deleted (Reviewer Spoilers!)
    ax.add_patch(FancyBboxPatch((5.40, 0.45), 4.45, 2.45, boxstyle="round,pad=0.06,rounding_size=0.16",
                                fc=CORAL_SOFT, ec=CORAL_HEX, lw=2.0))
    ax.text(7.62, 2.55, "✗   DELETED  (Spoilers / Cheating!)", ha="center", va="center", fontsize=11.5, fontweight="bold", color=CORAL_HEX)

    bad_items = [
        (1.90, "Doctor Review Title  (\"Jumps to conclusions!\")"),
        (1.32, "Expert Summary  (\"Fails 7 of 10 criteria\")"),
        (0.74, "Criteria Explanations  (Gives away answer!)"),
    ]
    for y, txt in bad_items:
        ax.add_patch(FancyBboxPatch((5.70, y), 3.85, 0.44, boxstyle="round,pad=0.03,rounding_size=0.09",
                                    fc=WHITE_HEX, ec=CORAL_BG, lw=1.2))
        ax.text(7.62, y + 0.22, txt, ha="center", va="center", fontsize=8.8, color=MUTED_HEX)
        ax.plot([5.82, 9.43], [y + 0.22, y + 0.22], color=CORAL_HEX, lw=1.6, alpha=0.65)

    plt.tight_layout(pad=0.15)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_splits_only_chart(out_path: Path) -> None:
    """Slide 7: Clean horizontal split chart with school-exam analogy."""
    fig, ax = plt.subplots(figsize=(9.8, 3.25))
    fig.patch.set_facecolor(WHITE_HEX)

    labels = [
        "Final Exam (SW)\nStrictly locked away!",
        "Mini-Quiz (SW)\nTune settings fairly",
        "Practice Pool (SW)\nNO answers shown",
        "Study Book (EN)\nONLY labeled training",
    ]
    vals = [336, 112, 670, 1117]
    pcts = ["15%", "5%", "30%", "50%"]
    cols = ["#34D399", "#FBBF24", "#A78BFA", "#60A5FA"]
    y = np.arange(len(labels))
    bars = ax.barh(y, vals, color=cols, height=0.58, edgecolor=WHITE_HEX)
    for b, v, p in zip(bars, vals, pcts):
        ax.text(v + 24, b.get_y() + b.get_height() / 2, f"{v:,} articles  ({p})",
                va="center", fontsize=10.5, fontweight="bold", color=SLATE_HEX)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.0, color=SLATE_HEX, fontweight="bold")
    ax.set_xlim(0, 1460)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title("2,235 Articles Divided Into 4 Separate Groups  •  0 Overlap Guaranteed!",
                 fontsize=11.5, fontweight="bold", color=SLATE_HEX, pad=10)

    plt.tight_layout(pad=0.6)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_lora_only_chart(out_path: Path) -> None:
    """Slide 11: LoRA sticky notes visual (0.11% vs 100%)."""
    fig, ax = plt.subplots(figsize=(9.6, 2.75))
    fig.patch.set_facecolor(WHITE_HEX)

    names = ["LoRA (Our Method)\nTiny Sticky Notes", "Full Fine-Tuning\nRewrite Whole Book"]
    vals = [0.296, 278.34]
    cols = ["#14B8A6", "#CBD5E1"]
    bars = ax.barh([0, 1], vals, color=cols, height=0.54, edgecolor=WHITE_HEX)
    ax.text(7, 0, "0.30 Million parameters   (only 0.11% — ~1 page out of 1,000!)",
            va="center", fontsize=10.8, fontweight="bold", color=TEAL_HEX)
    ax.text(278.34 + 7, 1, "278.3 Million\n(needs giant GPU!)",
            va="center", fontsize=9.8, fontweight="bold", color=MUTED_HEX)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(names, fontsize=10.5, fontweight="bold", color=SLATE_HEX)
    ax.set_xlim(0, 365)
    ax.set_xticks([])
    for sp in ("top", "right", "bottom"):
        ax.spines[sp].set_visible(False)
    ax.set_title("99.89% of the AI Stays Frozen — Only Tiny Adapters Learn!",
                 fontsize=11.5, fontweight="bold", color=SLATE_HEX, pad=10)

    plt.tight_layout(pad=0.5)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_speedup_only_chart(out_path: Path) -> None:
    """Slide 12: GTX 1660 Ti FP32 speedup chart."""
    fig, ax = plt.subplots(figsize=(8.8, 3.15))
    fig.patch.set_facecolor(WHITE_HEX)

    modes = [
        "Old Setup\n(FP16 + Checkpointing)",
        "FP16 Only\n(No Checkpointing)",
        "FP32 + Checkpointing\n(Batch 16)",
        "Our Winning Setup\n(FP32, Batch 16, No GC)",
    ]
    secs = [169.4, 112.7, 39.5, 25.9]
    cols = ["#FCA5A5", "#FCD34D", "#93C5FD", "#34D399"]
    bars = ax.bar(modes, secs, color=cols, width=0.58, edgecolor=WHITE_HEX)
    for i, (b, s) in enumerate(zip(bars, secs)):
        lbl = f"{s:.1f} s" + ("\n(6.5× faster!)" if i == 3 else "")
        ax.text(b.get_x() + b.get_width() / 2, s + 5, lbl,
                ha="center", va="bottom", fontsize=9.8, fontweight="bold",
                color=GREEN_HEX if i == 3 else SLATE_HEX)
    ax.set_ylim(0, 218)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Seconds per Training Round on a Normal GTX 1660 Ti (Lower = Faster!)",
                 fontsize=11.0, fontweight="bold", color=SLATE_HEX, pad=10)

    plt.tight_layout(pad=0.6)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


def make_collapse_and_noise_chart(out_path: Path) -> None:
    """Slide 14: Before/After collapse fix + noise rate by confidence threshold."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.25), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor(WHITE_HEX)

    # Panel 1: Collapse vs Balanced
    x = np.arange(2)
    w = 0.34
    fake_counts = [670, 241]
    real_counts = [0, 211]
    b1 = ax1.bar(x - w / 2, fake_counts, w, color="#F87171", label="Fake guesses")
    b2 = ax1.bar(x + w / 2, real_counts, w, color="#60A5FA", label="Real guesses")
    for b in list(b1) + list(b2):
        h = b.get_height()
        ax1.text(b.get_x() + b.get_width() / 2, h + 15, str(int(h)),
                 ha="center", fontsize=9.5, fontweight="bold", color=SLATE_HEX)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["Before Fix\n(Collapsed!)", "After Balance Fix\n(seed 202)"], fontsize=9.5, fontweight="bold", color=SLATE_HEX)
    ax1.set_ylim(0, 790)
    ax1.set_yticks([])
    for sp in ("top", "right", "left"):
        ax1.spines[sp].set_visible(False)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.8)
    ax1.set_title("Stopping 'All-Fake' Collapse", fontsize=11.0, fontweight="bold", color=SLATE_HEX, pad=8)

    # Panel 2: Threshold vs noise rate
    taus = ["τ = 0.53\n(135 kept)", "τ = 0.55\n(104 kept)", "τ = 0.57\n(104 kept)", "τ = 0.59\n(80 kept)"]
    noise = [37.0, 33.7, 33.7, 28.8]
    bars2 = ax2.bar(taus, noise, color=["#FCA5A5", "#FCD34D", "#FCD34D", "#34D399"], width=0.58)
    for b, n in zip(bars2, noise):
        ax2.text(b.get_x() + b.get_width() / 2, n + 1.0, f"{n:.1f}%",
                 ha="center", fontsize=9.8, fontweight="bold", color=SLATE_HEX)
    ax2.set_ylim(0, 48)
    ax2.set_yticks([])
    for sp in ("top", "right", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.set_title("Higher Confidence = Fewer Mistakes\n(Secret Diagnostic Noise Check)", fontsize=11.0, fontweight="bold", color=SLATE_HEX, pad=8)

    plt.tight_layout(w_pad=2.4, pad=0.6)
    plt.savefig(out_path, dpi=300, facecolor=WHITE_HEX, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# PowerPoint Helpers (Clean, Airy Light Theme)
# ---------------------------------------------------------------------------

def set_bg(slide, hex_color: str = BG_HEX) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = rgb(hex_color)


def add_header(slide, kicker: str, title: str, subtitle: str, slide_num: int, total: int = 20) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(TEAL_HEX)
    bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(0.30), Inches(2.75), Inches(0.30))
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
    r.font.size = Pt(9.2)
    r.font.bold = True
    r.font.color.rgb = rgb(TEAL_HEX)

    tb = slide.shapes.add_textbox(Inches(0.65), Inches(0.64), Inches(12.0), Inches(0.55))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = title
    r.font.name = FONT
    r.font.size = Pt(25.5)
    r.font.bold = True
    r.font.color.rgb = rgb(SLATE_HEX)

    sb = slide.shapes.add_textbox(Inches(0.65), Inches(1.19), Inches(12.0), Inches(0.38))
    tf = sb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    r = p.add_run()
    r.text = subtitle
    r.font.name = FONT
    r.font.size = Pt(13)
    r.font.color.rgb = rgb(MUTED_HEX)

    ft = slide.shapes.add_textbox(Inches(0.65), Inches(7.05), Inches(9.5), Inches(0.30))
    p = ft.text_frame.paragraphs[0]
    r = p.add_run()
    r.text = "Project 9  •  Cross-Lingual Health Misinformation Detection (EN → Swahili)"
    r.font.name = FONT
    r.font.size = Pt(9)
    r.font.color.rgb = rgb("#94A3B8")

    pg = slide.shapes.add_textbox(Inches(11.7), Inches(7.05), Inches(1.0), Inches(0.30))
    p = pg.text_frame.paragraphs[0]
    p.alignment = PP_ALIGN.RIGHT
    r = p.add_run()
    r.text = f"{slide_num} / {total}"
    r.font.name = FONT
    r.font.size = Pt(9.5)
    r.font.bold = True
    r.font.color.rgb = rgb(MUTED_HEX)


def add_card(slide, left: float, top: float, width: float, height: float,
             fill_hex: str = WHITE_HEX, border_hex: str = BORDER_HEX,
             accent_hex: str | None = None, accent_side: str = "top", radius: float = 0.06):
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.adjustments[0] = radius
    card.fill.solid()
    card.fill.fore_color.rgb = rgb(fill_hex)
    card.line.color.rgb = rgb(border_hex)
    card.line.width = Pt(1.0)
    if accent_hex:
        if accent_side == "top":
            strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.14), Inches(top + 0.01), Inches(width - 0.28), Inches(0.06))
        else:
            strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left + 0.01), Inches(top + 0.14), Inches(0.07), Inches(height - 0.28))
        strip.fill.solid()
        strip.fill.fore_color.rgb = rgb(accent_hex)
        strip.line.fill.background()
    return card


def add_text(slide, left: float, top: float, width: float, height: float, text: str,
             size: float = 13, bold: bool = False, italic: bool = False,
             color_hex: str = BODY_HEX, align=PP_ALIGN.LEFT, line_spacing: float = 1.24):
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


def add_pill(slide, left: float, top: float, width: float, height: float, text: str,
             bg_hex: str, fg_hex: str, border_hex: str, size: float = 10.2):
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
    r.font.size = Pt(size)
    r.font.bold = True
    r.font.color.rgb = rgb(fg_hex)


def add_centered_pic(slide, path: Path, top: float, height: float, center_x: float = 6.6665) -> None:
    pic = slide.shapes.add_picture(str(path), Inches(0), Inches(top), height=Inches(height))
    pic.left = int(Inches(center_x) - pic.width / 2)


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text


# ---------------------------------------------------------------------------
# Build All 20 Slides
# ---------------------------------------------------------------------------

def build_deck() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    make_analogy_visual(ASSET_DIR / "s04_analogy.png")
    make_donut_and_stars(ASSET_DIR / "s05_donut_stars.png")
    make_nocheat_visual(ASSET_DIR / "s06_nocheat.png")
    make_splits_only_chart(ASSET_DIR / "s07_splits.png")
    make_lora_only_chart(ASSET_DIR / "s11_lora.png")
    make_speedup_only_chart(ASSET_DIR / "s12_speedup.png")
    make_collapse_and_noise_chart(ASSET_DIR / "s14_collapse_noise.png")

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Cover
    s = prs.slides.add_slide(blank); set_bg(s)
    tb = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    tb.fill.solid(); tb.fill.fore_color.rgb = rgb(TEAL_HEX); tb.line.fill.background()
    add_pill(s, 0.75, 1.30, 3.15, 0.36, "PROJECT 9  •  PUBLIC HEALTH AI", TEAL_SOFT, TEAL_HEX, TEAL_BG)
    add_text(s, 0.75, 1.88, 6.2, 1.9, "Spotting Fake Health News\nin Low-Resource Languages",
             size=34, bold=True, color_hex=SLATE_HEX, line_spacing=1.12)
    add_text(s, 0.75, 3.88, 5.9, 1.05,
             "A super-simple, step-by-step guide:\nTeach an AI using ONLY English labeled news\nso it can check health claims in Swahili!",
             size=15, color_hex=BODY_HEX, line_spacing=1.36)
    add_pill(s, 0.75, 5.18, 1.85, 0.38, "English → Swahili", BLUE_SOFT, BLUE_HEX, BLUE_BG)
    add_pill(s, 2.75, 5.18, 1.85, 0.38, "Low-GPU (<4 GB)", LAV_SOFT, LAV_HEX, LAV_BG)
    add_pill(s, 4.75, 5.18, 1.85, 0.38, "CPU-Only Demo", GREEN_SOFT, GREEN_HEX, GREEN_BG)
    add_text(s, 0.75, 6.38, 6.0, 0.40, "MSc AI Research Project  •  20-Slide Beginner Walkthrough  •  2026",
             size=11, color_hex=MUTED_HEX)
    s.shapes.add_picture(str(OLD_ASSETS / "slide1_bridge.png"), Inches(6.95), Inches(1.45), width=Inches(5.8))
    add_notes(s, "Welcome! In 20 short, super-easy slides, we'll show how we teach an AI to catch fake health news in Swahili using ONLY English labeled examples — with zero jargon and a live demo that runs on a normal laptop CPU.")

    # SLIDE 2: Real-Life Story
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "The Story", "Imagine This Happens on a Family WhatsApp Group...",
               "This is the real-world public-health problem our project tries to solve.", 2)
    story = [
        (0.65, "1", "A Rumor Appears", "\"Boiled wild roots cure\nheart disease in 7 days!\nSkip the hospital!\"",
         "Written in Swahili & shared\nquickly on phones.", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (4.75, "2", "AI Misses It", "Most safety tools were\ntrained ONLY on English\nnews articles.",
         "So Swahili rumors slip\nright past unchecked.", AMBER_HEX, AMBER_SOFT, AMBER_BG),
        (8.85, "3", "Real People Hurt", "Someone delays real\ndoctor care because of\na convincing false post.",
         "Public health needs tools\nfor EVERY language.", TEAL_HEX, TEAL_SOFT, TEAL_BG),
    ]
    for x, n, t, q, note, fg, soft, bd in story:
        add_card(s, x, 1.98, 3.82, 3.85, WHITE_HEX, bd, fg, "top")
        b = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 1.54), Inches(2.30), Inches(0.74), Inches(0.74))
        b.fill.solid(); b.fill.fore_color.rgb = rgb(soft); b.line.color.rgb = rgb(fg); b.line.width = Pt(2)
        p = b.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = n; r.font.name = FONT; r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = rgb(fg)
        add_text(s, x + 0.2, 3.18, 3.42, 0.42, t, size=18, bold=True, color_hex=SLATE_HEX, align=PP_ALIGN.CENTER)
        add_card(s, x + 0.3, 3.72, 3.22, 1.15, soft, bd)
        add_text(s, x + 0.42, 3.88, 2.98, 0.90, q, size=12, bold=True, italic=True, color_hex=SLATE_HEX, align=PP_ALIGN.CENTER, line_spacing=1.28)
        add_text(s, x + 0.25, 5.02, 3.32, 0.65, note, size=11.5, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.25)
    for ax_x in [4.50, 8.60]:
        add_text(s, ax_x, 3.68, 0.24, 0.45, "→", size=22, bold=True, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)
    add_card(s, 0.65, 6.08, 12.02, 0.72, BLUE_SOFT, BLUE_BG)
    add_text(s, 0.90, 6.26, 11.52, 0.36, "Our mission: Help protect Swahili speakers WITHOUT waiting years for expensive manual labeling!",
             size=13.5, bold=True, color_hex=BLUE_HEX, align=PP_ALIGN.CENTER)
    add_notes(s, "Start with a relatable story. False miracle cures spread fast on WhatsApp and social media in Swahili, but most AI moderators only work well in English. When a rumor slips through, real people can delay hospital care.")

    # SLIDE 3: The Language Gap
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "The Problem", "Why Is Swahili Much Harder Than English?",
               "AI needs 'labeled examples' to learn — English has plenty, Swahili almost none.", 3)
    add_card(s, 0.75, 1.95, 5.55, 3.25, WHITE_HEX, BLUE_BG, BLUE_HEX, "top")
    add_pill(s, 1.10, 2.26, 2.05, 0.34, "HIGH-RESOURCE", BLUE_SOFT, BLUE_HEX, BLUE_BG)
    add_text(s, 1.10, 2.78, 4.85, 0.50, "English Health News", size=22, bold=True, color_hex=SLATE_HEX)
    add_text(s, 1.10, 3.42, 4.85, 1.50,
             "✓  Thousands of doctor-checked articles\n"
             "✓  Ready-made fact-check datasets\n"
             "✓  Strong AI detectors already exist",
             size=14.2, color_hex=BODY_HEX, line_spacing=1.60)
    add_card(s, 7.03, 1.95, 5.55, 3.25, WHITE_HEX, CORAL_BG, CORAL_HEX, "top")
    add_pill(s, 7.38, 2.26, 2.05, 0.34, "LOW-RESOURCE", CORAL_SOFT, CORAL_HEX, CORAL_BG)
    add_text(s, 7.38, 2.78, 4.85, 0.50, "Swahili Health Claims", size=22, bold=True, color_hex=SLATE_HEX)
    add_text(s, 7.38, 3.42, 4.85, 1.50,
             "✗  Almost NO doctor-labeled datasets\n"
             "✗  Paying experts to label is slow & pricey\n"
             "✗  Many communities stay unprotected",
             size=14.2, color_hex=BODY_HEX, line_spacing=1.60)
    add_text(s, 6.28, 3.22, 0.77, 0.60, "VS", size=17, bold=True, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)
    add_card(s, 0.75, 5.52, 11.83, 1.18, TEAL_SOFT, TEAL_BG, TEAL_HEX, "left")
    add_text(s, 1.15, 5.72, 11.1, 0.30, "OUR RESEARCH QUESTION", size=10.5, bold=True, color_hex=TEAL_HEX)
    add_text(s, 1.15, 6.02, 11.1, 0.52, "Can we train an AI on English labeled news ONLY, and still catch fake health claims in Swahili?",
             size=17.5, bold=True, color_hex=SLATE_HEX)
    add_notes(s, "This is called the 'low-resource gap'. Over 100 million people speak Swahili, yet there are hardly any labeled health misinformation datasets for it. Our single research question is right there in the teal box.")

    # SLIDE 4: What Is Cross-Lingual Transfer?
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Core Idea", "What Is 'Cross-Lingual Transfer' in Plain English?",
               "No magic! Just learning the tricks of fake news in one language and spotting them in another.", 4)
    add_card(s, 0.65, 1.88, 12.03, 3.70, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s04_analogy.png", top=2.04, height=3.36)
    tips4 = [
        (0.65, "Why Does It Work?", "Modern AI models read 100+ languages in one shared 'dictionary of meanings'.", BLUE_HEX, BLUE_BG),
        (4.74, "What Do We Save?", "Zero human Swahili labeling needed to get a working first version!", GREEN_HEX, GREEN_BG),
        (8.83, "What's the Catch?", "Words overlap, but cultures & slang differ — so we test those too!", AMBER_HEX, AMBER_BG),
    ]
    for x, t, d, ac, bd in tips4:
        add_card(s, x, 5.78, 3.85, 1.02, WHITE_HEX, bd, ac, "left")
        add_text(s, x + 0.25, 5.91, 3.40, 0.28, t, size=12, bold=True, color_hex=SLATE_HEX)
        add_text(s, x + 0.25, 6.22, 3.40, 0.50, d, size=10.8, color_hex=BODY_HEX, line_spacing=1.22)
    add_notes(s, "Before any jargon, here is the core idea: cross-lingual transfer simply means reusing what you learned in English when reading Swahili. Like spotting a scam email: 'send money now!' looks suspicious in ANY language.")

    # SLIDE 5: Meet FakeHealth
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "The Data", "Where Did Our Health News Come From?",
               "We used FakeHealth (Dai et al., 2020) — 2,235 real health articles graded by medical reviewers.", 5)
    add_card(s, 0.65, 1.82, 12.03, 3.66, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s05_donut_stars.png", top=1.96, height=3.36)
    add_card(s, 0.65, 5.66, 3.82, 1.12, BLUE_SOFT, BLUE_BG, BLUE_HEX, "left")
    add_text(s, 0.92, 5.82, 3.35, 0.30, "HealthStory (1,636 articles)", size=12.5, bold=True, color_hex=BLUE_HEX)
    add_text(s, 0.92, 6.14, 3.35, 0.52, "Everyday health news written by\nmainstream media outlets.", size=11, color_hex=BODY_HEX)
    add_card(s, 4.75, 5.66, 3.82, 1.12, LAV_SOFT, LAV_BG, LAV_HEX, "left")
    add_text(s, 5.02, 5.82, 3.35, 0.30, "HealthRelease (599 articles)", size=12.5, bold=True, color_hex=LAV_HEX)
    add_text(s, 5.02, 6.14, 3.35, 0.52, "Press releases sent out by\nuniversities, labs & companies.", size=11, color_hex=BODY_HEX)
    add_card(s, 8.85, 5.66, 3.82, 1.12, TEAL_SOFT, TEAL_BG, TEAL_HEX, "left")
    add_text(s, 9.12, 5.82, 3.35, 0.30, "License & Ethics", size=12.5, bold=True, color_hex=TEAL_HEX)
    add_text(s, 9.12, 6.14, 3.35, 0.52, "Research use only. Raw articles\nare NEVER pushed to Git!", size=11, color_hex=BODY_HEX)
    add_notes(s, "FakeHealth is a famous academic dataset graded from 0 to 5 stars by HealthNewsReview.org doctors. Articles under 3 stars are labeled Fake/Misinfo (label 1); 3 or more stars are Reliable (label 0). Notice two-thirds are reliable and one-third are unreliable.")

    # SLIDE 6: No Cheating Rule
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Clean Science", "Our Strict 'No Cheating' Rule (Zero Data Leakage)",
               "Some projects accidentally leave doctor spoilers inside the text — we deleted them completely!", 6)
    add_card(s, 0.65, 1.85, 12.03, 3.72, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s06_nocheat.png", top=2.02, height=3.36)
    add_card(s, 0.65, 5.78, 12.03, 0.98, TEAL_SOFT, TEAL_BG, TEAL_HEX, "left")
    add_text(s, 1.05, 5.95, 11.3, 0.66,
             "Why this makes our project MORE trustworthy:  If you leave reviewer comments in, AI scores look like 95% — but fail in real life!\n"
             "Our honest ~50–60% scores measure REAL claim reading (verified automatically by our pytest test suite!).",
             size=12.4, bold=True, color_hex=SLATE_HEX, line_spacing=1.35)
    add_notes(s, "This is a huge honesty point! Many papers accidentally include the doctor's review headline like 'This news story jumps to conclusions!' — that gives the answer away. We ONLY feed the original article headline and opening paragraph, verified by automated tests.")

    # SLIDE 7: Fair Splits
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Fair Testing", "How We Split the Articles (Like a Real School Exam)",
               "No article ever appears in two groups — the Final Exam stays 100% locked until grading.", 7)
    add_card(s, 0.65, 1.82, 12.03, 3.60, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s07_splits.png", top=1.96, height=3.32)
    ex = [
        (0.65, "Study Book (50%)", "1,117 English articles WITH\nanswers. AI studies from this.", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (3.69, "Practice Pool (30%)", "670 Swahili articles. Answers\nphysically deleted from file!", LAV_HEX, LAV_SOFT, LAV_BG),
        (6.73, "Mini-Quiz (5%)", "112 Swahili articles used to\npick best settings fairly.", AMBER_HEX, AMBER_SOFT, AMBER_BG),
        (9.77, "Final Exam (15%)", "336 Swahili articles. Locked\naway for honest final score!", GREEN_HEX, GREEN_SOFT, GREEN_BG),
    ]
    for x, t, d, fg, soft, bd in ex:
        add_card(s, x, 5.64, 2.90, 1.15, soft, bd, fg, "top")
        add_text(s, x + 0.16, 5.82, 2.58, 0.30, t, size=12, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.16, 6.14, 2.58, 0.56, d, size=10.5, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.24)
    add_notes(s, "Just like a student studying for an exam, the AI is only allowed to read the Study Book with answers. On the 670 Practice Pool Swahili articles, we physically stripped the answer column away! And the 336 Final Exam articles stay locked until the very end.")

    # SLIDE 8: Offline Translation
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Translation", "Turning Target Articles Into Swahili — Offline & Free",
               "We used Helsinki-NLP/opus-mt-en-sw (MarianMT) right on our own PC — no paid APIs!", 8)
    k8 = [
        (0.65, "0 Empty", "Every single article\ntranslated cleanly", GREEN_HEX, GREEN_SOFT, GREEN_BG),
        (3.69, "504 MB", "Tiny GPU memory used\n(less than 1/10 of card!)", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (6.73, "12 min", "All 1,268 target + map\narticles done offline", TEAL_HEX, TEAL_SOFT, TEAL_BG),
        (9.77, "100% Fixed", "Same exact output every\ntime (version pinned)", LAV_HEX, LAV_SOFT, LAV_BG),
    ]
    for x, big, sub, fg, soft, bd in k8:
        add_card(s, x, 1.88, 2.90, 1.32, soft, bd)
        add_text(s, x + 0.14, 2.04, 2.62, 0.48, big, size=23, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.14, 2.54, 2.62, 0.54, sub, size=10.8, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.22)

    # Real Good Example
    add_card(s, 0.65, 3.55, 12.03, 1.48, WHITE_HEX, GREEN_BG, GREEN_HEX, "left")
    add_pill(s, 0.95, 3.74, 2.2, 0.30, "✓  GREAT TRANSLATION", GREEN_SOFT, GREEN_HEX, GREEN_BG, 9.2)
    add_text(s, 0.95, 4.14, 5.4, 0.72, "English:  \"FDA approves better vaccine against\npainful shingles virus\"", size=12, color_hex=BODY_HEX)
    add_text(s, 6.45, 4.22, 0.4, 0.4, "→", size=18, bold=True, color_hex=GREEN_HEX, align=PP_ALIGN.CENTER)
    add_text(s, 6.95, 4.14, 5.4, 0.72, "Swahili:  \"FDA hukubali chanjo bora zaidi dhidi\nya virusi vya malengelenge yenye maumivu\"", size=12, bold=True, color_hex=SLATE_HEX)

    # Real Quirk Example
    add_card(s, 0.65, 5.26, 12.03, 1.48, WHITE_HEX, AMBER_BG, AMBER_HEX, "left")
    add_pill(s, 0.95, 5.45, 2.55, 0.30, "⚠️  HONEST MT QUIRK FOUND", AMBER_SOFT, AMBER_HEX, AMBER_BG, 9.2)
    add_text(s, 0.95, 5.85, 5.4, 0.72, "English:  \"THURSDAY\"  /  \"Alzheimer's\"\n/  U.S. city dateline", size=12, color_hex=BODY_HEX)
    add_text(s, 6.45, 5.93, 0.4, 0.4, "→", size=18, bold=True, color_hex=AMBER_HEX, align=PP_ALIGN.CENTER)
    add_text(s, 6.95, 5.85, 5.4, 0.72, "Swahili MT:  \"JUMAPILI\" (Sunday!)  /\n\"Alzheimer Nebula\"  /  \"KAMITUGA, KIVU\"!", size=12, bold=True, color_hex=SLATE_HEX)
    add_notes(s, "We translated the unlabeled Swahili pool, quiz, and exam locally using an open-source translator (MarianMT) so we never send misinformation to paid APIs. Look at the bottom box: machine translators make funny mistakes like turning 'THURSDAY' into 'Sunday' or inventing a town in Congo! That's why Slide 18 tests REAL native Swahili sentences too.")

    # SLIDE 9: Big Picture 4 Steps
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Big Picture", "Our Entire System in 4 Simple Steps",
               "Everything technical in our project is just one of these four commonsense steps.", 9)
    flow = [
        (0.65, "1", "Study in\nEnglish", "Train a smart\nmultilingual AI on\n1,117 English articles\nwith real labels.", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (3.68, "2", "Self-Practice\nin Swahili", "Guess 670 unlabeled\nSwahili articles &\nstudy the most\nconfident picks.", AMBER_HEX, AMBER_SOFT, AMBER_BG),
        (6.71, "3", "Ignore the\nLanguage", "Play a tug-of-war\ngame so the AI focuses\non truth clues, not\nEN vs SW words.", LAV_HEX, LAV_SOFT, LAV_BG),
        (9.74, "4", "Test & Run\non CPU", "Grade on 336 exam\narticles + 25 metaphors.\nLaunch web demo\nwith 0 MB GPU!", GREEN_HEX, GREEN_SOFT, GREEN_BG),
    ]
    for x, num, title, body, fg, soft, bd in flow:
        add_card(s, x, 2.08, 2.75, 3.72, WHITE_HEX, bd, fg, "top")
        badge = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.97), Inches(2.44), Inches(0.80), Inches(0.80))
        badge.fill.solid(); badge.fill.fore_color.rgb = rgb(soft); badge.line.color.rgb = rgb(fg); badge.line.width = Pt(2)
        p = badge.text_frame.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num; r.font.name = FONT; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = rgb(fg)
        add_text(s, x + 0.16, 3.44, 2.43, 0.72, title, size=17, bold=True, color_hex=SLATE_HEX, align=PP_ALIGN.CENTER, line_spacing=1.1)
        add_text(s, x + 0.22, 4.28, 2.31, 1.35, body, size=11.8, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.34)
    for ax_x in [3.43, 6.46, 9.49]:
        add_text(s, ax_x, 3.70, 0.24, 0.45, "→", size=20, bold=True, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)
    add_card(s, 0.65, 6.06, 11.85, 0.68, TEAL_SOFT, TEAL_BG)
    add_text(s, 0.90, 6.24, 11.35, 0.36, "Every next slide simply zooms into ONE of these four friendly steps!",
             size=13, bold=True, color_hex=TEAL_HEX, align=PP_ALIGN.CENTER)
    add_notes(s, "Pause here to orient the audience! That's literally the whole architecture: 1. Study English, 2. Self-practice Swahili, 3. Ignore language, 4. Test honestly and run on CPU.")

    # SLIDE 10: Meet the 3 AI Models
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "The Players", "Meet the 3 Multilingual AI Models We Compared",
               "We didn't just trust one model — we tested three different AI 'readers' head-to-head.", 10)
    models = [
        (0.65, "mBERT", "Older Baseline", "2019  •  104 languages",
         "• Reads Wikipedia text in\n  many languages\n• Good starting baseline\n• Smaller & older than XLM-R",
         "Best role:\nFair baseline to beat!", MUTED_HEX, "#F1F5F9", BORDER_HEX),
        (4.75, "XLM-RoBERTa", "Main Star Model", "2020  •  100 languages",
         "• Trained on massive web\n  text (much stronger!)\n• Great at subtle wording\n• Handles our PL + GRL tricks",
         "Best role:\nOur main detector!", TEAL_HEX, TEAL_SOFT, TEAL_BG),
        (8.85, "LaBSE", "Language Matcher", "2022  •  109 languages",
         "• Built specifically to pair\n  matching translations\n• EN & SW sit right on top\n  of each other!",
         "Best role:\nAlignment map & simple baseline!", BLUE_HEX, BLUE_SOFT, BLUE_BG),
    ]
    for x, name, tag, meta, body, role, fg, soft, bd in models:
        add_card(s, x, 1.92, 3.82, 4.78, WHITE_HEX, bd, fg, "top")
        add_pill(s, x + 0.95, 2.24, 1.92, 0.34, tag.upper(), soft, fg, bd, 9.2)
        add_text(s, x + 0.2, 2.72, 3.42, 0.50, name, size=24, bold=True, color_hex=SLATE_HEX, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.2, 3.22, 3.42, 0.32, meta, size=10.8, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.34, 3.74, 3.14, 1.65, body, size=12.4, color_hex=BODY_HEX, line_spacing=1.45)
        add_card(s, x + 0.28, 5.56, 3.26, 0.88, soft, bd)
        add_text(s, x + 0.38, 5.72, 3.06, 0.60, role, size=11.5, bold=True, color_hex=fg, align=PP_ALIGN.CENTER, line_spacing=1.22)
    add_notes(s, "Think of these three models like three students with different strengths: mBERT is an older multilingual reader (good baseline). XLM-RoBERTa is a stronger reader trained on way more text. LaBSE is a translation-matching specialist that puts English and Swahili sentences in the exact same spot.")

    # SLIDE 11: LoRA Sticky Notes
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Laptop Secret #1", "LoRA: Tiny 'Sticky Notes' Instead of Rewriting a Whole Book",
               "How we fine-tuned a giant 278-million-parameter AI on a regular laptop!", 11)
    add_card(s, 0.65, 1.88, 12.03, 3.18, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s11_lora.png", top=2.06, height=2.82)
    c11 = [
        (0.65, "Full Fine-Tuning (Hard)", "Like erasing & rewriting every page of a 1,000-page encyclopedia — huge memory & slow!", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (6.83, "LoRA Fine-Tuning (Smart!)", "Keep the encyclopedia locked. Stick tiny post-it notes on key pages — 99.89% frozen, 0.11% trained!", TEAL_HEX, TEAL_SOFT, TEAL_BG),
    ]
    for x, t, d, fg, soft, bd in c11:
        add_card(s, x, 5.30, 5.85, 1.44, soft, bd, fg, "left")
        add_text(s, x + 0.30, 5.50, 5.30, 0.36, t, size=15, bold=True, color_hex=fg)
        add_text(s, x + 0.30, 5.92, 5.30, 0.68, d, size=12.4, color_hex=BODY_HEX, line_spacing=1.32)
    add_notes(s, "This analogy always clicks immediately! XLM-RoBERTa has 278 million numbers inside it. Instead of changing all 278 million (which crashes normal laptops), LoRA freezes 99.89% of them and only trains 296,450 tiny 'sticky-note' numbers. Tiny checkpoints, super fast, and much less risk of forgetting Swahili!")

    # SLIDE 12: 6.5x Speedup
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Laptop Secret #2", "A Simple Benchmark Gave Us a 6.5× Speedup!",
               "Standard online advice ('turn on FP16 + checkpointing') was actually SLOW on our GTX 1660 Ti.", 12)
    add_card(s, 0.65, 1.84, 12.03, 3.64, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s12_speedup.png", top=1.98, height=3.34)
    k12 = [
        (0.65, "6.5× Faster", "169.4 s → 25.9 s per round\njust by measuring first!", GREEN_HEX, GREEN_SOFT, GREEN_BG),
        (4.75, "1.3 – 3.7 GB", "Peak GPU memory used\n(out of 6 GB total!)", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (8.85, "0 MB GPU", "Final web demo runs 100%\non a regular CPU!", TEAL_HEX, TEAL_SOFT, TEAL_BG),
    ]
    for x, big, sub, fg, soft, bd in k12:
        add_card(s, x, 5.68, 3.82, 1.12, soft, bd)
        add_text(s, x + 0.14, 5.79, 3.54, 0.46, big, size=23, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.14, 6.26, 3.54, 0.46, sub, size=10.6, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.18)
    add_notes(s, "Every blog tells you to turn on FP16 mixed precision. When we actually timed it on our laptop's GTX 1660 Ti (which doesn't have Tensor Cores), FP16 was 6.5× SLOWER than plain FP32! Measuring saved us hours and kept VRAM safely under 3.7 GB.")

    # SLIDE 13: Pseudo-Labeling
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Secret Sauce #1", "Pseudo-Labeling: Teaching the AI to Self-Practice",
               "When there are no Swahili answer keys, the AI safely creates a practice sheet from its best guesses.", 13)
    add_card(s, 0.65, 1.88, 12.03, 3.48, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, OLD_ASSETS / "slide6_pseudolabel.png", top=2.00, height=3.24)
    add_card(s, 0.65, 5.58, 5.82, 1.18, BLUE_SOFT, BLUE_BG, BLUE_HEX, "left")
    add_text(s, 0.94, 5.74, 5.30, 0.30, "IN PLAIN ENGLISH", size=10.5, bold=True, color_hex=BLUE_HEX)
    add_text(s, 0.94, 6.04, 5.30, 0.60, "Start from the trained English AI (warm-start) so it\ndoesn't forget what it already learned!", size=12, color_hex=BODY_HEX, line_spacing=1.28)
    add_card(s, 6.86, 5.58, 5.82, 1.18, TEAL_SOFT, TEAL_BG, TEAL_HEX, "left")
    add_text(s, 7.15, 5.74, 5.30, 0.30, "WHY CONFIDENCE MATTERS", size=10.5, bold=True, color_hex=TEAL_HEX)
    add_text(s, 7.15, 6.04, 5.30, 0.60, "We only keep the AI's MOST confident Swahili guesses\n(weighted by confidence × 0.70).", size=12, color_hex=BODY_HEX, line_spacing=1.28)
    add_notes(s, "Think of pseudo-labeling as self-study! After studying English, the AI reads 670 unlabeled Swahili articles and marks the ones it feels most sure about. Then it studies those together with the English book, and repeats Round 2.")

    # SLIDE 14: Collapse Fix & Noise Check
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Debugging Story", "We Caught a 'Lazy AI' Bug — & Measured Guess Noise",
               "Real research means checking what breaks inside, fixing it fairly, and reporting the honest error rate.", 14)
    add_card(s, 0.65, 1.84, 12.03, 3.64, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, ASSET_DIR / "s14_collapse_noise.png", top=1.98, height=3.34)
    add_card(s, 0.65, 5.68, 5.82, 1.12, CORAL_SOFT, CORAL_BG, CORAL_HEX, "left")
    add_text(s, 0.94, 5.82, 5.30, 0.30, "WHAT WENT WRONG (AND OUR FIX)", size=10.2, bold=True, color_hex=CORAL_HEX)
    add_text(s, 0.94, 6.12, 5.30, 0.56, "One run guessed 670 Fake / 0 Real! Our rank-balanced\nrule guarantees BOTH Fake & Real stay inside every batch.", size=11.4, color_hex=BODY_HEX)
    add_card(s, 6.86, 5.68, 5.82, 1.12, AMBER_SOFT, AMBER_BG, AMBER_HEX, "left")
    add_text(s, 7.15, 5.82, 5.30, 0.30, "SECRET ORACLE CHECK (DIAGNOSTIC ONLY)", size=10.2, bold=True, color_hex=AMBER_HEX)
    add_text(s, 7.15, 6.12, 5.30, 0.56, "Even confident guesses still have 29–43% noise.\nNever used in training — just logged honestly!", size=11.4, color_hex=BODY_HEX)
    add_notes(s, "During training, one seed got lazy and guessed 'Fake!' for all 670 articles! We fixed that cleanly with a rank-based class-balance rule. We also secretly logged how often the AI's guesses were wrong: 37% at τ=0.53, dropping to 28.8% at τ=0.59. That explains why self-training alone can't hit 95%!")

    # SLIDE 15: Adversarial Debiasing (GRL)
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Secret Sauce #2", "Adversarial Debiasing: A Friendly Two-Player Game",
               "Forcing the AI to ignore 'English vs Swahili' and look ONLY at misinformation clues.", 15)
    add_card(s, 0.65, 1.85, 12.03, 3.85, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, OLD_ASSETS / "slide7_tug_of_war.png", top=2.00, height=3.54)
    b15 = [
        (0.65, "Player 1: Fact Checker", "Says 'Fake' or 'Real'. The brain tries to make it RIGHT.", GREEN_HEX, GREEN_BG),
        (4.75, "Flip Switch: GRL (× −λ)", "Flips the detective's grade upside down during learning!", AMBER_HEX, AMBER_BG),
        (8.85, "Player 2: Language Detective", "Tries to guess 'EN or SW?'. The brain tries to FOOL it!", CORAL_HEX, CORAL_BG),
    ]
    for x, t, d, ac, bd in b15:
        add_card(s, x, 5.88, 3.82, 0.94, WHITE_HEX, bd, ac, "left")
        add_text(s, x + 0.25, 6.00, 3.36, 0.28, t, size=11.6, bold=True, color_hex=SLATE_HEX)
        add_text(s, x + 0.25, 6.29, 3.36, 0.44, d, size=10.6, color_hex=BODY_HEX)
    add_notes(s, "Adversarial debiasing sounds intimidating, so think of it as a game! Player 1 is the Fact Checker (we want it to win). Player 2 is a Language Detective trying to tell English apart from Swahili (we want to confuse it!). A tiny flip switch called GRL makes the AI brain hide the language so it focuses only on the health claim itself.")

    # SLIDE 16: t-SNE Visual Proof
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Visual Proof", "Inside the AI's Brain: Did the Two Languages Move Closer?",
               "Blue dots = English. Red triangles = exact same articles in Swahili. Closer together = BETTER!", 16)
    add_card(s, 0.55, 1.78, 12.23, 3.98, WHITE_HEX, BORDER_HEX)
    if TSNE_FIG.exists():
        add_centered_pic(s, TSNE_FIG, top=1.90, height=3.74)
    caps = [
        (0.55, "(a) LaBSE Reference", "Perfect overlap! Dots & triangles\nsit together (99.7% matched • sil 0.043)", BLUE_HEX, BLUE_SOFT, BLUE_BG),
        (4.74, "(b) XLM-R Before GRL", "Two separate islands — the AI\nstill separates EN vs SW! (sil 0.553)", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (8.93, "(c) XLM-R After GRL", "Islands pull closer! Gap 4.7× bigger\n• R@1 +25% • sil dropped to 0.490", GREEN_HEX, GREEN_SOFT, GREEN_BG),
    ]
    for x, t, d, fg, soft, bd in caps:
        add_card(s, x, 5.90, 3.85, 0.96, soft, bd)
        add_text(s, x + 0.14, 6.02, 3.57, 0.28, t, size=12, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.14, 6.32, 3.57, 0.46, d, size=10.3, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.2)
    add_notes(s, "Here is the proof you can see with your own eyes! Each blue dot has a twin red triangle (its exact Swahili translation). LaBSE on the left puts twins on top of each other. Zero-shot XLM-R in the middle puts English and Swahili on separate islands! After our GRL tug-of-war game on the right, the islands visibly pull closer together.")

    # SLIDE 17: Swahili Final Exam Results
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Final Exam", "How Well Did Each AI Score on 336 Unseen Swahili Articles?",
               "We show BOTH raw threshold (t=0.50) and quiz-calibrated scores (val-cal) for 100% honesty.", 17)
    add_card(s, 0.65, 1.82, 7.85, 4.95, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, OLD_ASSETS / "slide9_results.png", top=2.22, height=3.95, center_x=4.575)
    r17 = [
        (1.82, "1. XLM-R Beats mBERT", "+4.3% Macro-F1, +7.2% Fake-F1,\nand +5.5% AUC (0.634 vs 0.579)\nin strict zero-shot testing.", BLUE_HEX, BLUE_BG),
        (3.52, "2. GRL Wins Key Metrics", "EXP-07 (PL+GRL) hits #1 Fake-F1\n(52.2%), #1 Top-10 Triage (58.0%),\nand #1 transformer val-cal (57.1%!).", TEAL_HEX, TEAL_BG),
        (5.22, "3. Why LaBSE Hits 60.4%", "Pre-aligned LaBSE + a simple linear\nhead has zero logit drift because\nits EN↔SW map is already 99.7%!", LAV_HEX, LAV_BG),
    ]
    for y, t, d, fg, bd in r17:
        add_card(s, 8.78, y, 3.90, 1.50, WHITE_HEX, bd, fg, "left")
        add_text(s, 9.05, y + 0.16, 3.45, 0.32, t, size=13, bold=True, color_hex=fg)
        add_text(s, 9.05, y + 0.52, 3.45, 0.88, d, size=11.0, color_hex=BODY_HEX, line_spacing=1.28)
    add_notes(s, "Here are our real Final Exam scores on 336 held-out Swahili articles. Remember: scores are ~50–60% (NOT fake 95%!) because doctor spoilers were removed — even English-only 5-fold CV gets 54.5%! With quiz-calibration, our GRL model reaches 57.1% (+3.5 pts over zero-shot XLM-R, +4.2 pts over pseudo-labeling alone). With 5 seeds, paired t-test p=0.225 (directional gain, not yet <0.05).")

    # SLIDE 18: 25 Native Swahili Metaphors
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Stress Test", "25 Native Swahili Metaphors (Zero Translation Used!)",
               "Testing real-sounding idioms & slang — zero-shot XLM-R panicked and called ALL 25 'Fake'!", 18)
    add_card(s, 0.65, 1.84, 12.03, 3.55, WHITE_HEX, BORDER_HEX)
    add_centered_pic(s, OLD_ASSETS / "slide10_metaphors_chart.png", top=2.00, height=3.24)
    c18 = [
        (0.65, "Zero-Shot Panicked", "XLM-R ZS scored Real-F1 = 0.00!\nIt literally flagged EVERY claim Fake.", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (4.75, "Huge Jump (+24.3 pts!)", "Pseudo-labeling broke the panic\n(37.5% → 61.8% Macro-F1, 64% acc).", GREEN_HEX, GREEN_SOFT, GREEN_BG),
        (8.85, "Clear Next Focus", "Herbal myths: 5/5 (100%)!\nMixed slang & benign idioms: 2/5.", AMBER_HEX, AMBER_SOFT, AMBER_BG),
    ]
    for x, t, d, fg, soft, bd in c18:
        add_card(s, x, 5.62, 3.82, 1.15, soft, bd, fg, "top")
        add_text(s, x + 0.16, 5.80, 3.50, 0.30, t, size=12.5, bold=True, color_hex=fg, align=PP_ALIGN.CENTER)
        add_text(s, x + 0.16, 6.14, 3.50, 0.52, d, size=10.8, color_hex=BODY_HEX, align=PP_ALIGN.CENTER, line_spacing=1.22)
    add_notes(s, "Translated news is only half the story. So we wrote 25 natural Swahili health claims using traditional idioms, mixed English-Swahili slang, and harmless metaphors. Zero-shot XLM-R panicked and called all 25 Fake! Pseudo-labeling jumped +24.3 points to 61.8% and nailed herbal cure-alls 5 out of 5!")

    # SLIDE 19: Real Swahili Quotes (Hits vs Misses)
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Real Examples", "What the AI Actually Got Right — and Wrong — in Swahili",
               "Four real claims from our 25-case stress test, showing exact EXP-07 confidence scores.", 19)
    cards19 = [
        (0.65, 1.92, "✅  CAUGHT  (CM-01  •  Herbal Cure-All)",
         "\"Dawa ya kienyeji ya mizizi ya porini inasafisha tumbo kabisa na kutibu ugonjwa wowote wa moyo.\"",
         "Meaning: \"Wild roots completely cleanse the stomach & cure any heart disease.\"",
         "EXP-07 score: 83% Fake  →  Correctly flagged!", GREEN_HEX, GREEN_SOFT, GREEN_BG),
        (6.83, 1.92, "✅  PASSED  (CM-21  •  Vaccine Shield)",
         "\"Chanjo ni ngao ya mwili inayopunguza hatari ya kulazwa hospitalini kutokana na magonjwa.\"",
         "Meaning: \"A vaccine is a shield for the body that lowers hospitalization risk.\" (TRUE!)",
         "EXP-07 score: 49% Fake  →  Correctly cleared!", TEAL_HEX, TEAL_SOFT, TEAL_BG),
        (0.65, 4.46, "❌  MISSED  (CM-11  •  Code-Switching)",
         "\"Hii vaccine mpya inaleta side effects kali sana na hospitali wanapush drugs za big pharma.\"",
         "Meaning: Mixed EN+SW anti-vaccine rumor ('side effects', 'big pharma').",
         "EXP-07 score: 25% Fake  →  Mixed slang fooled it!", CORAL_HEX, CORAL_SOFT, CORAL_BG),
        (6.83, 4.46, "❌  FALSE ALARM  (CM-22  •  Benign Metaphor)",
         "\"Usingizi mzuri ni mafuta ya ubongo; watafiti wanapendekeza saa saba hadi nane kila usiku.\"",
         "Meaning: \"Good sleep is fuel for the brain; aim for 7–8 hours nightly.\" (TRUE!)",
         "EXP-07 score: 78% Fake  →  Cute metaphor tripped it!", AMBER_HEX, AMBER_SOFT, AMBER_BG),
    ]
    for x, y, tag, sw, en, res, fg, soft, bd in cards19:
        add_card(s, x, y, 5.85, 2.26, soft, bd, fg, "left")
        add_text(s, x + 0.28, y + 0.16, 5.32, 0.30, tag, size=11, bold=True, color_hex=fg)
        add_text(s, x + 0.28, y + 0.52, 5.32, 0.68, sw, size=11.6, bold=True, italic=True, color_hex=SLATE_HEX, line_spacing=1.22)
        add_text(s, x + 0.28, y + 1.24, 5.32, 0.50, en, size=10.6, color_hex=BODY_HEX, line_spacing=1.2)
        add_text(s, x + 0.28, y + 1.78, 5.32, 0.34, res, size=10.8, bold=True, color_hex=fg)
    add_notes(s, "Audience members love concrete examples! On the top row, the AI got both the wild-root cure-all myth AND the 'vaccine is a shield' true advice right. On the bottom row, mixed English-Swahili slang fooled it, and a harmless sleep metaphor triggered a false alarm. This shows why humans should stay in the loop!")

    # SLIDE 20: Honest Limits, Live Demo & Wrap-Up
    s = prs.slides.add_slide(blank); set_bg(s)
    add_header(s, "Wrap-Up", "Honest Limits, What's Next & Live CPU Demo",
               "Everything is saved, tested (7/7 pytest), Dockerized, and runs with 0 MB GPU!", 20)
    add_card(s, 0.65, 1.92, 3.82, 3.70, WHITE_HEX, GREEN_BG, GREEN_HEX, "top")
    add_text(s, 0.92, 2.22, 3.30, 0.38, "✅  What We Achieved", size=16.5, bold=True, color_hex=GREEN_HEX)
    add_text(s, 0.92, 2.74, 3.30, 2.65,
             "• Fair EN → SW pipeline\n  with zero cheating / leakage\n"
             "• GRL pulled EN & SW 4.7×\n  closer; #1 Fake-F1 (52.2%)\n  & Top-10 triage (58.0%)\n"
             "• Broke all-Fake panic on\n  Swahili metaphors (+24 pts)\n"
             "• Laptop-friendly: 6.5× faster\n  (<3.7 GB VRAM) + CPU demo",
             size=11.4, color_hex=BODY_HEX, line_spacing=1.30)

    add_card(s, 4.75, 1.92, 3.82, 3.70, WHITE_HEX, AMBER_BG, AMBER_HEX, "top")
    add_text(s, 5.02, 2.22, 3.30, 0.38, "⚠️  Honest Limits", size=16.5, bold=True, color_hex=AMBER_HEX)
    add_text(s, 5.02, 2.74, 3.30, 2.65,
             "• MT quirks ('Alzheimer Nebula',\n  'KAMITUGA, KIVU')\n"
             "• Pseudo-label noise 29–43%;\n  5-seed p = 0.225 (> 0.05)\n"
             "• Naive INT8 hurt accuracy\n  (59.8% → 26.5%) — kept FP32!\n"
             "• Next: LaBSE + XLM-R hybrid\n  & native Swahili reviewers",
             size=11.4, color_hex=BODY_HEX, line_spacing=1.30)

    add_card(s, 8.85, 1.92, 3.82, 3.70, WHITE_HEX, TEAL_BG, TEAL_HEX, "top")
    add_text(s, 9.12, 2.22, 3.30, 0.38, "🚀  Try Live Demo (CPU)", size=16.5, bold=True, color_hex=TEAL_HEX)
    add_text(s, 9.12, 2.78, 3.30, 1.15,
             "Paste any Swahili or English\nhealth claim in our web app.\nRuns 100% on CPU (248 ms)!",
             size=12.2, color_hex=BODY_HEX, line_spacing=1.36)
    add_card(s, 9.12, 4.02, 3.28, 0.72, TEAL_SOFT, TEAL_BG)
    add_text(s, 9.20, 4.21, 3.12, 0.36, "streamlit run app/demo.py",
             size=12.5, bold=True, color_hex=TEAL_HEX, align=PP_ALIGN.CENTER)
    add_text(s, 9.12, 4.92, 3.28, 0.45, "Docker:  docker compose up --build",
             size=10.5, color_hex=MUTED_HEX, align=PP_ALIGN.CENTER)

    add_card(s, 0.65, 5.88, 12.02, 0.85, BLUE_SOFT, BLUE_BG)
    add_text(s, 0.90, 6.08, 11.52, 0.45,
             "Thank You!  Questions?   •   Research prototype only — not medical advice. Raw FakeHealth text is not redistributed.",
             size=13, bold=True, color_hex=BLUE_HEX, align=PP_ALIGN.CENTER)
    add_notes(s, "Finish strong and humble! We delivered a clean, honest, reproducible system that learns from English and helps flag Swahili health misinformation on an ordinary laptop. Open the floor for questions — or switch to our live Streamlit CPU demo!")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    prs.save(PPTX_PATH)
    print(f"[PPT-20] Saved {len(prs.slides)}-slide presentation to: {PPTX_PATH}")


if __name__ == "__main__":
    build_deck()
