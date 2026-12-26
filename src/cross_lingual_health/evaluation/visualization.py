"""Publication-grade 300-DPI figures: pipeline diagram, alignment t-SNE, results & error taxonomy."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 150,
    }
)


def plot_fig1_pipeline(out_path: Path, meta_text: str = "") -> None:
    """Figure 1: End-to-end low-GPU cross-lingual transfer pipeline."""
    fig, ax = plt.subplots(figsize=(11.2, 4.4))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    boxes = [
        (0.25, 2.55, 1.85, 1.15, "#1E3A5F", "1. FakeHealth (EN)\nHealthStory +\nHealthRelease\n(original text only)"),
        (2.40, 2.55, 1.90, 1.15, "#2C6E91", "2. Disjoint Split\n50% EN train\n30% SW unlab\n5% val | 15% test"),
        (4.60, 2.55, 1.95, 1.15, "#2A9D8F", "3. MarianMT EN→SW\nopus-mt-en-sw\n(deterministic,\ncached locally)"),
        (6.85, 2.55, 1.95, 1.15, "#E9C46A", "4. Teacher Model\nXLM-R + LoRA (r=8)\nFP32 (TU116 optimal)\n(1.3–2.6 GB VRAM)"),
        (9.10, 2.55, 1.85, 1.15, "#F4A261", "5. Pseudo-Labeling\nClass-balanced\nconfidence gate τ\n(2 iterations)"),
        (2.40, 0.55, 2.65, 1.15, "#8E44AD", "6. Alignment Verification\nLaBSE EN–SW t-SNE\nCosine Sim & R@1\nBefore vs After GRL"),
        (5.45, 0.55, 2.75, 1.15, "#D1495B", "7. Adversarial Debiasing\nGRL Language Disc.\nλ(p): 0 → 0.15\n(EN vs SW invariant)"),
        (8.60, 0.55, 2.35, 1.15, "#264653", "8. CPU-Only Export\nMerge LoRA FP32 / INT8\n0 MB GPU VRAM\nStreamlit Demo"),
    ]

    for x, y, w, h, color, text in boxes:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.14",
            linewidth=1.2,
            edgecolor="#1B1B1B",
            facecolor=color,
            alpha=0.92,
        )
        ax.add_patch(patch)
        txt_color = "#111111" if color in ("#E9C46A", "#F4A261") else "#FFFFFF"
        ax.text(
            x + w / 2,
            y + h / 2,
            text,
            ha="center",
            va="center",
            color=txt_color,
            fontsize=8.2,
            fontweight="bold",
            linespacing=1.28,
        )

    arrow_kw = dict(arrowstyle="-|>,head_length=0.55,head_width=0.35", lw=1.6, color="#2B2D42")
    top_arrows = [
        ((2.16, 3.12), (2.36, 3.12)),
        ((4.36, 3.12), (4.56, 3.12)),
        ((6.61, 3.12), (6.81, 3.12)),
        ((8.86, 3.12), (9.06, 3.12)),
    ]
    for p1, p2 in top_arrows:
        ax.add_patch(FancyArrowPatch(p1, p2, **arrow_kw))

    # Downward flow from Pseudo-labeling to Adversarial Debiasing (clean center-top entry)
    ax.add_patch(
        FancyArrowPatch(
            (9.95, 2.48),
            (7.35, 1.77),
            connectionstyle="arc3,rad=-0.10",
            **arrow_kw,
        )
    )
    # Alignment check branch
    ax.add_patch(
        FancyArrowPatch(
            (5.57, 2.48),
            (3.72, 1.77),
            connectionstyle="arc3,rad=0.12",
            linestyle="--",
            **{**arrow_kw, "color": "#555555"},
        )
    )
    # Debiasing -> CPU INT8 Export
    ax.add_patch(FancyArrowPatch((8.26, 1.12), (8.56, 1.12), **arrow_kw))
    # Debiasing -> Alignment check (after)
    ax.add_patch(
        FancyArrowPatch(
            (5.38, 1.12),
            (5.11, 1.12),
            linestyle="--",
            **{**arrow_kw, "color": "#8E44AD"},
        )
    )

    ax.text(
        5.6,
        4.05,
        "Cross-Lingual Transfer Pipeline: English FakeHealth → Low-Resource Swahili (Local Low-GPU Architecture)",
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#1A1A1A",
    )
    footer = meta_text or "Zero leakage: reviewer titles/summaries excluded | Strict disjoint news_id splits | Deployment: CPU-only (0 MB GPU VRAM)"
    ax.text(5.6, 0.18, footer, ha="center", va="center", fontsize=8.0, color="#4A4A4A", style="italic")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _scatter_pair(ax, tsne_obj: Dict, metrics_obj: Dict, title: str) -> None:
    en_xy = np.asarray(tsne_obj["en_xy"])
    sw_xy = np.asarray(tsne_obj["sw_xy"])
    ax.scatter(en_xy[:, 0], en_xy[:, 1], c="#1F77B4", marker="o", s=26, alpha=0.72, label="English (EN)", edgecolors="none")
    ax.scatter(sw_xy[:, 0], sw_xy[:, 1], c="#E15759", marker="^", s=28, alpha=0.72, label="Swahili (SW)", edgecolors="none")
    # Connect a subtle subset of 30 parallel pairs to show semantic alignment distance
    step = max(1, len(en_xy) // 30)
    for i in range(0, len(en_xy), step):
        ax.plot([en_xy[i, 0], sw_xy[i, 0]], [en_xy[i, 1], sw_xy[i, 1]], color="#777777", alpha=0.18, lw=0.6)

    ax.set_title(title, fontweight="bold", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#CCCCCC")

    badge = (
        f"cos={metrics_obj['mean_diagonal_cosine']:.3f} | "
        f"R@1={metrics_obj['retrieval_r1']:.3f} | "
        f"lang sil={metrics_obj['language_silhouette_cosine']:.3f}"
    )
    ax.text(
        0.5,
        -0.06,
        badge,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F5F7FA", ec="#CBD5E1", lw=0.8),
    )


def plot_fig2_alignment_tsne(
    labse_payload: Dict, xlmr_ba_payload: Dict, out_path: Path
) -> None:
    """Figure 2: Side-by-side t-SNE of EN-SW alignment (LaBSE, XLM-R before & after GRL)."""
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.1))

    _scatter_pair(
        axes[0],
        labse_payload["tsne"],
        labse_payload["metrics"],
        "(a) LaBSE Reference Space",
    )
    _scatter_pair(
        axes[1],
        xlmr_ba_payload["before_exp04"]["tsne"],
        xlmr_ba_payload["before_exp04"]["metrics"],
        "(b) XLM-R Zero-Shot (EXP-04)",
    )
    if xlmr_ba_payload.get("after_exp07") is not None:
        _scatter_pair(
            axes[2],
            xlmr_ba_payload["after_exp07"]["tsne"],
            xlmr_ba_payload["after_exp07"]["metrics"],
            "(c) XLM-R + GRL Debiased (EXP-07)",
        )
    else:
        axes[2].axis("off")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.03))
    plt.subplots_adjust(top=0.84, bottom=0.14, wspace=0.12)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_results_and_errors(
    summary_df: pd.DataFrame,
    error_taxonomy_df: pd.DataFrame,
    best_cm: Dict,
    best_label: str,
    out_path: Path,
) -> None:
    """Figure 3: (a) Target-test Macro/Fake F1 bars, (b) Error taxonomy, (c) Best CM."""
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.5), gridspec_kw={"width_ratios": [1.45, 1.15, 0.85]})

    # Panel (a): Swahili Target-Test F1 comparison
    sw_df = summary_df[summary_df["eval_split"] == "target_test_sw"].copy()
    short_names = {
        "EXP-01": "LaBSE+LR",
        "EXP-02": "mBERT ZS",
        "EXP-04": "XLM-R ZS",
        "EXP-05a": "3-shot",
        "EXP-05b": "10-shot",
        "EXP-05c": "25-shot",
        "EXP-06": "Pseudo-Lbl",
        "EXP-07": "PL+GRL",
        "EXP-08": "CPU INT8",
    }
    sw_df["label"] = sw_df["exp_id"].map(lambda x: short_names.get(x, x))
    x = np.arange(len(sw_df))
    width = 0.37

    mf1 = sw_df["macro_f1_mean"].fillna(0).to_numpy()
    mf1_s = sw_df["macro_f1_std"].fillna(0).to_numpy()
    ff1 = sw_df["fake_f1_mean"].fillna(0).to_numpy()
    ff1_s = sw_df["fake_f1_std"].fillna(0).to_numpy()

    axes[0].bar(x - width / 2, mf1, width, yerr=mf1_s, capsize=2.5, label="Macro-F1", color="#264653", alpha=0.92)
    axes[0].bar(x + width / 2, ff1, width, yerr=ff1_s, capsize=2.5, label="Fake-F1 (pos)", color="#E76F51", alpha=0.92)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sw_df["label"], rotation=32, ha="right")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Score (mean ± std across seeds)")
    axes[0].set_title("(a) Swahili Target-Test Performance", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(loc="lower right")

    # Panel (b): Cultural metaphor & target-test error taxonomy
    if len(error_taxonomy_df) > 0:
        tax = error_taxonomy_df.sort_values("count", ascending=True)
        axes[1].barh(tax["error_category"], tax["count"], color="#457B9D", alpha=0.9)
        for i, v in enumerate(tax["count"]):
            axes[1].text(v + 0.15, i, str(int(v)), va="center", fontsize=8.0, fontweight="bold")
        axes[1].set_xlim(0, max(tax["count"].max() * 1.25, 3))
        axes[1].set_xlabel("Error Count")
        axes[1].set_title("(b) Error Taxonomy (Test + Metaphors)", fontweight="bold")
        axes[1].grid(axis="x", alpha=0.3)
    else:
        axes[1].axis("off")

    # Panel (c): Best model Confusion Matrix
    cm_mat = np.array([[best_cm["tn"], best_cm["fp"]], [best_cm["fn"], best_cm["tp"]]])
    im = axes[2].imshow(cm_mat, cmap="Blues", vmin=0)
    axes[2].set_xticks([0, 1])
    axes[2].set_yticks([0, 1])
    axes[2].set_xticklabels(["Pred Real", "Pred Fake"])
    axes[2].set_yticklabels(["True Real", "True Fake"])
    axes[2].set_title(f"(c) CM: {best_label}", fontweight="bold")
    thresh = cm_mat.max() / 2.0
    for i in range(2):
        for j in range(2):
            axes[2].text(
                j,
                i,
                f"{cm_mat[i, j]}",
                ha="center",
                va="center",
                color="white" if cm_mat[i, j] > thresh else "#111111",
                fontsize=12,
                fontweight="bold",
            )

    plt.tight_layout(pad=1.0)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
