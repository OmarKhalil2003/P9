"""Stage 4: Cultural-metaphor error analysis (25 Swahili cases) + 3 publication figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_lingual_health.config import (
    CHECKPOINTS_DIR,
    DATA_DIR,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    ModelConfig,
    TrainingConfig,
    resolve_device,
)
from cross_lingual_health.evaluation.metrics import ExperimentRegistry, compute_metrics
from cross_lingual_health.evaluation.visualization import (
    plot_fig1_pipeline,
    plot_fig2_alignment_tsne,
    plot_fig3_results_and_errors,
)
from cross_lingual_health.models.classifier import CrossLingualMisinfoClassifier
from cross_lingual_health.training.trainer import CrossLingualTrainer


def classify_error_type(row: Dict) -> str:
    """Assign a structured error taxonomy bucket for cultural metaphors and test errors."""
    if row["source_type"] == "metaphor":
        cat = row["category"]
        if cat == "traditional_remedy_metaphor":
            return "Herbal/Traditional Metaphor"
        if cat == "bodily_impurity_metaphor":
            return "Bodily-Impurity Folk Idiom"
        if cat == "code_switching_sheng":
            return "EN-SW Code-Switching"
        if cat == "sensational_idiom":
            return "Sensational Clickbait Idiom"
        if cat == "benign_figurative_trap":
            return "Benign Figurative False-Pos"
    # Test set errors
    text_low = row["text_sw"].lower()
    if any(w in text_low for w in ("utafiti", "study", "clinical", "trial", "nature", "fda", "nih")):
        return "Test: Research-Tone Ambiguity"
    if row["expected_label"] == 1 and row["pred_label"] == 0:
        return "Test: Subtle Misinfo (FN)"
    return "Test: Over-Flagged Real (FP)"


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Stage 4: Error analysis and publication figures")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    device = resolve_device(args.device)

    metaphors_path = DATA_DIR / "cultural_metaphors_sw.json"
    with metaphors_path.open("r", encoding="utf-8") as f:
        metaphors = json.load(f)
    meta_texts = [m["text_sw"] for m in metaphors]
    meta_labels = [int(m["expected_label"]) for m in metaphors]

    registry = ExperimentRegistry(EXPERIMENTS_DIR)
    reg_data = registry.load()["experiments"]
    test_sw_df = pd.read_csv(ROOT / "data" / "processed" / "target_test_sw.csv")

    models_to_eval = []
    for exp_id in ("EXP-02", "EXP-04", "EXP-06", "EXP-07"):
        if exp_id in reg_data:
            seed = reg_data[exp_id].get("best_seed_by_val", 42)
            ckpt = CHECKPOINTS_DIR / f"{exp_id}_seed{seed}"
            if not ckpt.exists():
                ckpt = CHECKPOINTS_DIR / f"{exp_id}_seed42"
            if ckpt.exists():
                models_to_eval.append((exp_id, ckpt))

    metaphor_summary = {}
    metaphor_probs_by_exp = {}
    for exp_id, ckpt in models_to_eval:
        print(f"[Stage 4] Evaluating {exp_id} ({ckpt.name}) on {len(metaphors)} cultural metaphors...")
        model = CrossLingualMisinfoClassifier.load_light_checkpoint(ckpt, device=device)
        trainer = CrossLingualTrainer(
            model_cfg=model.config,
            train_cfg=TrainingConfig(eval_batch_size=16),
            device=device,
        )
        probs, _ = trainer.predict(model, meta_texts)
        metaphor_probs_by_exp[exp_id] = probs
        metaphor_summary[exp_id] = compute_metrics(meta_labels, probs, threshold=0.5)
        print(
            f"  -> Metaphor stress-test Macro-F1={metaphor_summary[exp_id]['macro_f1']:.4f} "
            f"Acc={metaphor_summary[exp_id]['accuracy']:.4f}"
        )
        del model

    # Determine primary model for detailed error breakdown
    primary_exp = "EXP-07" if "EXP-07" in metaphor_probs_by_exp else list(metaphor_probs_by_exp.keys())[-1]
    primary_probs = metaphor_probs_by_exp[primary_exp]

    detailed_cases = []
    error_rows = []
    for i, m in enumerate(metaphors):
        p = float(primary_probs[i])
        pred = 1 if p >= 0.5 else 0
        correct = pred == int(m["expected_label"])
        row = {
            **m,
            "primary_exp": primary_exp,
            "prob_fake_primary": round(p, 4),
            "pred_primary": pred,
            "correct_primary": correct,
            "probs_all_models": {
                eid: round(float(metaphor_probs_by_exp[eid][i]), 4)
                for eid in metaphor_probs_by_exp
            },
        }
        detailed_cases.append(row)
        if not correct:
            error_rows.append(
                {
                    "id": m["id"],
                    "source_type": "metaphor",
                    "category": m["category"],
                    "expected_label": m["expected_label"],
                    "pred_label": pred,
                    "prob_fake": round(p, 4),
                    "text_sw": m["text_sw"],
                }
            )

    # Also categorize high-confidence errors on target_test_sw using primary_exp seed-avg probs
    test_probs_all = np.mean(np.asarray(reg_data[primary_exp]["test_probs_per_seed"]), axis=0)
    y_test = test_sw_df["label"].to_numpy()
    preds_test = (test_probs_all >= 0.5).astype(int)
    test_err_records = []
    for idx in range(len(test_sw_df)):
        if preds_test[idx] != y_test[idx]:
            conf = float(test_probs_all[idx] if preds_test[idx] == 1 else 1.0 - test_probs_all[idx])
            test_err_records.append(
                {
                    "id": str(test_sw_df.iloc[idx]["news_id"]),
                    "source_type": "target_test",
                    "category": "target_test",
                    "expected_label": int(y_test[idx]),
                    "pred_label": int(preds_test[idx]),
                    "prob_fake": round(float(test_probs_all[idx]), 4),
                    "confidence": round(conf, 4),
                    "text_sw": str(test_sw_df.iloc[idx]["text_sw"])[:240],
                }
            )
    error_rows.extend(test_err_records)

    for r in error_rows:
        r["error_category"] = classify_error_type(r)

    tax_df = (
        pd.DataFrame(error_rows)
        .groupby("error_category", as_index=False)
        .size()
        .rename(columns={"size": "count"})
        .sort_values("count", ascending=False)
    )
    tax_df.to_csv(EXPERIMENTS_DIR / "error_taxonomy.csv", index=False)

    analysis_payload = {
        "primary_exp": primary_exp,
        "n_metaphor_cases": len(metaphors),
        "metaphor_metrics_by_exp": metaphor_summary,
        "n_primary_metaphor_errors": sum(1 for c in detailed_cases if not c["correct_primary"]),
        "n_primary_target_test_errors": len(test_err_records),
        "detailed_metaphor_cases": detailed_cases,
        "top_confident_test_errors": sorted(
            test_err_records, key=lambda x: -x["confidence"]
        )[:15],
    }
    with (EXPERIMENTS_DIR / "metaphor_error_analysis.json").open("w", encoding="utf-8") as f:
        json.dump(analysis_payload, f, indent=2, ensure_ascii=False)

    # Category-level breakdown for primary model
    cat_breakdown = {}
    for c in detailed_cases:
        cat = c["category"]
        cat_breakdown.setdefault(cat, {"total": 0, "correct": 0})
        cat_breakdown[cat]["total"] += 1
        cat_breakdown[cat]["correct"] += int(c["correct_primary"])
    print("\n[Stage 4] Category accuracy on cultural metaphors:", json.dumps(cat_breakdown, indent=2))

    # Generate Figures 1, 2, 3
    summary_df = registry.export_summary_csv()
    with (EXPERIMENTS_DIR / "alignment_tsne_labse.json").open("r", encoding="utf-8") as f:
        labse_payload = json.load(f)
    with (EXPERIMENTS_DIR / "alignment_xlmr_before_after.json").open("r", encoding="utf-8") as f:
        xlmr_ba_payload = json.load(f)

    # Best confusion matrix from primary_exp seed-averaged test predictions
    best_metrics_avg = compute_metrics(y_test, test_probs_all, threshold=0.5)
    plot_fig1_pipeline(FIGURES_DIR / "fig1_pipeline.png")
    plot_fig2_alignment_tsne(
        labse_payload, xlmr_ba_payload, FIGURES_DIR / "fig2_alignment_tsne.png"
    )
    plot_fig3_results_and_errors(
        summary_df=summary_df,
        error_taxonomy_df=tax_df,
        best_cm=best_metrics_avg["confusion_matrix"],
        best_label=f"{primary_exp} (5-seed ens)",
        out_path=FIGURES_DIR / "fig3_error_taxonomy.png",
    )
    print(f"[Stage 4] Saved 3 publication figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
