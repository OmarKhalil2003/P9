"""Stage 2: Cross-lingual alignment verification + Baselines (EXP-01 through EXP-05)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_lingual_health.config import (
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    MODEL_REGISTRY,
    PROCESSED_DATA_DIR,
    SEEDS,
    ModelConfig,
    TrainingConfig,
    resolve_device,
    set_seed,
)
from cross_lingual_health.embeddings.alignment import CrossLingualEmbedder
from cross_lingual_health.evaluation.metrics import (
    ExperimentRegistry,
    aggregate_seed_metrics,
    compute_metrics,
    tune_binary_threshold,
)
from cross_lingual_health.training.trainer import CrossLingualTrainer


def run_zero_shot_suite(
    exp_id: str,
    name: str,
    backbone_key: str,
    en_df: pd.DataFrame,
    val_sw_df: pd.DataFrame,
    test_sw_df: pd.DataFrame,
    seeds: List[int],
    device,
    train_cfg: TrainingConfig,
    save_teachers: bool = False,
) -> Dict:
    model_cfg = ModelConfig(backbone_key=backbone_key, use_adversarial=False)
    trainer = CrossLingualTrainer(model_cfg=model_cfg, train_cfg=train_cfg, device=device)
    seed_runs = []
    all_test_probs = []
    param_info = None

    for seed in seeds:
        print(f"\n[{exp_id}] {name} | seed={seed} (strict 0 labeled SW used)")
        en_tr, en_va = train_test_split(
            en_df,
            test_size=0.10,
            stratify=en_df["label"],
            random_state=seed,
        )
        ckpt_dir = CHECKPOINTS_DIR / f"{exp_id}_seed{seed}" if save_teachers else None
        model, info = trainer.train_supervised(
            train_texts=en_tr["text_en"].tolist(),
            train_labels=en_tr["label"].tolist(),
            val_texts=en_va["text_en"].tolist(),
            val_labels=en_va["label"].tolist(),
            seed=seed,
            save_dir=ckpt_dir,
        )
        param_info = info["params"]
        val_probs, _ = trainer.predict(model, val_sw_df["text_sw"].tolist())
        test_probs, _ = trainer.predict(model, test_sw_df["text_sw"].tolist())
        # Report strictly at fixed 0.50 threshold for pure zero-shot honesty
        m_test = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=0.5)
        m_test_tuned_t, _ = tune_binary_threshold(val_sw_df["label"].tolist(), val_probs)
        m_test_cal = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=m_test_tuned_t)

        print(
            f"  -> Test SW (t=0.50) Macro-F1={m_test['macro_f1']:.4f} "
            f"Fake-F1={m_test['fake_f1']:.4f} AUC={m_test['roc_auc']} "
            f"VRAM={info['peak_vram_mb']:.0f}MB ({info['duration_sec']:.1f}s)"
        )
        row = {
            **m_test,
            "val_calibrated_macro_f1": m_test_cal["macro_f1"],
            "val_calibrated_threshold": m_test_tuned_t,
            "seed": seed,
            "peak_vram_mb": info["peak_vram_mb"],
            "duration_sec": info["duration_sec"],
            "best_val_macro_f1": info["best_val_macro_f1"],
            "epochs_run": info["epochs_run"],
        }
        seed_runs.append(row)
        all_test_probs.append([round(float(p), 5) for p in test_probs])

        del model

    return {
        "name": name,
        "model": MODEL_REGISTRY[backbone_key]["name"],
        "setting": "zero_shot_lora",
        "eval_split": "target_test_sw",
        "n_seeds": len(seeds),
        "params": param_info,
        "aggregate": aggregate_seed_metrics(seed_runs),
        "seed_runs": seed_runs,
        "test_probs_per_seed": all_test_probs,
    }


def run_english_5fold_cv(
    en_df: pd.DataFrame, device, train_cfg: TrainingConfig, seed: int = 42
) -> Dict:
    """EXP-03: 5-Fold Stratified Cross-Validation on English FakeHealth source split."""
    model_cfg = ModelConfig(backbone_key="xlmr", use_adversarial=False)
    trainer = CrossLingualTrainer(model_cfg=model_cfg, train_cfg=train_cfg, device=device)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    X = en_df["text_en"].to_numpy()
    y = en_df["label"].to_numpy()
    fold_runs = []

    for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(X, y), start=1):
        print(f"\n[EXP-03] XLM-R + LoRA English 5-Fold CV | fold={fold_idx}/5")
        cv_cfg = TrainingConfig(**{**train_cfg.__dict__, "epochs": 5, "patience": 2})
        cv_trainer = CrossLingualTrainer(model_cfg=model_cfg, train_cfg=cv_cfg, device=device)
        model, info = cv_trainer.train_supervised(
            train_texts=X[tr_idx].tolist(),
            train_labels=y[tr_idx].tolist(),
            val_texts=X[va_idx].tolist(),
            val_labels=y[va_idx].tolist(),
            seed=seed + fold_idx,
        )
        probs, _ = cv_trainer.predict(model, X[va_idx].tolist())
        m = compute_metrics(y[va_idx].tolist(), probs, threshold=0.5)
        print(
            f"  -> Fold {fold_idx} EN Macro-F1={m['macro_f1']:.4f} "
            f"Fake-F1={m['fake_f1']:.4f} AUC={m['roc_auc']} "
            f"VRAM={info['peak_vram_mb']:.0f}MB"
        )
        fold_runs.append(
            {
                **m,
                "fold": fold_idx,
                "peak_vram_mb": info["peak_vram_mb"],
                "duration_sec": info["duration_sec"],
            }
        )
        del model

    return {
        "name": "XLM-R + LoRA (English 5-Fold CV)",
        "model": MODEL_REGISTRY["xlmr"]["name"],
        "setting": "english_5fold_cv",
        "eval_split": "en_train_cv",
        "n_seeds": 5,
        "aggregate": aggregate_seed_metrics(fold_runs),
        "fold_runs": fold_runs,
    }


def sample_k_shot(
    val_sw_df: pd.DataFrame, k_per_class: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sample k labeled Swahili examples per class from target_val (disjoint from test!)."""
    rng = np.random.default_rng(seed)
    chosen_idx = []
    for cls in (0, 1):
        pool = val_sw_df.index[val_sw_df["label"] == cls].to_numpy()
        k_eff = min(k_per_class, len(pool))
        pick = rng.choice(pool, size=k_eff, replace=False)
        chosen_idx.extend(pick.tolist())
    few_df = val_sw_df.loc[chosen_idx].reset_index(drop=True)
    rem_df = val_sw_df.drop(index=chosen_idx).reset_index(drop=True)
    if len(rem_df) < 10:
        rem_df = val_sw_df.copy()
    return few_df, rem_df


def run_few_shot_suite(
    exp_id: str,
    k_per_class: int,
    en_df: pd.DataFrame,
    val_sw_df: pd.DataFrame,
    test_sw_df: pd.DataFrame,
    seeds: List[int],
    device,
    train_cfg: TrainingConfig,
) -> Dict:
    """Few-shot target adaptation: EN train + k-shot Swahili per class from target_val."""
    model_cfg = ModelConfig(backbone_key="xlmr", use_adversarial=False)
    trainer = CrossLingualTrainer(model_cfg=model_cfg, train_cfg=train_cfg, device=device)
    seed_runs = []
    all_test_probs = []

    for seed in seeds:
        print(f"\n[{exp_id}] XLM-R + LoRA {k_per_class}-shot/class SW | seed={seed}")
        few_df, rem_val_df = sample_k_shot(val_sw_df, k_per_class=k_per_class, seed=seed)
        comb_texts = en_df["text_en"].tolist() + few_df["text_sw"].tolist()
        comb_labels = en_df["label"].tolist() + few_df["label"].tolist()
        # Slightly upweight precious target-language shots (3x)
        comb_weights = [1.0] * len(en_df) + [3.0] * len(few_df)

        model, info = trainer.train_supervised(
            train_texts=comb_texts,
            train_labels=comb_labels,
            train_weights=comb_weights,
            val_texts=rem_val_df["text_sw"].tolist(),
            val_labels=rem_val_df["label"].tolist(),
            seed=seed,
        )
        test_probs, _ = trainer.predict(model, test_sw_df["text_sw"].tolist())
        m = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=0.5)
        print(
            f"  -> Test SW Macro-F1={m['macro_f1']:.4f} Fake-F1={m['fake_f1']:.4f} "
            f"AUC={m['roc_auc']} ({info['duration_sec']:.1f}s)"
        )
        seed_runs.append(
            {
                **m,
                "seed": seed,
                "k_per_class": k_per_class,
                "n_target_labels": len(few_df),
                "peak_vram_mb": info["peak_vram_mb"],
                "duration_sec": info["duration_sec"],
            }
        )
        all_test_probs.append([round(float(p), 5) for p in test_probs])
        del model

    return {
        "name": f"XLM-R + LoRA ({k_per_class}-shot/class SW)",
        "model": MODEL_REGISTRY["xlmr"]["name"],
        "setting": f"few_shot_{k_per_class}",
        "eval_split": "target_test_sw",
        "n_seeds": len(seeds),
        "aggregate": aggregate_seed_metrics(seed_runs),
        "seed_runs": seed_runs,
        "test_probs_per_seed": all_test_probs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Alignment verification and baselines")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--skip-cv", action="store_true")
    parser.add_argument("--skip-exp01", action="store_true")
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    args = parser.parse_args()

    set_seed(42)
    device = resolve_device(args.device)
    print(f"[Stage 2] Device: {device} | Seeds: {args.seeds}")

    en_df = pd.read_csv(PROCESSED_DATA_DIR / "en_train.csv")
    val_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "target_val_sw.csv")
    test_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "target_test_sw.csv")
    align_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "alignment_parallel_sw.csv")

    train_cfg = TrainingConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        epochs=args.epochs,
        patience=2,
        lr=2e-4,
        use_amp=args.use_amp,
        gradient_checkpointing=args.grad_ckpt,
    )

    registry = ExperimentRegistry(EXPERIMENTS_DIR)
    existing_reg = registry.load()["experiments"]
    results = {}

    # EXP-01: LaBSE cross-lingual alignment verification + Logistic Regression baseline
    if args.skip_exp01 and "EXP-01" in existing_reg:
        print("\n[EXP-01] Reusing existing registry entry.")
        results["EXP-01"] = existing_reg["EXP-01"]
    else:
        print("\n[EXP-01] Running LaBSE alignment verification + Logistic Regression baseline...")
        embedder = CrossLingualEmbedder(backend="labse", device=device, batch_size=32)
        align_payload, exp01 = embedder.run_alignment_and_logreg_baseline(
            en_train_texts=en_df["text_en"].tolist(),
            en_train_labels=en_df["label"].tolist(),
            sw_test_texts=test_sw_df["text_sw"].tolist(),
            sw_test_labels=test_sw_df["label"].tolist(),
            align_en_texts=align_sw_df["text_en"].tolist(),
            align_sw_texts=align_sw_df["text_sw"].tolist(),
            align_labels=align_sw_df["label"].tolist(),
            out_path=EXPERIMENTS_DIR / "alignment_tsne_labse.json",
            seed=42,
        )
        print(
            f"  -> Alignment mean cos={align_payload['metrics']['mean_diagonal_cosine']} "
            f"R@1={align_payload['metrics']['retrieval_r1']} "
            f"Sil={align_payload['metrics']['language_silhouette_cosine']}"
        )
        print(
            f"  -> EXP-01 Test SW Macro-F1={exp01['metrics']['macro_f1']} "
            f"Fake-F1={exp01['metrics']['fake_f1']}"
        )
        registry.upsert("EXP-01", exp01)
        results["EXP-01"] = exp01
        del embedder

    # EXP-02: mBERT + LoRA Zero-Shot
    exp02 = run_zero_shot_suite(
        exp_id="EXP-02",
        name="mBERT + LoRA (Zero-Shot SW)",
        backbone_key="mbert",
        en_df=en_df,
        val_sw_df=val_sw_df,
        test_sw_df=test_sw_df,
        seeds=args.seeds,
        device=device,
        train_cfg=train_cfg,
        save_teachers=True,
    )
    registry.upsert("EXP-02", exp02)
    results["EXP-02"] = exp02

    # EXP-03: XLM-R + LoRA English 5-Fold CV
    if not args.skip_cv:
        exp03 = run_english_5fold_cv(en_df=en_df, device=device, train_cfg=train_cfg, seed=42)
        registry.upsert("EXP-03", exp03)
        results["EXP-03"] = exp03

    # EXP-04: XLM-R + LoRA Zero-Shot (saved as teacher checkpoints for Stage 3!)
    exp04 = run_zero_shot_suite(
        exp_id="EXP-04",
        name="XLM-R + LoRA (Zero-Shot SW)",
        backbone_key="xlmr",
        en_df=en_df,
        val_sw_df=val_sw_df,
        test_sw_df=test_sw_df,
        seeds=args.seeds,
        device=device,
        train_cfg=train_cfg,
        save_teachers=True,
    )
    registry.upsert("EXP-04", exp04)
    results["EXP-04"] = exp04

    # EXP-05a / 05b / 05c: Few-Shot (3-shot, 10-shot, 25-shot per class)
    for exp_id, k in (("EXP-05a", 3), ("EXP-05b", 10), ("EXP-05c", 25)):
        exp_k = run_few_shot_suite(
            exp_id=exp_id,
            k_per_class=k,
            en_df=en_df,
            val_sw_df=val_sw_df,
            test_sw_df=test_sw_df,
            seeds=args.seeds,
            device=device,
            train_cfg=train_cfg,
        )
        registry.upsert(exp_id, exp_k)
        results[exp_id] = exp_k

    with (EXPERIMENTS_DIR / "baseline_results.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\n[Stage 2] Complete! Summary table updated:", EXPERIMENTS_DIR / "summary_table.csv")


if __name__ == "__main__":
    main()
