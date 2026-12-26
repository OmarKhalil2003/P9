"""Stage 3: Resumable Pseudo-Labeling (EXP-06), Adversarial Debiasing (EXP-07), and CPU INT8 Export (EXP-08)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_lingual_health.config import (
    CHECKPOINTS_DIR,
    EXPERIMENTS_DIR,
    MODEL_REGISTRY,
    PROCESSED_DATA_DIR,
    SEEDS,
    ModelConfig,
    PseudoLabelConfig,
    TrainingConfig,
    resolve_device,
    set_seed,
)
from cross_lingual_health.embeddings.alignment import compute_alignment_metrics, compute_tsne_2d
from cross_lingual_health.evaluation.metrics import (
    ExperimentRegistry,
    aggregate_seed_metrics,
    compute_metrics,
    mcnemar_test,
    paired_ttest,
    tune_binary_threshold,
)
from cross_lingual_health.models.classifier import (
    CrossLingualMisinfoClassifier,
    export_cpu_int8_bundle,
    load_cpu_int8_bundle,
)
from cross_lingual_health.training.trainer import (
    CrossLingualTrainer,
    select_class_balanced_pseudo_labels,
)

CKPT_STATE_PATH = EXPERIMENTS_DIR / "stage3_checkpoint.json"


def load_stage3_state(path: Path = CKPT_STATE_PATH) -> Dict:
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "alignment_before": None,
        "frozen_threshold": None,
        "sweep_log": [],
        "exp06_by_seed": {},
        "exp07_by_seed": {},
        "cached_pseudo_by_seed": {},
        "align_after": None,
    }


def save_stage3_state(state: Dict, path: Path = CKPT_STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)
    tmp.replace(path)


def extract_xlmr_alignment(
    model: CrossLingualMisinfoClassifier,
    trainer: CrossLingualTrainer,
    align_sw_df: pd.DataFrame,
    seed: int = 42,
) -> Dict:
    _, en_emb = trainer.predict(model, align_sw_df["text_en"].tolist(), return_embeddings=True)
    _, sw_emb = trainer.predict(model, align_sw_df["text_sw"].tolist(), return_embeddings=True)
    metrics = compute_alignment_metrics(en_emb, sw_emb)
    tsne = compute_tsne_2d(en_emb, sw_emb, labels=align_sw_df["label"].tolist(), seed=seed)
    return {"metrics": metrics, "tsne": tsne}


def sweep_pseudo_threshold_on_val(
    teacher_trainer: CrossLingualTrainer,
    teacher_model: CrossLingualMisinfoClassifier,
    teacher_ckpt_path: Path,
    en_df: pd.DataFrame,
    unlab_texts: List[str],
    oracle_labels: List[int],
    val_sw_df: pd.DataFrame,
    pl_cfg: PseudoLabelConfig,
    seed: int = 42,
) -> tuple[float, List[Dict]]:
    """Sweep confidence threshold tau using target_val Macro-F1 (never peeks at test!)."""
    probs_unlab, _ = teacher_trainer.predict(teacher_model, unlab_texts)
    sweep_log = []
    best_tau = pl_cfg.default_threshold
    best_val_f1 = -1.0

    for tau in pl_cfg.threshold_grid:
        sel_t, sel_y, sel_w, diag = select_class_balanced_pseudo_labels(
            texts=unlab_texts,
            probs_pos=probs_unlab,
            threshold=tau,
            pseudo_weight=pl_cfg.pseudo_loss_weight,
            min_per_class=pl_cfg.min_per_class,
            cap_ratio=pl_cfg.class_balanced_cap_ratio,
            oracle_labels=oracle_labels,
        )
        comb_texts = en_df["text_en"].tolist() + sel_t
        comb_labels = en_df["label"].tolist() + sel_y
        comb_weights = [1.0] * len(en_df) + sel_w

        sweep_train_cfg = TrainingConfig(
            batch_size=teacher_trainer.train_cfg.batch_size,
            grad_accum_steps=teacher_trainer.train_cfg.grad_accum_steps,
            epochs=4,
            patience=2,
            lr=teacher_trainer.train_cfg.lr,
            warmup_ratio=teacher_trainer.train_cfg.warmup_ratio,
            use_amp=teacher_trainer.train_cfg.use_amp,
            gradient_checkpointing=teacher_trainer.train_cfg.gradient_checkpointing,
        )
        st_trainer = CrossLingualTrainer(
            model_cfg=teacher_trainer.model_cfg,
            train_cfg=sweep_train_cfg,
            device=teacher_trainer.device,
        )
        # Warm-start from EXP-04 teacher to avoid random-head collapse
        init_student = CrossLingualMisinfoClassifier.load_light_checkpoint(
            teacher_ckpt_path, device=teacher_trainer.device
        )
        st_model, info = st_trainer.train_supervised(
            train_texts=comb_texts,
            train_labels=comb_labels,
            train_weights=comb_weights,
            val_texts=val_sw_df["text_sw"].tolist(),
            val_labels=val_sw_df["label"].tolist(),
            seed=seed,
            init_model=init_student,
        )
        val_f1 = info["best_val_macro_f1"]
        entry = {
            "tau": tau,
            "val_macro_f1": val_f1,
            "n_selected": diag["n_selected"],
            "n_fake_pseudo": diag["n_fake_pseudo"],
            "n_real_pseudo": diag["n_real_pseudo"],
            "oracle_noise_rate_diagnostic_only": diag["oracle_noise_rate_diagnostic_only"],
        }
        sweep_log.append(entry)
        print(
            f"  [Sweep tau={tau:.2f}] val_F1={val_f1:.4f} | sel={diag['n_selected']} "
            f"(F={diag['n_fake_pseudo']}, R={diag['n_real_pseudo']}) | "
            f"diag_noise={diag['oracle_noise_rate_diagnostic_only']}"
        )
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_tau = tau
        del st_model

    return best_tau, sweep_log


def benchmark_cpu_deployment(
    best_ckpt_dir: Path,
    export_dir: Path,
    test_sw_df: pd.DataFrame,
    source_exp_id: str,
) -> Dict:
    """EXP-08: Export best LoRA checkpoint to merged CPU FP32 + dynamic INT8 and benchmark."""
    print(f"\n[EXP-08] Exporting {best_ckpt_dir} -> {export_dir} (CPU INT8)...")
    export_meta = export_cpu_int8_bundle(
        checkpoint_dir=best_ckpt_dir,
        export_dir=export_dir,
        metadata={"source_exp_id": source_exp_id},
    )

    cpu = torch.device("cpu")
    fp32_classifier = CrossLingualMisinfoClassifier.load_light_checkpoint(best_ckpt_dir, device=cpu)
    fp32_model = fp32_classifier.build_merged_cpu_fp32()
    int8_model, tok, _ = load_cpu_int8_bundle(export_dir)
    del fp32_classifier

    texts = test_sw_df["text_sw"].tolist()
    labels = test_sw_df["label"].tolist()
    max_len = int(export_meta["max_length"])

    def _eval_cpu(mod, n_latency_samples: int = 40) -> tuple[Dict, float]:
        probs = []
        with torch.inference_mode():
            for i in range(0, len(texts), 16):
                batch_txt = texts[i : i + 16]
                enc = tok(
                    batch_txt,
                    padding=True,
                    truncation=True,
                    max_length=max_len,
                    return_tensors="pt",
                )
                logits = mod(enc["input_ids"], enc["attention_mask"])
                p = torch.softmax(logits, dim=-1)[:, 1].numpy()
                probs.extend(p.tolist())
            lat_times = []
            for s in texts[:3]:
                enc = tok(s, truncation=True, max_length=max_len, return_tensors="pt")
                _ = mod(enc["input_ids"], enc["attention_mask"])
            for s in texts[: min(n_latency_samples, len(texts))]:
                enc = tok(s, truncation=True, max_length=max_len, return_tensors="pt")
                t0 = time.perf_counter()
                _ = mod(enc["input_ids"], enc["attention_mask"])
                lat_times.append((time.perf_counter() - t0) * 1000.0)
        return compute_metrics(labels, probs, threshold=0.5), round(float(np.mean(lat_times)), 2)

    fp32_metrics, fp32_lat_ms = _eval_cpu(fp32_model)
    int8_metrics, int8_lat_ms = _eval_cpu(int8_model)

    print(
        f"  -> CPU FP32: size={export_meta['fp32_size_mb']}MB | lat={fp32_lat_ms}ms | "
        f"Macro-F1={fp32_metrics['macro_f1']} | VRAM=0MB"
    )
    print(
        f"  -> CPU INT8: size={export_meta['int8_size_mb']}MB ({export_meta['compression_ratio']}x smaller) | "
        f"lat={int8_lat_ms}ms | Macro-F1={int8_metrics['macro_f1']} | VRAM=0MB"
    )
    return {
        "name": "CPU INT8 Quantized Export (Best Model)",
        "model": export_meta["backbone_name"] + " (INT8)",
        "setting": "cpu_int8_deployment",
        "eval_split": "target_test_sw",
        "source_exp_id": source_exp_id,
        "n_seeds": 1,
        "metrics": int8_metrics,
        "fp32_cpu_metrics": fp32_metrics,
        "fp32_latency_ms_per_claim": fp32_lat_ms,
        "int8_latency_ms_per_claim": int8_lat_ms,
        "speedup_factor": round(fp32_lat_ms / max(int8_lat_ms, 1e-6), 2),
        "export_meta": export_meta,
        "peak_vram_mb": 0.0,
        "duration_sec": 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 3: Resumable pseudo-labeling, GRL adversarial debiasing, and CPU INT8 export"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.15)
    parser.add_argument("--pl-iterations", type=int, default=2)
    parser.add_argument("--grl-lambda", type=float, default=0.15)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--frozen-threshold", type=float, default=None)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from experiments/stage3_checkpoint.json")
    args = parser.parse_args()

    set_seed(42)
    device = resolve_device(args.device)
    state = load_stage3_state() if args.resume else {
        "alignment_before": None,
        "frozen_threshold": None,
        "sweep_log": [],
        "exp06_by_seed": {},
        "exp07_by_seed": {},
        "cached_pseudo_by_seed": {},
        "align_after": None,
    }
    print(f"[Stage 3] Device: {device} | Seeds: {args.seeds} | lr={args.lr} | resume={args.resume}")

    en_df = pd.read_csv(PROCESSED_DATA_DIR / "en_train.csv")
    unlab_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "target_unlabeled_sw.csv")
    oracle_df = pd.read_csv(PROCESSED_DATA_DIR / "target_unlabeled_oracle_only.csv")
    val_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "target_val_sw.csv")
    test_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "target_test_sw.csv")
    align_sw_df = pd.read_csv(PROCESSED_DATA_DIR / "alignment_parallel_sw.csv")

    assert list(unlab_sw_df["news_id"]) == list(oracle_df["news_id"]), "Oracle alignment mismatch!"
    unlab_texts = unlab_sw_df["text_sw"].fillna("").tolist()
    oracle_labels = oracle_df["label"].tolist()

    model_cfg = ModelConfig(backbone_key="xlmr", use_adversarial=False)
    train_cfg = TrainingConfig(
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        epochs=args.epochs,
        patience=2,
        lr=args.lr,
        warmup_ratio=args.warmup_ratio,
        use_amp=args.use_amp,
        gradient_checkpointing=args.grad_ckpt,
    )
    pl_cfg = PseudoLabelConfig(num_iterations=args.pl_iterations)
    trainer = CrossLingualTrainer(model_cfg=model_cfg, train_cfg=train_cfg, device=device)

    registry = ExperimentRegistry(EXPERIMENTS_DIR)
    reg_data = registry.load()["experiments"]

    # Step A: Alignment BEFORE debiasing + Threshold sweep (cached in stage3_checkpoint.json)
    teacher_42_path = CHECKPOINTS_DIR / "EXP-04_seed42"
    if state["alignment_before"] is None or state["frozen_threshold"] is None:
        teacher_42 = CrossLingualMisinfoClassifier.load_light_checkpoint(teacher_42_path, device=device)

        if state["alignment_before"] is None:
            print("\n[Stage 3] Extracting XLM-R alignment BEFORE debiasing (EXP-04)...")
            state["alignment_before"] = extract_xlmr_alignment(teacher_42, trainer, align_sw_df, seed=42)
            save_stage3_state(state)
            print(f"  -> XLM-R Zero-Shot alignment: {state['alignment_before']['metrics']}")

        if state["frozen_threshold"] is None:
            if args.frozen_threshold is not None:
                state["frozen_threshold"] = args.frozen_threshold
                state["sweep_log"] = [{"tau": args.frozen_threshold, "note": "CLI-frozen"}]
            elif args.skip_sweep:
                state["frozen_threshold"] = pl_cfg.default_threshold
                state["sweep_log"] = [{"tau": pl_cfg.default_threshold, "note": "default-frozen"}]
            else:
                print("\n[Stage 3] Sweeping pseudo-label confidence threshold tau on target_val (seed=42)...")
                tau, slog = sweep_pseudo_threshold_on_val(
                    teacher_trainer=trainer,
                    teacher_model=teacher_42,
                    teacher_ckpt_path=teacher_42_path,
                    en_df=en_df,
                    unlab_texts=unlab_texts,
                    oracle_labels=oracle_labels,
                    val_sw_df=val_sw_df,
                    pl_cfg=pl_cfg,
                    seed=42,
                )
                state["frozen_threshold"] = tau
                state["sweep_log"] = slog
            save_stage3_state(state)
        del teacher_42

    align_before = state["alignment_before"]
    frozen_tau = float(state["frozen_threshold"])
    sweep_log = state["sweep_log"]
    print(f"[Stage 3] Using FROZEN pseudo-label threshold tau = {frozen_tau:.2f}")

    # Step B: EXP-06 — Warm-started Iterative Pseudo-Labeling (Debiasing OFF) with per-seed checkpointing
    for seed in args.seeds:
        skey = str(seed)
        if skey in state["exp06_by_seed"] and (CHECKPOINTS_DIR / f"EXP-06_seed{seed}").exists():
            prev = state["exp06_by_seed"][skey]["run"]
            print(f"\n[EXP-06] seed={seed} ALREADY CHECKPOINTED (Macro-F1={prev['macro_f1']:.4f}), skipping.")
            continue

        print(f"\n[EXP-06] XLM-R + LoRA + Warm-Started Pseudo-Labeling (Debiasing OFF) | seed={seed}")
        t_ckpt = CHECKPOINTS_DIR / f"EXP-04_seed{seed}"
        cur_teacher = CrossLingualMisinfoClassifier.load_light_checkpoint(t_ckpt, device=device)

        final_model = None
        final_info = None
        iter_diags = []
        last_pseudo = None

        for it in range(1, args.pl_iterations + 1):
            probs_unlab, _ = trainer.predict(cur_teacher, unlab_texts)
            sel_t, sel_y, sel_w, diag = select_class_balanced_pseudo_labels(
                texts=unlab_texts,
                probs_pos=probs_unlab,
                threshold=frozen_tau,
                pseudo_weight=pl_cfg.pseudo_loss_weight,
                min_per_class=pl_cfg.min_per_class,
                cap_ratio=pl_cfg.class_balanced_cap_ratio,
                oracle_labels=oracle_labels,
            )
            diag["iteration"] = it
            iter_diags.append(diag)
            last_pseudo = {"texts": sel_t, "labels": sel_y, "weights": sel_w, "diag": diag}

            comb_texts = en_df["text_en"].tolist() + sel_t
            comb_labels = en_df["label"].tolist() + sel_y
            comb_weights = [1.0] * len(en_df) + sel_w

            save_ckpt = CHECKPOINTS_DIR / f"EXP-06_seed{seed}" if it == args.pl_iterations else None
            # Warm-start from current teacher to preserve ranking & eliminate random-head collapse
            student, info = trainer.train_supervised(
                train_texts=comb_texts,
                train_labels=comb_labels,
                train_weights=comb_weights,
                val_texts=val_sw_df["text_sw"].tolist(),
                val_labels=val_sw_df["label"].tolist(),
                seed=seed + it * 7,
                save_dir=save_ckpt,
                init_model=cur_teacher,
            )
            print(
                f"  Iter {it}/{args.pl_iterations}: sel={diag['n_selected']} "
                f"(F={diag['n_fake_pseudo']}, R={diag['n_real_pseudo']}, "
                f"diag_noise={diag['oracle_noise_rate_diagnostic_only']}) | "
                f"val_F1={info['best_val_macro_f1']:.4f}"
            )
            cur_teacher = student
            final_model = student
            final_info = info

        assert final_model is not None and final_info is not None and last_pseudo is not None
        val_probs, _ = trainer.predict(final_model, val_sw_df["text_sw"].tolist())
        test_probs, _ = trainer.predict(final_model, test_sw_df["text_sw"].tolist())
        m = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=0.5)
        cal_t, _ = tune_binary_threshold(val_sw_df["label"].tolist(), val_probs)
        m_cal = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=cal_t)
        print(
            f"  -> EXP-06 Test SW Macro-F1={m['macro_f1']:.4f} Fake-F1={m['fake_f1']:.4f} "
            f"AUC={m['roc_auc']} VRAM={final_info['peak_vram_mb']:.0f}MB"
        )
        state["cached_pseudo_by_seed"][skey] = last_pseudo
        state["exp06_by_seed"][skey] = {
            "run": {
                **m,
                "val_calibrated_macro_f1": m_cal["macro_f1"],
                "val_calibrated_threshold": cal_t,
                "seed": seed,
                "best_val_macro_f1": final_info["best_val_macro_f1"],
                "peak_vram_mb": final_info["peak_vram_mb"],
                "duration_sec": final_info["duration_sec"],
                "pseudo_iterations": iter_diags,
            },
            "test_probs": [round(float(p), 5) for p in test_probs],
        }
        save_stage3_state(state)
        del final_model, cur_teacher

    exp06_runs = [state["exp06_by_seed"][str(s)]["run"] for s in args.seeds]
    exp06_probs_per_seed = [state["exp06_by_seed"][str(s)]["test_probs"] for s in args.seeds]
    best_exp06_seed = max(args.seeds, key=lambda s: state["exp06_by_seed"][str(s)]["run"]["best_val_macro_f1"])
    best_exp06_val = state["exp06_by_seed"][str(best_exp06_seed)]["run"]["best_val_macro_f1"]

    exp06 = {
        "name": "XLM-R + LoRA + Pseudo-Labeling (Debiasing OFF)",
        "model": MODEL_REGISTRY["xlmr"]["name"],
        "setting": "pseudo_labeling_only",
        "eval_split": "target_test_sw",
        "frozen_threshold": frozen_tau,
        "threshold_sweep": sweep_log,
        "lr": args.lr,
        "n_seeds": len(args.seeds),
        "best_seed_by_val": best_exp06_seed,
        "aggregate": aggregate_seed_metrics(exp06_runs),
        "seed_runs": exp06_runs,
        "test_probs_per_seed": exp06_probs_per_seed,
    }
    registry.upsert("EXP-06", exp06)

    # Step C: EXP-07 — Pseudo-Labeling + Adversarial Debiasing (GRL Language Discriminator) with per-seed checkpointing
    for seed in args.seeds:
        skey = str(seed)
        if skey in state["exp07_by_seed"] and (CHECKPOINTS_DIR / f"EXP-07_seed{seed}").exists():
            prev = state["exp07_by_seed"][skey]["run"]
            print(f"\n[EXP-07] seed={seed} ALREADY CHECKPOINTED (Macro-F1={prev['macro_f1']:.4f}), skipping.")
            continue

        print(
            f"\n[EXP-07] XLM-R + LoRA + Pseudo-Labeling + GRL Debiasing (lambda={args.grl_lambda}) | seed={seed}"
        )
        pl = state["cached_pseudo_by_seed"][skey]
        save_ckpt = CHECKPOINTS_DIR / f"EXP-07_seed{seed}"
        model_adv, info_adv = trainer.train_adversarial_joint(
            en_texts=en_df["text_en"].tolist(),
            en_labels=en_df["label"].tolist(),
            sw_pseudo_texts=pl["texts"],
            sw_pseudo_labels=pl["labels"],
            sw_pseudo_weights=pl["weights"],
            sw_unlabeled_texts=unlab_texts,
            val_texts=val_sw_df["text_sw"].tolist(),
            val_labels=val_sw_df["label"].tolist(),
            seed=seed,
            grl_max_lambda=args.grl_lambda,
            grl_gamma=10.0,
            lang_loss_weight=0.30,
            save_dir=save_ckpt,
            init_teacher_dir=CHECKPOINTS_DIR / f"EXP-04_seed{seed}",
        )
        if seed == args.seeds[0] or state["align_after"] is None:
            print("  Extracting XLM-R alignment AFTER GRL debiasing (EXP-07)...")
            state["align_after"] = extract_xlmr_alignment(model_adv, trainer, align_sw_df, seed=42)
            print(f"  -> XLM-R Debiased alignment: {state['align_after']['metrics']}")

        val_probs, _ = trainer.predict(model_adv, val_sw_df["text_sw"].tolist())
        test_probs, _ = trainer.predict(model_adv, test_sw_df["text_sw"].tolist())
        m = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=0.5)
        cal_t, _ = tune_binary_threshold(val_sw_df["label"].tolist(), val_probs)
        m_cal = compute_metrics(test_sw_df["label"].tolist(), test_probs, threshold=cal_t)
        print(
            f"  -> EXP-07 Test SW Macro-F1={m['macro_f1']:.4f} Fake-F1={m['fake_f1']:.4f} "
            f"AUC={m['roc_auc']} LangAcc={info_adv['best_lang_disc_acc']} "
            f"VRAM={info_adv['peak_vram_mb']:.0f}MB"
        )
        state["exp07_by_seed"][skey] = {
            "run": {
                **m,
                "val_calibrated_macro_f1": m_cal["macro_f1"],
                "val_calibrated_threshold": cal_t,
                "seed": seed,
                "best_val_macro_f1": info_adv["best_val_macro_f1"],
                "best_lang_disc_acc": info_adv["best_lang_disc_acc"],
                "grl_history": info_adv["history"],
                "peak_vram_mb": info_adv["peak_vram_mb"],
                "duration_sec": info_adv["duration_sec"],
            },
            "test_probs": [round(float(p), 5) for p in test_probs],
        }
        save_stage3_state(state)
        del model_adv

    exp07_runs = [state["exp07_by_seed"][str(s)]["run"] for s in args.seeds]
    exp07_probs_per_seed = [state["exp07_by_seed"][str(s)]["test_probs"] for s in args.seeds]
    best_exp07_seed = max(args.seeds, key=lambda s: state["exp07_by_seed"][str(s)]["run"]["best_val_macro_f1"])
    best_exp07_val = state["exp07_by_seed"][str(best_exp07_seed)]["run"]["best_val_macro_f1"]
    align_after = state["align_after"]

    exp07 = {
        "name": "XLM-R + LoRA + Pseudo-Labeling + GRL Debiasing",
        "model": MODEL_REGISTRY["xlmr"]["name"],
        "setting": "pseudo_labeling_grl_debiased",
        "eval_split": "target_test_sw",
        "frozen_threshold": frozen_tau,
        "grl_max_lambda": args.grl_lambda,
        "lr": args.lr,
        "n_seeds": len(args.seeds),
        "best_seed_by_val": best_exp07_seed,
        "aggregate": aggregate_seed_metrics(exp07_runs),
        "seed_runs": exp07_runs,
        "test_probs_per_seed": exp07_probs_per_seed,
    }
    registry.upsert("EXP-07", exp07)

    with (EXPERIMENTS_DIR / "alignment_xlmr_before_after.json").open("w", encoding="utf-8") as f:
        json.dump({"before_exp04": align_before, "after_exp07": align_after}, f, indent=2)

    # Step D: Paired statistical significance tests
    sig_tests = {}
    y_test = test_sw_df["label"].to_numpy()
    if "EXP-04" in reg_data:
        zs_f1 = [r["macro_f1"] for r in reg_data["EXP-04"]["seed_runs"]]
        pl_f1 = [r["macro_f1"] for r in exp06_runs]
        adv_f1 = [r["macro_f1"] for r in exp07_runs]
        sig_tests["EXP-06_vs_EXP-04_paired_ttest_macro_f1"] = paired_ttest(pl_f1, zs_f1)
        sig_tests["EXP-07_vs_EXP-04_paired_ttest_macro_f1"] = paired_ttest(adv_f1, zs_f1)
        sig_tests["EXP-07_vs_EXP-06_paired_ttest_macro_f1"] = paired_ttest(adv_f1, pl_f1)

        zs_fake = [r["fake_f1"] for r in reg_data["EXP-04"]["seed_runs"]]
        pl_fake = [r["fake_f1"] for r in exp06_runs]
        adv_fake = [r["fake_f1"] for r in exp07_runs]
        sig_tests["EXP-06_vs_EXP-04_paired_ttest_fake_f1"] = paired_ttest(pl_fake, zs_fake)
        sig_tests["EXP-07_vs_EXP-04_paired_ttest_fake_f1"] = paired_ttest(adv_fake, zs_fake)
        sig_tests["EXP-07_vs_EXP-06_paired_ttest_fake_f1"] = paired_ttest(adv_fake, pl_fake)

        mean_zs_p = np.mean(np.asarray(reg_data["EXP-04"]["test_probs_per_seed"]), axis=0)
        mean_pl_p = np.mean(np.asarray(exp06_probs_per_seed), axis=0)
        mean_adv_p = np.mean(np.asarray(exp07_probs_per_seed), axis=0)
        sig_tests["EXP-06_vs_EXP-04_mcnemar"] = mcnemar_test(
            y_test, (mean_pl_p >= 0.5).astype(int), (mean_zs_p >= 0.5).astype(int)
        )
        sig_tests["EXP-07_vs_EXP-04_mcnemar"] = mcnemar_test(
            y_test, (mean_adv_p >= 0.5).astype(int), (mean_zs_p >= 0.5).astype(int)
        )
        sig_tests["EXP-07_vs_EXP-06_mcnemar"] = mcnemar_test(
            y_test, (mean_adv_p >= 0.5).astype(int), (mean_pl_p >= 0.5).astype(int)
        )
    if "EXP-02" in reg_data:
        mb_f1 = [r["macro_f1"] for r in reg_data["EXP-02"]["seed_runs"]]
        adv_f1 = [r["macro_f1"] for r in exp07_runs]
        sig_tests["EXP-07_vs_EXP-02_paired_ttest_macro_f1"] = paired_ttest(adv_f1, mb_f1)

    with (EXPERIMENTS_DIR / "statistical_tests.json").open("w", encoding="utf-8") as f:
        json.dump(sig_tests, f, indent=2)
    print("\n[Stage 3] Statistical tests:")
    print(json.dumps(sig_tests, indent=2))

    # Step E: EXP-08 — Export best model (by target_val Macro-F1!) to CPU INT8
    if best_exp07_val >= best_exp06_val:
        best_src_id = f"EXP-07_seed{best_exp07_seed}"
        best_ckpt_dir = CHECKPOINTS_DIR / best_src_id
    else:
        best_src_id = f"EXP-06_seed{best_exp06_seed}"
        best_ckpt_dir = CHECKPOINTS_DIR / best_src_id

    exp08 = benchmark_cpu_deployment(
        best_ckpt_dir=best_ckpt_dir,
        export_dir=CHECKPOINTS_DIR / "best_cpu_int8",
        test_sw_df=test_sw_df,
        source_exp_id=best_src_id,
    )
    registry.upsert("EXP-08", exp08)

    with (EXPERIMENTS_DIR / "pseudo_debias_results.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "EXP-06": exp06,
                "EXP-07": exp07,
                "EXP-08": exp08,
                "statistical_tests": sig_tests,
                "alignment_before_after": {
                    "before_exp04": align_before["metrics"],
                    "after_exp07": align_after["metrics"] if align_after else None,
                },
            },
            f,
            indent=2,
        )
    print("\n[Stage 3] Complete! Summary CSV:", EXPERIMENTS_DIR / "summary_table.csv")


if __name__ == "__main__":
    main()
