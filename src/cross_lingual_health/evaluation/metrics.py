"""Metrics, statistical significance tests, and experiment registry."""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from cross_lingual_health.config import EXPERIMENTS_DIR


def precision_at_k(y_true: np.ndarray, y_prob_pos: np.ndarray, k: int) -> float:
    """Precision among top-k highest-risk (misinformation) scored items."""
    n = len(y_true)
    if n == 0 or k <= 0:
        return 0.0
    k_eff = min(k, n)
    top_idx = np.argsort(-y_prob_pos)[:k_eff]
    return float(np.mean(y_true[top_idx] == 1))


def compute_metrics(
    y_true: Sequence[int],
    y_prob_pos: Sequence[float],
    threshold: float = 0.5,
) -> Dict:
    """Compute complete classification, ranking (P@k), and confusion metrics."""
    yt = np.asarray(y_true, dtype=int)
    yp_prob = np.asarray(y_prob_pos, dtype=float)
    yp = (yp_prob >= threshold).astype(int)

    cm = confusion_matrix(yt, yp, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    try:
        auc = float(roc_auc_score(yt, yp_prob))
    except ValueError:
        auc = float("nan")

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": int(len(yt)),
        "accuracy": round(float(accuracy_score(yt, yp)), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
        "fake_f1": round(float(f1_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "real_f1": round(float(f1_score(yt, yp, pos_label=0, zero_division=0)), 4),
        "fake_precision": round(float(precision_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "fake_recall": round(float(recall_score(yt, yp, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(auc, 4) if not math.isnan(auc) else None,
        "p_at_10": round(precision_at_k(yt, yp_prob, 10), 4),
        "p_at_25": round(precision_at_k(yt, yp_prob, 25), 4),
        "p_at_50": round(precision_at_k(yt, yp_prob, 50), 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def tune_binary_threshold(
    y_true: Sequence[int],
    y_prob_pos: Sequence[float],
    grid: Optional[Sequence[float]] = None,
) -> Tuple[float, float]:
    """Select probability threshold maximizing Macro-F1 on validation split."""
    if grid is None:
        grid = np.linspace(0.30, 0.70, 41)
    best_t, best_f1 = 0.5, -1.0
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob_pos, dtype=float)
    for t in grid:
        score = f1_score(yt, (yp >= t).astype(int), average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_t = float(t)
    return round(best_t, 4), round(best_f1, 4)


def aggregate_seed_metrics(runs: List[Dict]) -> Dict:
    """Compute mean and sample std across seed runs for key numeric metrics."""
    keys = [
        "accuracy",
        "macro_f1",
        "fake_f1",
        "real_f1",
        "fake_precision",
        "fake_recall",
        "roc_auc",
        "p_at_10",
        "p_at_25",
        "p_at_50",
        "peak_vram_mb",
        "duration_sec",
    ]
    out: Dict[str, Dict[str, float]] = {}
    for k in keys:
        vals = [r[k] for r in runs if r.get(k) is not None and not np.isnan(r[k])]
        if vals:
            out[k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 4),
                "values": [round(float(v), 4) for v in vals],
            }
    return out


def paired_ttest(scores_new: Sequence[float], scores_base: Sequence[float]) -> Dict:
    """Two-sided paired t-test across matched seeds with 95% confidence interval."""
    a = np.asarray(scores_new, dtype=float)
    b = np.asarray(scores_base, dtype=float)
    diff = a - b
    mean_diff = float(np.mean(diff))
    if len(diff) < 2 or float(np.std(diff, ddof=1)) < 1e-12:
        is_zero = abs(mean_diff) < 1e-12
        return {
            "n_pairs": int(len(diff)),
            "mean_diff": round(mean_diff, 4),
            "std_diff": 0.0,
            "t_stat": 0.0 if is_zero else (999.0 if mean_diff > 0 else -999.0),
            "p_value": 1.0 if is_zero else 0.0,
            "ci95_low": round(mean_diff, 4),
            "ci95_high": round(mean_diff, 4),
            "significant_p05": not is_zero and len(diff) >= 2,
        }
    t_stat, p_val = stats.ttest_rel(a, b)
    se = float(stats.sem(diff))
    ci_low, ci_high = stats.t.interval(0.95, df=len(diff) - 1, loc=mean_diff, scale=se)
    return {
        "n_pairs": int(len(diff)),
        "mean_diff": round(mean_diff, 4),
        "std_diff": round(float(np.std(diff, ddof=1)), 4),
        "t_stat": round(float(t_stat), 4),
        "p_value": round(float(p_val), 6),
        "ci95_low": round(float(ci_low), 4),
        "ci95_high": round(float(ci_high), 4),
        "significant_p05": bool(p_val < 0.05),
    }


def mcnemar_test(
    y_true: Sequence[int], pred_new: Sequence[int], pred_base: Sequence[int]
) -> Dict:
    """Exact/continuity-corrected McNemar test on paired item-level predictions."""
    yt = np.asarray(y_true, dtype=int)
    pn = np.asarray(pred_new, dtype=int)
    pb = np.asarray(pred_base, dtype=int)
    new_right_base_wrong = int(np.sum((pn == yt) & (pb != yt)))
    new_wrong_base_right = int(np.sum((pn != yt) & (pb == yt)))
    n_disc = new_right_base_wrong + new_wrong_base_right
    if n_disc == 0:
        return {
            "b_new_only_correct": 0,
            "c_base_only_correct": 0,
            "chi2": 0.0,
            "p_value": 1.0,
            "significant_p05": False,
        }
    if n_disc < 25:
        p_val = float(stats.binomtest(new_right_base_wrong, n_disc, 0.5).pvalue)
        chi2 = float(((abs(new_right_base_wrong - new_wrong_base_right) - 1) ** 2) / n_disc)
    else:
        chi2 = float(((abs(new_right_base_wrong - new_wrong_base_right) - 1) ** 2) / n_disc)
        p_val = float(1.0 - stats.chi2.cdf(chi2, df=1))
    return {
        "b_new_only_correct": new_right_base_wrong,
        "c_base_only_correct": new_wrong_base_right,
        "chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
        "significant_p05": bool(p_val < 0.05),
    }


class ExperimentRegistry:
    """Persistent JSON + CSV registry linking every claim to an Experiment ID."""

    def __init__(self, experiments_dir: Path = EXPERIMENTS_DIR) -> None:
        self.experiments_dir = Path(experiments_dir)
        self.experiments_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.experiments_dir / "registry.json"
        self.summary_csv = self.experiments_dir / "summary_table.csv"

    def load(self) -> Dict:
        if self.registry_path.exists():
            with self.registry_path.open("r", encoding="utf-8") as f:
                return json.load(f)
        return {"experiments": {}, "updated_at": None}

    def upsert(self, exp_id: str, payload: Dict) -> None:
        data = self.load()
        entry = dict(payload)
        entry["exp_id"] = exp_id
        entry["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        data["experiments"][exp_id] = entry
        data["updated_at"] = entry["timestamp_utc"]
        with self.registry_path.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        self.export_summary_csv(data)

    def export_summary_csv(self, data: Optional[Dict] = None) -> pd.DataFrame:
        if data is None:
            data = self.load()
        rows = []
        for exp_id, e in sorted(data["experiments"].items()):
            agg = e.get("aggregate", {})
            single = e.get("metrics", {})

            def _val(key: str) -> Tuple[Optional[float], Optional[float]]:
                if key in agg:
                    return agg[key]["mean"], agg[key]["std"]
                if key in single and single[key] is not None:
                    return single[key], 0.0
                return None, None

            mf1, mf1_s = _val("macro_f1")
            ff1, ff1_s = _val("fake_f1")
            acc, acc_s = _val("accuracy")
            auc, auc_s = _val("roc_auc")
            p10, _ = _val("p_at_10")
            p25, _ = _val("p_at_25")
            p50, _ = _val("p_at_50")
            vram, _ = _val("peak_vram_mb")

            rows.append(
                {
                    "exp_id": exp_id,
                    "name": e.get("name", ""),
                    "model": e.get("model", ""),
                    "setting": e.get("setting", ""),
                    "eval_split": e.get("eval_split", ""),
                    "macro_f1_mean": mf1,
                    "macro_f1_std": mf1_s,
                    "fake_f1_mean": ff1,
                    "fake_f1_std": ff1_s,
                    "accuracy_mean": acc,
                    "accuracy_std": acc_s,
                    "roc_auc_mean": auc,
                    "roc_auc_std": auc_s,
                    "p_at_10": p10,
                    "p_at_25": p25,
                    "p_at_50": p50,
                    "peak_vram_mb": vram,
                    "n_seeds": e.get("n_seeds", 1),
                }
            )
        df = pd.DataFrame(rows)
        df.to_csv(self.summary_csv, index=False)
        return df
