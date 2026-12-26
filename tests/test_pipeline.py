"""Unit & leakage-hygiene tests for the Cross-Lingual Health Misinformation pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_lingual_health.data.fakehealth_loader import build_leakage_free_record
from cross_lingual_health.evaluation.metrics import (
    compute_metrics,
    mcnemar_test,
    paired_ttest,
    precision_at_k,
)
from cross_lingual_health.models.grl import GradientReversalLayer, grl_lambda_schedule
from cross_lingual_health.training.trainer import select_class_balanced_pseudo_labels


def test_grl_forward_identity_and_backward_reversal():
    x = torch.randn(4, 8, requires_grad=True)
    grl = GradientReversalLayer(lambd=0.25)
    y = grl(x)
    assert torch.allclose(y, x), "GRL forward pass must be exact identity"
    loss = (y * 2.0).sum()
    loss.backward()
    expected_grad = torch.full_like(x, -0.5)
    assert torch.allclose(x.grad, expected_grad), f"Expected -0.5 grad, got {x.grad}"


def test_grl_lambda_schedule_monotonic():
    vals = [grl_lambda_schedule(p, max_lambda=0.15, gamma=10.0) for p in [0.0, 0.25, 0.5, 1.0]]
    assert vals[0] == 0.0
    assert all(vals[i] < vals[i + 1] for i in range(len(vals) - 1))
    assert vals[-1] <= 0.15


def test_leakage_free_record_excludes_reviewer_fields():
    fake_review = {
        "news_id": "story_001",
        "rating": 2,
        "original_title": "New herbal capsule tested in mice for blood sugar",
        "title": "LEAKAGE_MARKER_BAD_REPORTING Jumps to Conclusions!",
        "description": "LEAKAGE_MARKER_REVIEWER_DESC fails criteria.",
        "summary": {"Our Review Summary": "LEAKAGE_MARKER_SUMMARY"},
        "criteria": [{"explanation": "LEAKAGE_MARKER_CRITERIA"}],
    }
    fake_content = {
        "title": "New herbal capsule tested in mice for blood sugar",
        "text": "Researchers tested a compound in twenty mice over four weeks. The results are preliminary.\n\n###\ncontact@example.com",
    }
    rec = build_leakage_free_record(fake_review, fake_content, "HealthStory", max_words=100)
    assert rec is not None
    assert rec["label"] == 1  # rating < 3 -> Fake/Misinfo (1)
    assert "LEAKAGE_MARKER" not in rec["text_en"]
    assert "contact@example.com" not in rec["text_en"]


def test_metrics_and_precision_at_k():
    y_true = [0, 0, 0, 1, 1, 1]
    y_prob = [0.1, 0.2, 0.6, 0.7, 0.8, 0.9]
    m = compute_metrics(y_true, y_prob, threshold=0.5)
    assert m["p_at_10"] == 0.5
    assert precision_at_k(np.array(y_true), np.array(y_prob), 3) == 1.0
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 0, "tp": 3}

    tt = paired_ttest([0.75, 0.76, 0.74, 0.77, 0.75], [0.65, 0.66, 0.64, 0.67, 0.65])
    assert tt["significant_p05"] is True
    mc = mcnemar_test(y_true, [0, 0, 0, 1, 1, 1], [0, 0, 1, 0, 1, 1])
    assert mc["b_new_only_correct"] == 2 and mc["c_base_only_correct"] == 0


def test_class_balanced_pseudo_labeling():
    texts = [f"claim {i}" for i in range(100)]
    probs = np.linspace(0.05, 0.95, 100)
    oracle = [0 if i < 50 else 1 for i in range(100)]
    sel_t, sel_y, sel_w, diag = select_class_balanced_pseudo_labels(
        texts=texts,
        probs_pos=probs,
        threshold=0.80,
        pseudo_weight=0.7,
        min_per_class=10,
        cap_ratio=1.5,
        oracle_labels=oracle,
    )
    assert len(sel_t) == len(sel_y) == len(sel_w)
    assert diag["n_fake_pseudo"] >= 10
    assert diag["n_real_pseudo"] >= 10
    assert diag["oracle_noise_rate_diagnostic_only"] == 0.0


def test_disjoint_splits_if_present():
    p_dir = ROOT / "data" / "processed"
    if not (p_dir / "en_train.csv").exists():
        return
    dfs = {
        "en_train": pd.read_csv(p_dir / "en_train.csv"),
        "target_unlabeled": pd.read_csv(p_dir / "target_unlabeled_en.csv"),
        "target_val": pd.read_csv(p_dir / "target_val_en.csv"),
        "target_test": pd.read_csv(p_dir / "target_test_en.csv"),
    }
    assert "label" not in dfs["target_unlabeled"].columns
    assert "rating" not in dfs["target_unlabeled"].columns
    seen = set()
    for name, df in dfs.items():
        ids = set(df["news_id"])
        assert len(seen.intersection(ids)) == 0, f"Overlap found in {name}"
        seen.update(ids)


def test_cpu_exported_model_smoke_if_present():
    export_dir = ROOT / "checkpoints" / "best_cpu_int8"
    if not (export_dir / "model_int8.pt").exists():
        return
    from cross_lingual_health.models.classifier import load_cpu_int8_bundle

    mod, tok, meta = load_cpu_int8_bundle(export_dir)
    enc = tok(
        "Chanjo ni ngao ya mwili dhidi ya magonjwa makali.",
        truncation=True,
        max_length=int(meta["max_length"]),
        return_tensors="pt",
    )
    with torch.inference_mode():
        logits = mod(enc["input_ids"], enc["attention_mask"])
        probs = torch.softmax(logits, dim=-1)[0]
    assert probs.shape == (2,)
    assert float(probs.sum()) > 0.99 and float(probs.sum()) < 1.01
    assert all(0.0 <= float(p) <= 1.0 for p in probs)
