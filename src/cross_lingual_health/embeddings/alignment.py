"""Cross-lingual alignment verification (LaBSE native + optional LASER backend)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from cross_lingual_health.config import MODEL_REGISTRY, get_model_path_or_id, get_peak_vram_mb, reset_peak_vram
from cross_lingual_health.evaluation.metrics import compute_metrics


def compute_alignment_metrics(
    en_emb: np.ndarray, sw_emb: np.ndarray
) -> Dict:
    """Measure EN-SW semantic alignment, bitext retrieval, and language separation."""
    en_n = en_emb / np.maximum(np.linalg.norm(en_emb, axis=1, keepdims=True), 1e-8)
    sw_n = sw_emb / np.maximum(np.linalg.norm(sw_emb, axis=1, keepdims=True), 1e-8)
    sim = en_n @ sw_n.T  # (N, N)
    n = sim.shape[0]
    diag = np.diag(sim)
    off_mask = ~np.eye(n, dtype=bool)
    off_diag = sim[off_mask]

    # Retrieval Recall@1 and Recall@5 (EN -> SW and SW -> EN average)
    r1_en_sw = float(np.mean(np.argmax(sim, axis=1) == np.arange(n)))
    r1_sw_en = float(np.mean(np.argmax(sim, axis=0) == np.arange(n)))

    top5_en_sw = np.argsort(-sim, axis=1)[:, : min(5, n)]
    top5_sw_en = np.argsort(-sim, axis=0)[: min(5, n), :].T
    r5_en_sw = float(np.mean([i in top5_en_sw[i] for i in range(n)]))
    r5_sw_en = float(np.mean([i in top5_sw_en[i] for i in range(n)]))

    # Silhouette score by language (lower / closer to 0 = MORE language-invariant!)
    combined = np.vstack([en_n, sw_n])
    lang_labels = np.array([0] * n + [1] * n)
    sil_lang = float(silhouette_score(combined, lang_labels, metric="cosine"))

    return {
        "n_pairs": int(n),
        "mean_diagonal_cosine": round(float(np.mean(diag)), 4),
        "std_diagonal_cosine": round(float(np.std(diag)), 4),
        "mean_off_diagonal_cosine": round(float(np.mean(off_diag)), 4),
        "alignment_gap": round(float(np.mean(diag) - np.mean(off_diag)), 4),
        "retrieval_r1": round((r1_en_sw + r1_sw_en) / 2.0, 4),
        "retrieval_r5": round((r5_en_sw + r5_sw_en) / 2.0, 4),
        "language_silhouette_cosine": round(sil_lang, 4),
    }


def compute_tsne_2d(
    en_emb: np.ndarray, sw_emb: np.ndarray, labels: Optional[List[int]] = None, seed: int = 42
) -> Dict:
    """Compute 2D t-SNE coordinates for paired EN and SW embeddings."""
    en_n = en_emb / np.maximum(np.linalg.norm(en_emb, axis=1, keepdims=True), 1e-8)
    sw_n = sw_emb / np.maximum(np.linalg.norm(sw_emb, axis=1, keepdims=True), 1e-8)
    combined = np.vstack([en_n, sw_n])
    n = en_n.shape[0]
    perp = min(30, max(5, (2 * n) // 6))
    coords = TSNE(
        n_components=2,
        perplexity=perp,
        metric="cosine",
        init="pca",
        learning_rate="auto",
        random_state=seed,
    ).fit_transform(combined)
    return {
        "en_xy": coords[:n].round(4).tolist(),
        "sw_xy": coords[n:].round(4).tolist(),
        "labels": [int(x) for x in labels] if labels is not None else None,
        "perplexity": int(perp),
    }


class CrossLingualEmbedder:
    """Encodes EN/SW sentences using LaBSE (native Windows) or optional LASER."""

    def __init__(
        self,
        backend: str = "labse",
        device: Optional[torch.device] = None,
        batch_size: int = 32,
    ) -> None:
        self.backend = backend.lower()
        self.device = device or torch.device("cpu")
        self.batch_size = batch_size
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        if self.backend == "labse":
            from sentence_transformers import SentenceTransformer

            model_name = get_model_path_or_id("labse")
            print(f"[Embedder] Loading {model_name} on {self.device} ...")
            self._model = SentenceTransformer(model_name, device=str(self.device))
        elif self.backend == "laser":
            # Optional backend when fairseq/laser_encoders is available (e.g. Linux/Docker)
            from laser_encoders import LaserEncoderPipeline

            self._model = {
                "en": LaserEncoderPipeline(lang="eng_Latn"),
                "sw": LaserEncoderPipeline(lang="swh_Latn"),
            }
        else:
            raise ValueError(f"Unsupported backend: {self.backend}")

    def encode(self, texts: List[str], lang: str = "en") -> np.ndarray:
        self._load()
        if self.backend == "labse":
            emb = self._model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
            return emb.astype(np.float32)
        pipe = self._model["en" if lang == "en" else "sw"]
        return pipe.encode_sentences(texts, normalize_embeddings=True).astype(np.float32)

    def run_alignment_and_logreg_baseline(
        self,
        en_train_texts: List[str],
        en_train_labels: List[int],
        sw_test_texts: List[str],
        sw_test_labels: List[int],
        align_en_texts: List[str],
        align_sw_texts: List[str],
        align_labels: List[int],
        out_path: Path,
        seed: int = 42,
    ) -> Tuple[Dict, Dict]:
        """Verify EN-SW alignment (t-SNE) and run EXP-01 (LaBSE + LogisticRegression)."""
        reset_peak_vram(self.device)
        t0 = time.time()

        align_en_emb = self.encode(align_en_texts, lang="en")
        align_sw_emb = self.encode(align_sw_texts, lang="sw")
        align_metrics = compute_alignment_metrics(align_en_emb, align_sw_emb)
        tsne_data = compute_tsne_2d(align_en_emb, align_sw_emb, labels=align_labels, seed=seed)

        payload = {
            "backend": self.backend,
            "model_name": MODEL_REGISTRY["labse"]["name"] if self.backend == "labse" else "LASER",
            "metrics": align_metrics,
            "tsne": tsne_data,
        }
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        # EXP-01: Train class-balanced Logistic Regression on English embeddings, test on Swahili
        X_tr = self.encode(en_train_texts, lang="en")
        X_te = self.encode(sw_test_texts, lang="sw")
        clf = LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
        )
        clf.fit(X_tr, np.asarray(en_train_labels, dtype=int))
        prob_pos = clf.predict_proba(X_te)[:, 1]
        metrics = compute_metrics(sw_test_labels, prob_pos, threshold=0.5)
        duration = round(time.time() - t0, 2)
        vram = get_peak_vram_mb(self.device)

        exp01 = {
            "name": "LaBSE + Logistic Regression (Zero-Shot)",
            "model": MODEL_REGISTRY["labse"]["name"] if self.backend == "labse" else "LASER",
            "setting": "zero_shot_embedding",
            "eval_split": "target_test_sw",
            "n_seeds": 1,
            "metrics": metrics,
            "peak_vram_mb": vram,
            "duration_sec": duration,
            "test_probs": [round(float(p), 5) for p in prob_pos],
            "alignment": align_metrics,
        }
        return payload, exp01
