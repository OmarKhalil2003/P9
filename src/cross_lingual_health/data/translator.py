"""Deterministic offline English -> Swahili translation using MarianMT (opus-mt-en-sw)."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from cross_lingual_health.config import (
    MODEL_REGISTRY,
    PROCESSED_DATA_DIR,
    get_peak_vram_mb,
    reset_peak_vram,
)

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")


def split_for_translation(text: str, max_sentences: int = 7, max_chars_per_sent: int = 300) -> List[str]:
    """Split an article lead into crisp sentences so MarianMT stays fast and avoids loops."""
    cleaned = _WS_RE.sub(" ", str(text or "").strip())
    if not cleaned:
        return []
    sents = [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if len(s.strip()) > 3]
    out: List[str] = []
    for s in sents[:max_sentences]:
        if len(s) > max_chars_per_sent:
            out.append(s[:max_chars_per_sent].rsplit(" ", 1)[0])
        else:
            out.append(s)
    return out if out else [cleaned[:max_chars_per_sent]]


class SwahiliTranslator:
    """Batch EN->SW translator backed by Helsinki-NLP/opus-mt-en-sw."""

    def __init__(
        self,
        device: torch.device,
        model_name: str = MODEL_REGISTRY["translator"]["name"],
        batch_size: int = 32,
        num_beams: int = 2,
        max_new_tokens: int = 96,
    ) -> None:
        self.device = device
        self.model_name = model_name
        self.batch_size = batch_size
        self.num_beams = num_beams
        self.max_new_tokens = max_new_tokens
        self.tokenizer = None
        self.model = None
        self.resolved_sha = "unknown"

    def _load(self) -> None:
        if self.model is not None:
            return
        print(f"[Translator] Loading {self.model_name} on {self.device} ...")
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(self.model_name)
            self.resolved_sha = info.sha or "unknown"
        except Exception:
            self.resolved_sha = MODEL_REGISTRY["translator"]["verified_sha_prefix"]

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            self.model_name, dtype=dtype
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def translate_texts(self, texts: List[str]) -> List[str]:
        """Translate a list of English article leads into Swahili via batched sentence MT."""
        self._load()
        assert self.tokenizer is not None and self.model is not None

        all_sents: List[str] = []
        boundaries: List[Tuple[int, int]] = []
        for t in texts:
            sents = split_for_translation(t)
            start = len(all_sents)
            all_sents.extend(sents)
            boundaries.append((start, len(all_sents)))

        # Sort by length for faster padded batches, then unsort
        order = sorted(range(len(all_sents)), key=lambda i: len(all_sents[i]))
        translated_sents = [""] * len(all_sents)

        total_batches = (len(order) + self.batch_size - 1) // self.batch_size
        for b_idx in range(total_batches):
            idxs = order[b_idx * self.batch_size : (b_idx + 1) * self.batch_size]
            batch_txt = [all_sents[i] for i in idxs]
            enc = self.tokenizer(
                batch_txt,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=160,
            ).to(self.device)
            gen = self.model.generate(
                **enc,
                do_sample=False,
                num_beams=self.num_beams,
                max_new_tokens=self.max_new_tokens,
                no_repeat_ngram_size=3,
            )
            decoded = self.tokenizer.batch_decode(gen, skip_special_tokens=True)
            for orig_i, sw_txt in zip(idxs, decoded):
                translated_sents[orig_i] = _WS_RE.sub(" ", sw_txt.strip())

            if (b_idx + 1) % 25 == 0 or (b_idx + 1) == total_batches:
                print(
                    f"[Translator] Batch {b_idx + 1}/{total_batches} "
                    f"({min((b_idx + 1) * self.batch_size, len(order))}/{len(order)} sentences)"
                )

        outputs: List[str] = []
        for start, end in boundaries:
            joined = " ".join(s for s in translated_sents[start:end] if s)
            outputs.append(joined.strip())
        return outputs

    def translate_splits(
        self,
        processed_dir: Path = PROCESSED_DATA_DIR,
        force: bool = False,
    ) -> Dict:
        """Translate target_unlabeled, target_val, target_test, and alignment_parallel."""
        processed_dir = Path(processed_dir)
        jobs = [
            ("target_unlabeled", "target_unlabeled_en.csv", "target_unlabeled_sw.csv"),
            ("target_val", "target_val_en.csv", "target_val_sw.csv"),
            ("target_test", "target_test_en.csv", "target_test_sw.csv"),
            ("alignment_parallel", "alignment_parallel_en.csv", "alignment_parallel_sw.csv"),
        ]

        reset_peak_vram(self.device)
        t0 = time.time()
        stats: Dict[str, Dict] = {}
        samples: List[Dict] = []

        for split_name, in_file, out_file in jobs:
            in_path = processed_dir / in_file
            out_path = processed_dir / out_file
            df = pd.read_csv(in_path)
            if out_path.exists() and not force:
                existing = pd.read_csv(out_path)
                if len(existing) == len(df) and "text_sw" in existing.columns:
                    print(f"[Translator] Reusing cached {out_path.name} ({len(existing)} rows)")
                    stats[split_name] = {
                        "count": int(len(existing)),
                        "empty_sw": int((existing["text_sw"].fillna("").str.len() < 5).sum()),
                        "avg_words_sw": round(
                            float(existing["text_sw"].fillna("").str.split().str.len().mean()), 1
                        ),
                        "cached": True,
                    }
                    if not samples and len(existing) > 0:
                        for i in range(min(3, len(existing))):
                            samples.append(
                                {
                                    "split": split_name,
                                    "news_id": str(existing.iloc[i]["news_id"]),
                                    "en_preview": str(existing.iloc[i]["text_en"])[:220],
                                    "sw_preview": str(existing.iloc[i]["text_sw"])[:220],
                                }
                            )
                    continue

            print(f"[Translator] Translating {split_name} ({len(df)} articles)...")
            s_t0 = time.time()
            sw_texts = self.translate_texts(df["text_en"].fillna("").tolist())
            df["text_sw"] = sw_texts
            df.to_csv(out_path, index=False)
            empty_cnt = int((df["text_sw"].fillna("").str.len() < 5).sum())
            stats[split_name] = {
                "count": int(len(df)),
                "empty_sw": empty_cnt,
                "avg_words_sw": round(
                    float(df["text_sw"].fillna("").str.split().str.len().mean()), 1
                ),
                "duration_sec": round(time.time() - s_t0, 2),
                "cached": False,
            }
            if split_name == "target_test":
                for i in range(min(3, len(df))):
                    samples.append(
                        {
                            "split": split_name,
                            "news_id": str(df.iloc[i]["news_id"]),
                            "en_preview": str(df.iloc[i]["text_en"])[:220],
                            "sw_preview": str(df.iloc[i]["text_sw"])[:220],
                        }
                    )

        manifest = {
            "translation_model": self.model_name,
            "model_commit_sha": self.resolved_sha,
            "target_language": "Swahili (sw)",
            "decoding": f"deterministic greedy/beam (do_sample=False, num_beams={self.num_beams})",
            "device": str(self.device),
            "peak_vram_mb": get_peak_vram_mb(self.device),
            "total_duration_sec": round(time.time() - t0, 2),
            "splits": stats,
            "sample_translations": samples,
        }
        with (processed_dir / "translation_manifest.json").open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        return manifest
