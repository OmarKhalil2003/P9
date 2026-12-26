"""FakeHealth curation with strict leakage prevention and disjoint splitting."""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from cross_lingual_health.config import (
    FAKEHEALTH_ZIP_URL,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    ProjectConfig,
)

# Phrases that must never leak reviewer commentary into article features
_BOILERPLATE_RE = re.compile(
    r"(https?://\S+|www\.\S+|[\w.+-]+@[\w-]+\.[\w.-]+)", re.IGNORECASE
)
_WHITESPACE_RE = re.compile(r"\s+")


def clean_article_text(title: str, body: str, max_words: int = 160) -> str:
    """Build leakage-free input text from original article title and lead body."""
    title_clean = _WHITESPACE_RE.sub(" ", (title or "").strip())
    body_str = (body or "").strip()

    # Cut press-release footer blocks after ###
    if "###" in body_str:
        body_str = body_str.split("###", 1)[0].strip()

    body_str = _BOILERPLATE_RE.sub(" ", body_str)
    paragraphs = [p.strip() for p in re.split(r"\n+", body_str) if len(p.strip()) > 20]
    lead_joined = _WHITESPACE_RE.sub(" ", " ".join(paragraphs))
    words = lead_joined.split()
    lead_trunc = " ".join(words[:max_words])

    if title_clean and lead_trunc:
        # Avoid repeating the title verbatim at the start of the body
        if lead_trunc.lower().startswith(title_clean.lower()[:40]):
            return lead_trunc
        return f"{title_clean}. {lead_trunc}"
    return title_clean or lead_trunc


def build_leakage_free_record(
    review: Dict,
    content: Dict,
    source_name: str,
    max_words: int = 160,
) -> Optional[Dict]:
    """Create a curated article dict using ONLY original article fields and rating.

    Explicitly ignores HealthNewsReview's reviewer `title`, `description`,
    `summary`, and `criteria` fields to prevent target leakage.
    """
    news_id = review.get("news_id")
    rating = review.get("rating")
    if not news_id or rating is None:
        return None
    try:
        rating_val = float(rating)
    except (TypeError, ValueError):
        return None
    if rating_val < 0 or rating_val > 5:
        return None

    # Label convention from Dai et al. (2020): rating < 3 -> fake/misinfo (1), >= 3 -> real (0)
    label = 1 if rating_val < 3.0 else 0

    original_title = review.get("original_title") or content.get("title") or ""
    body_text = content.get("text") or ""
    text_en = clean_article_text(original_title, body_text, max_words=max_words)
    if len(text_en) < 40:
        return None

    norm_hash = hashlib.sha256(text_en.lower().encode("utf-8")).hexdigest()
    return {
        "news_id": f"{source_name}_{news_id}",
        "raw_news_id": news_id,
        "source": source_name,
        "rating": rating_val,
        "label": label,
        "original_title": _WHITESPACE_RE.sub(" ", original_title.strip()),
        "text_en": text_en,
        "text_hash": norm_hash,
        "word_count": len(text_en.split()),
        "news_source": str(review.get("news_source") or "unknown"),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class FakeHealthCurator:
    """Downloads, curates, deduplicates, and splits FakeHealth without leakage."""

    def __init__(
        self,
        raw_dir: Path = RAW_DATA_DIR,
        processed_dir: Path = PROCESSED_DATA_DIR,
        config: Optional[ProjectConfig] = None,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.processed_dir = Path(processed_dir)
        self.config = config or ProjectConfig()
        self.zip_path = self.raw_dir / "FakeHealth-master.zip"
        self.repo_dir = self.raw_dir / "FakeHealth-master"

    def download_and_extract(self) -> Path:
        """Download FakeHealth GitHub archive once if not already present."""
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        if not (self.repo_dir / "dataset" / "reviews").exists():
            if not self.zip_path.exists():
                print(f"[Data] Downloading FakeHealth from {FAKEHEALTH_ZIP_URL} ...")
                urllib.request.urlretrieve(FAKEHEALTH_ZIP_URL, self.zip_path)
            print(f"[Data] Extracting {self.zip_path} ...")
            with zipfile.ZipFile(self.zip_path, "r") as zf:
                zf.extractall(self.raw_dir)
        return self.repo_dir

    def load_curated_dataframe(self) -> pd.DataFrame:
        """Join review ratings with original article contents and deduplicate."""
        self.download_and_extract()
        dataset_dir = self.repo_dir / "dataset"
        records: List[Dict] = []

        for source_name in ("HealthStory", "HealthRelease"):
            reviews_path = dataset_dir / "reviews" / f"{source_name}.json"
            content_dir = dataset_dir / "content" / source_name
            with reviews_path.open("r", encoding="utf-8") as f:
                reviews = json.load(f)

            matched = 0
            for rev in reviews:
                nid = rev.get("news_id")
                if not nid:
                    continue
                content_path = content_dir / f"{nid}.json"
                if not content_path.exists():
                    continue
                with content_path.open("r", encoding="utf-8") as cf:
                    content = json.load(cf)
                rec = build_leakage_free_record(
                    rev, content, source_name, max_words=self.config.lead_max_words
                )
                if rec is not None:
                    records.append(rec)
                    matched += 1
            print(f"[Data] {source_name}: {matched}/{len(reviews)} valid curated articles")

        df = pd.DataFrame(records)
        before_dedup = len(df)
        df = df.drop_duplicates(subset=["text_hash"]).reset_index(drop=True)
        df = df.drop_duplicates(subset=["news_id"]).reset_index(drop=True)
        print(
            f"[Data] Total unique curated articles: {len(df)} "
            f"(dropped {before_dedup - len(df)} duplicates)"
        )
        return df

    def create_disjoint_splits(
        self, df: pd.DataFrame
    ) -> Tuple[Dict[str, pd.DataFrame], Dict]:
        """Stratified disjoint split by (source, label) with zero news_id overlap."""
        cfg = self.config
        total = (
            cfg.en_train_frac
            + cfg.target_unlabeled_frac
            + cfg.target_val_frac
            + cfg.target_test_frac
        )
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split fractions must sum to 1.0, got {total}")

        strat_key = df["source"] + "_" + df["label"].astype(str)
        en_train, target_pool = train_test_split(
            df,
            test_size=(1.0 - cfg.en_train_frac),
            stratify=strat_key,
            random_state=cfg.split_seed,
        )

        # Split target_pool into target_unlabeled vs (target_val + target_test)
        strat_pool = target_pool["source"] + "_" + target_pool["label"].astype(str)
        eval_frac_in_pool = (cfg.target_val_frac + cfg.target_test_frac) / (
            1.0 - cfg.en_train_frac
        )
        target_unlabeled, target_eval = train_test_split(
            target_pool,
            test_size=eval_frac_in_pool,
            stratify=strat_pool,
            random_state=cfg.split_seed,
        )

        # Split target_eval into target_val vs target_test
        strat_eval = target_eval["source"] + "_" + target_eval["label"].astype(str)
        test_frac_in_eval = cfg.target_test_frac / (
            cfg.target_val_frac + cfg.target_test_frac
        )
        target_val, target_test = train_test_split(
            target_eval,
            test_size=test_frac_in_eval,
            stratify=strat_eval,
            random_state=cfg.split_seed,
        )

        splits = {
            "en_train": en_train.reset_index(drop=True),
            "target_unlabeled": target_unlabeled.reset_index(drop=True),
            "target_val": target_val.reset_index(drop=True),
            "target_test": target_test.reset_index(drop=True),
        }

        # Verify strict disjointness of news_id and text_hash
        seen_ids = set()
        for name, sdf in splits.items():
            overlap = seen_ids.intersection(sdf["news_id"].tolist())
            if overlap:
                raise AssertionError(f"Disjointness violated in {name}: {len(overlap)} ids")
            seen_ids.update(sdf["news_id"].tolist())

        # Save processed CSVs (unlabeled pool strips labels!)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        splits["en_train"].to_csv(self.processed_dir / "en_train.csv", index=False)
        splits["target_val"].to_csv(self.processed_dir / "target_val_en.csv", index=False)
        splits["target_test"].to_csv(self.processed_dir / "target_test_en.csv", index=False)

        unlabeled_cols = [c for c in splits["target_unlabeled"].columns if c not in ("label", "rating")]
        splits["target_unlabeled"][unlabeled_cols].to_csv(
            self.processed_dir / "target_unlabeled_en.csv", index=False
        )
        # Oracle labels strictly isolated for post-hoc pseudo-label noise diagnostics ONLY
        splits["target_unlabeled"][["news_id", "source", "rating", "label"]].to_csv(
            self.processed_dir / "target_unlabeled_oracle_only.csv", index=False
        )

        # Build parallel alignment verification sample from en_train (eval-only visualization)
        align_sample = splits["en_train"].sample(
            n=min(cfg.alignment_sample_size, len(splits["en_train"])),
            random_state=cfg.split_seed,
        )
        align_sample.to_csv(self.processed_dir / "alignment_parallel_en.csv", index=False)

        manifest = {
            "dataset": "FakeHealth (Dai et al., 2020)",
            "source_url": FAKEHEALTH_ZIP_URL,
            "license_note": "Non-commercial academic research use only; raw text excluded from Git.",
            "label_definition": "rating < 3 -> 1 (Misinformation/Fake); rating >= 3 -> 0 (Reliable/Real)",
            "leakage_prevention": (
                "Features built strictly from original_title + lead body (<=160 words). "
                "HealthNewsReview reviewer title, description, summary, and criteria excluded. "
                "Disjoint news_id stratified split across en_train, target_unlabeled, target_val, target_test."
            ),
            "split_seed": cfg.split_seed,
            "total_unique_articles": int(len(df)),
            "splits": {},
            "file_sha256": {},
        }
        for name, sdf in splits.items():
            manifest["splits"][name] = {
                "count": int(len(sdf)),
                "fake_count": int((sdf["label"] == 1).sum()),
                "real_count": int((sdf["label"] == 0).sum()),
                "fake_ratio": round(float((sdf["label"] == 1).mean()), 4),
                "sources": {k: int(v) for k, v in sdf["source"].value_counts().to_dict().items()},
                "avg_words": round(float(sdf["word_count"].mean()), 1),
            }
        for fname in (
            "en_train.csv",
            "target_unlabeled_en.csv",
            "target_unlabeled_oracle_only.csv",
            "target_val_en.csv",
            "target_test_en.csv",
            "alignment_parallel_en.csv",
        ):
            manifest["file_sha256"][fname] = _sha256_file(self.processed_dir / fname)

        manifest_path = self.processed_dir / "dataset_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return splits, manifest
