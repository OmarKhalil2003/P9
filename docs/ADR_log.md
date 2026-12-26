# Architecture Decision Records (ADR Log) — Project 9

## ADR-001: Single Target Low-Resource Language (Swahili `sw`)
- **Date:** 2026-12-25
- **Context:** Project pack advises descoping to one target language first to avoid scope creep while keeping scientific depth high.
- **Decision:** Select **Swahili (`sw`)** — widely spoken in East Africa, underrepresented in health-fact-checking benchmarks, supported by `Helsinki-NLP/opus-mt-en-sw`, `xlm-roberta-base`, `bert-base-multilingual-cased`, and `LaBSE`.
- **Consequences:** Enables deep cultural-metaphor error analysis (25 Swahili cases covering herbal remedies, folk idioms, code-switching, sensational clickbait, and benign figurative traps) within local low-GPU compute budget.

## ADR-002: Strict Leakage-Free FakeHealth Feature Curation
- **Date:** 2026-12-25
- **Context:** FakeHealth JSON review files contain HealthNewsReview expert-written `title`, `description`, `summary`, and `criteria` explanations. Including these fields leaks the ground-truth rating directly into the text.
- **Decision:** Use **only** `original_title` (or `content.title`) + cleaned lead body (`<=160` words of `content.text`, stripping URLs/emails/`###` footers). Enforce disjoint `news_id` stratified splits (`50% en_train / 30% target_unlabeled / 5% target_val / 15% target_test`). Strip `label`/`rating` from `target_unlabeled_sw.csv`.
- **Consequences:** Reported F1 scores reflect genuine cross-lingual claim-quality assessment rather than reviewer-sentiment memorization.

## ADR-003: Deterministic Offline MarianMT Translation (`opus-mt-en-sw`)
- **Date:** 2026-12-25
- **Context:** Free online translation APIs have rate limits, silent version drift, and ethics concerns about sending health misinformation text to third parties.
- **Decision:** Translate target splits locally and deterministically (`do_sample=False, num_beams=2`) using pinned `Helsinki-NLP/opus-mt-en-sw` with sentence-level chunking and local caching. Record full Hugging Face commit SHA in `data/processed/translation_manifest.json`.
- **Consequences:** 100% reproducible offline translation, zero external API drift, no third-party transmission of misinformation text.

## ADR-004: Low-GPU PEFT/LoRA + FP16 AMP + Gradient Checkpointing (No `bitsandbytes` / `fairseq`)
- **Date:** 2026-12-25
- **Context:** Target machine has 16 GB RAM and GTX 1660 Ti (6 GB VRAM) on Windows 10/11 Python 3.10. Heavy full fine-tuning causes OOM; `bitsandbytes` and `fairseq` frequently fail to build cleanly on native Windows.
- **Decision:** Fine-tune `xlm-roberta-base` and `bert-base-multilingual-cased` with PEFT LoRA (`r=8, alpha=16, target_modules=["query","value"]`), FP16 AMP, gradient checkpointing, micro-batch 8 (`grad_accum=2`), `max_length=192`. Replace `fairseq`-dependent LASER locally with `sentence-transformers/LaBSE` (keeping an optional `backend="laser"` adapter for Linux/Docker).
- **Consequences:** Peak VRAM stays around ~1.7–2.2 GB (<40% of 6 GB), runs cleanly on both light GPU and CPU, and avoids fragile MSVC builds.

## ADR-005: Class-Balanced Confidence Thresholding for Pseudo-Labeling
- **Date:** 2026-12-25
- **Context:** Naive high-threshold pseudo-labeling on imbalanced health datasets easily collapses onto the majority class, hurting Fake-F1.
- **Decision:** Sweep threshold `tau` strictly on `target_val` (seed 42), freeze `tau` across seeds/iterations (matching Risk Register), apply confidence-weighted pseudo-label loss (`0.7 * conf`), and enforce `min_per_class` + `class_balanced_cap_ratio=1.6`. Isolate oracle labels in a separate CSV strictly for diagnostic noise-rate logging.
- **Consequences:** Prevents minority-class collapse and guarantees unbiased target-test evaluation.

## ADR-006: Merged CPU INT8 Dynamic Quantization for Zero-GPU Deployment
- **Date:** 2026-12-25
- **Context:** Live inference and the Streamlit demo should run comfortably on any student laptop without requiring a dedicated GPU.
- **Decision:** Merge the best validation-selected LoRA adapter into the base encoder (`merge_and_unload()`) and apply PyTorch dynamic INT8 quantization (`torch.ao.quantization.quantize_dynamic` on `nn.Linear`).
- **Consequences:** Cuts model disk footprint dramatically and serves interactive single-claim predictions on CPU with `0 MB GPU VRAM`.
