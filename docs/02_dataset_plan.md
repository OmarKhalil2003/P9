# Dataset Plan & Data Card — Project 9

## 1. Source Dataset: FakeHealth (Dai et al., 2020)
- **Repository:** https://github.com/EnyanDai/FakeHealth (archived `master.zip`)
- **Paper:** Dai, E., Sun, Y., & Wang, S. (2020). *Ginger Cannot Cure Cancer: Battling Fake Health News with a Comprehensive Data Repository.* arXiv:2002.00837.
- **License & Ethics:** Strictly **non-commercial academic research and educational use only**. Raw FakeHealth articles and translated texts are excluded from Git via `.gitignore` and are **not redistributed**.
- **Sub-datasets Used:**
  - `HealthStory` (mainstream media health news stories)
  - `HealthRelease` (university / research-center / corporate press releases)
- **Label Definition (per Dai et al., 2020):**
  - Ground-truth `HealthNewsReview.org` score (`0–5` stars)
  - `rating < 3` → **`label = 1`** (*Misinformation / Unreliable*)
  - `rating ≥ 3` → **`label = 0`** (*Reliable / Evidence-Consistent*)

## 2. Leakage Prevention Contract
A common flaw with FakeHealth is accidentally concatenating reviewer-written fields (`title`, `description`, `summary`, or `criteria` explanations), which directly describe whether the article passed or failed review. Our loader (`src/cross_lingual_health/data/fakehealth_loader.py`) enforces:
1. **Input features (`text_en`)** are constructed **solely** from `original_title` (or `content.title`) + the first `≤160` words of cleaned `content.text` (URLs, emails, and `###` press-release footers removed).
2. **Forbidden fields:** HealthNewsReview's reviewer `title`, `description`, `summary`, and `criteria` are never read into features.
3. **Deduplication:** Exact normalized SHA-256 text hashing removes duplicate articles prior to splitting.
4. **Disjoint Splitting:** Stratified by `(source, label)` with fixed seed `42` and verified zero `news_id` overlap across all splits.
5. **Unlabeled Pool Hygiene:** `label` and `rating` columns are physically stripped from `target_unlabeled_en.csv` and `target_unlabeled_sw.csv`. Oracle labels reside solely in `target_unlabeled_oracle_only.csv` for post-hoc pseudo-label noise-rate logging.

## 3. Curated Split Statistics (Seed = 42)
Total unique curated articles: **2,235**

| Split | Language | Articles | Fake (`1`) | Real (`0`) | Fake % | HealthStory | HealthRelease | Avg EN Words |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `en_train` | English (`en`) | 1,117 | 374 | 743 | 33.48% | 818 | 299 | 160.4 |
| `target_unlabeled` | Swahili (`sw`, labels stripped) | 670 | 224 | 446 | 33.43% | 490 | 180 | 160.4 |
| `target_val` | Swahili (`sw`, tuning & few-shot pool) | 112 | 38 | 74 | 33.93% | 82 | 30 | 162.2 |
| `target_test` | Swahili (`sw`, strictly held-out) | 336 | 112 | 224 | 33.33% | 246 | 90 | 159.7 |
| **Total** | — | **2,235** | **748** | **1,487** | **33.47%** | **1,636** | **599** | — |

### File Integrity SHA-256 (`data/processed/dataset_manifest.json`)
- `en_train.csv`: `5d196e3430c02f8828506a64c55da4af611dae4c9d7c0358f33defed65eebb8a`
- `target_unlabeled_en.csv`: `439a70129df1eba25367b685d8e3855922ec23b0f3bdd9e4fc4ffe208b0f066a`
- `target_unlabeled_oracle_only.csv`: `0e1fe889eb81842a820dbc6cca25c8363bc9f2173584f9c5433512c170d72b11`
- `target_val_en.csv`: `6a4139bf84c3240e3c5e67c7ada0183172e3161bd6c42a991c1559205a25ac58`
- `target_test_en.csv`: `a892f904b29f6b4d07a9591d52d3799aed3068098a6cf5cda07f6ce61b852c3f`
- `alignment_parallel_en.csv`: `e6a7932143f44161dc78451973197777c284e3264310afd90cc58849f083adc7`

## 4. Target-Language Translation Plan
- **Model:** `Helsinki-NLP/opus-mt-en-sw` (MarianMT, commit prefix `28780399`)
- **Decoding:** Deterministic offline (`do_sample=False, num_beams=2, no_repeat_ngram_size=3, max_new_tokens=96`), sentence-chunked (up to 7 sentences/article), FP16 on CUDA.
- **Note on Simulated Unlabeled Target Data:** As acknowledged in Project Pack 9 Section 2.3, target-language text is machine-translated from English `FakeHealth` ("simulated unlabeled"). To probe real-world cultural/linguistic shift beyond translationese, we additionally evaluate a **25-case curated Swahili cultural-metaphor stress test** (`data/cultural_metaphors_sw.json`).
- *Exact translation manifest (`data/processed/translation_manifest.json`):*
  - **Resolved commit SHA:** `28780399d37e1161afc94577a717d7fcfa54fecc`
  - **Device / Peak VRAM:** `cuda` (GTX 1660 Ti), **503.67 MiB** peak VRAM
  - **Total duration:** 721.92 s (~12.0 min)
  - **Split completeness:** `target_unlabeled` 670/670 (0 empty, avg 146.9 words), `target_val` 112/112 (0 empty, avg 144.8 words), `target_test` 336/336 (0 empty, avg 147.7 words), `alignment_parallel` 150/150 (0 empty, avg 145.8 words)
  - **Observed MT nuance (documented for error analysis):** Occasional proper-noun/weekday drift (`"THURSDAY"` → `"JUMAPILI"` [Sunday], `"3-D Mammogram"` → `"eksirei ya 3-DMammram"`), highlighting why evaluating beyond synthetic translationese with native cultural metaphors is critical.
