# Cross-Lingual Transfer for Low-Resource Health Misinformation Detection (Project 9)

A reproducible, **low-GPU, local-first** NLP pipeline that detects health misinformation in **Swahili (`sw`)** using **only English labeled data** (`FakeHealth`: `HealthStory` + `HealthRelease`) and **unlabeled Swahili target text** — combining **XLM-RoBERTa + PEFT/LoRA**, **class-balanced iterative pseudo-labeling**, **Gradient-Reversal-Layer (GRL) adversarial debiasing**, **cross-lingual alignment verification (LaBSE/LASER + t-SNE)**, and **CPU-only INT8 quantized deployment**.

## Why Low-GPU / Local-First?
| Component | Setting | Hardware Footprint |
|---|---|---|
| EN→SW Translation | `Helsinki-NLP/opus-mt-en-sw` (deterministic, offline cached) | ~0.7 GB VRAM (FP16) or CPU |
| Alignment & Baseline | `sentence-transformers/LaBSE` + LogReg (optional `laser_encoders`) | ~1.0 GB VRAM or CPU |
| Fine-Tuning (`XLM-R` / `mBERT`) | PEFT LoRA (`r=8, α=16`), FP16 AMP, grad checkpointing, batch 8×2, `max_len=192` | **~1.7–2.2 GB VRAM** (<40% of 6 GB GTX 1660 Ti) |
| Live Inference & Demo | Merged LoRA + PyTorch dynamic INT8 (`qint8` on `nn.Linear`) | **0 MB GPU VRAM (100% CPU)** |

Every script supports `--device auto|cpu|cuda`.

## Project Structure
```text
cross-lingual-health-misinfo/
├── app/demo.py                              # CPU-only Streamlit interactive demo
├── data/
│   ├── cultural_metaphors_sw.json           # 25 Swahili cultural-metaphor stress-test cases
│   ├── raw/                                 # (gitignored) FakeHealth archive
│   └── processed/                           # (gitignored) disjoint splits + manifests
├── docs/
│   ├── 01_proposal.md                       # Formal 2-page project proposal
│   ├── 02_dataset_plan.md                   # Data Card, license, split & MT manifest
│   ├── 04_evaluation_report.md              # Full evaluation report & metaphor analysis
│   ├── 06_defense_and_poster.md             # Defense slides & poster guide
│   └── ADR_log.md                           # Architecture Decision Records
├── experiments/                             # Registry JSON, summary CSV, sig tests, t-SNE
├── paper/
│   ├── main.tex                             # IEEEtran two-column manuscript
│   ├── references.bib                       # Verified BibTeX citations
│   └── figures/                             # 300-DPI Figs 1–3
├── scripts/
│   ├── 01_prepare_data.py                   # Curate FakeHealth + translate EN→SW
│   ├── 02_run_alignment_and_baselines.py    # EXP-01..EXP-05 (LaBSE, mBERT, CV, ZS, Few-Shot)
│   ├── 03_run_pseudo_and_debiasing.py       # EXP-06..EXP-08 (PL, GRL debiasing, CPU INT8)
│   ├── 04_run_error_analysis_and_figures.py # Cultural-metaphor eval + Figs 1–3
│   └── run_all.py                           # Sequential end-to-end runner
├── src/cross_lingual_health/                # Modular OOP package
├── tests/test_pipeline.py                   # Unit & leakage-hygiene tests
├── Dockerfile                               # CPU-only reproducible container
├── docker-compose.yml                       # Local demo service
├── dvc.yaml                                 # Pipeline lineage
└── requirements.txt
```

## Quick Start

### 1. Install Lightweight Dependencies
```bash
python -m pip install -r requirements.txt
```
*(No `bitsandbytes` or `fairseq` needed on Windows. For optional LASER backend on Linux/Docker, install `laser-encoders` separately.)*

### 2. Run Full Pipeline (Light GPU or CPU-Only)
```bash
# Auto-detects light GPU (~2 GB VRAM) or falls back to CPU
python scripts/run_all.py --device auto

# Strict CPU-only mode
python scripts/run_all.py --device cpu
```

### 3. Run Unit & Leakage-Hygiene Tests
```bash
pytest -v
```

### 4. Launch CPU-Only Interactive Demo (0 MB GPU VRAM)
```bash
streamlit run app/demo.py
```

### 5. Run via Docker (CPU-Only)
```bash
docker compose up --build
```

## Data Ethics & Licensing
- **FakeHealth** (Dai et al., 2020) is downloaded locally for **non-commercial academic research only** and is explicitly excluded from version control via `.gitignore`.
- No raw misinformation articles are redistributed in this repository.
- Features strictly use original article titles and lead paragraphs (never HealthNewsReview expert review titles, summaries, or criteria explanations) to guarantee zero target leakage.
- The 25-case Swahili cultural-metaphor stress-test set is academically framed and contains no harmful actionable medical instructions.
