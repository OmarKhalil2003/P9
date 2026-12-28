# 🛡️ Spotting Fake Health News in Swahili (Project 9)

**Cross-Lingual Transfer for Low-Resource Health Misinformation Detection**

---

## 🌍 What Is This Project? (Super Easy Explanation)

False health rumors (like *"boiled wild roots cure heart disease in 7 days!"*) spread on phones in every language. Most AI fact-checkers only work well in **English** because English has thousands of doctor-checked articles. **Swahili** has almost none.

**Our goal is simple:**
> Teach an AI using **ONLY English labeled news** — and **NO labeled Swahili data** — so it can spot suspicious health claims in Swahili, running comfortably on a normal laptop.

### How It Works in 4 Simple Steps
1. **Study English (`FakeHealth`):** Train a multilingual AI (`XLM-RoBERTa`) on `1,117` English health articles graded by doctors — with **zero cheating** (all doctor review summaries are deleted so the AI only reads the real headline + opening paragraph).
2. **Self-Practice in Swahili (Pseudo-Labeling):** Let the trained AI guess `670` unlabeled Swahili articles and keep a **balanced mix** of its most confident Fake & Real guesses to practice for 2 rounds.
3. **Ignore the Language (Adversarial Debiasing / GRL):** Play a friendly two-player game during training:
   - *Player 1 (Fact Checker):* tries to predict Fake vs Real.
   - *Player 2 (Language Detective):* tries to guess English vs Swahili — and a flip switch (`GRL`) teaches the AI to **confuse** it, so the AI focuses on the *health claim*, not the language!
4. **Test Honestly & Run on CPU:** Grade on `336` locked Swahili articles + `25` native Swahili cultural-metaphor examples, and serve a live web app that runs **100% on CPU (`0 MB GPU`)**.

### Why It Runs Easily on a Normal Laptop
- **LoRA ("Tiny Sticky Notes"):** Instead of retraining all `278M` parameters, we freeze `99.89%` of the AI and only train **`296K` parameters (`0.11%` — just `1.17 MB` saved weights!)**.
- **Hardware Tuning:** On a normal GTX 1660 Ti (`6 GB`), plain FP32 without checkpointing ran **6.5× faster** (`25.9 s/epoch` vs `169.4 s/epoch`) using only **1.3–3.7 GB VRAM**.
- **Instant Live Demo:** This repo includes the tiny **`1.17 MB` trained LoRA adapter** (`trained_adapter/EXP-06_seed202/`), so **you do NOT need to train anything** to test the live Swahili detector!

---

## 🚀 Step-by-Step: How to Run (Works Immediately After Cloning!)

### Option 1: Instant Live Demo (NO Training Needed!)

**Step 1 — Clone the repository**
```bash
git clone https://github.com/OmarKhalil2003/P9.git
cd P9
```

**Step 2 — Install Python packages** *(Python 3.10+ recommended)*
```bash
python -m pip install -r requirements.txt
```

**Step 3 — Launch the Live Web App (CPU-only, `0 MB GPU`)**
```bash
streamlit run app/demo.py
```
Your browser will open automatically at **`http://localhost:8501`**.
> The first time you click the **Live Claim Checker**, it automatically downloads the public `xlm-roberta-base` base model once (~1.1 GB) from Hugging Face and attaches our bundled **1.17 MB trained LoRA adapter** (`trained_adapter/EXP-06_seed202/`). No GPU and no training required!

**Step 4 (Optional) — Run the automated tests**
```bash
pytest -v
```
*(Checks GRL gradient math, zero data leakage, metrics, balanced pseudo-labeling, and exports.)*

---

### Option 2: Run With Docker (CPU-Only)
```bash
git clone https://github.com/OmarKhalil2003/P9.git
cd P9
docker compose up --build
```
Then open **`http://localhost:8501`**.

---

### Option 3: Re-Run Full Training & Experiments Yourself (Optional)

If you want to download `FakeHealth`, re-translate Swahili, and re-train all models from scratch:

1. **Windows tip (prevents Hugging Face `hf_xet` stalls):**
   ```powershell
   $env:HF_HUB_DISABLE_XET='1'
   python scripts/download_models.py mbert xlmr labse
   ```
2. **Fast 1-seed run** *(great for testing the whole pipeline quickly):*
   ```powershell
   $env:HF_HUB_DISABLE_XET='1'
   python scripts/01_prepare_data.py --device auto
   python scripts/02_run_alignment_and_baselines.py --device auto --seeds 42 --skip-cv --epochs 4
   python scripts/03_run_pseudo_and_debiasing.py --device auto --seeds 42 --epochs 4 --skip-sweep --resume
   python scripts/04_run_error_analysis_and_figures.py --device auto
   ```
3. **Full paper reproduction** *(all 5 matched seeds + English 5-fold CV; ~2 hrs on a 6 GB GPU):*
   ```powershell
   $env:HF_HUB_DISABLE_XET='1'
   python scripts/run_all.py --device auto
   ```
   - **No GPU?** Change `--device auto` to `--device cpu`.
   - **Interrupted Stage 3?** Re-run `scripts/03_run_pseudo_and_debiasing.py` with `--resume` — every finished seed is saved in `experiments/stage3_checkpoint.json`.

---

## 📊 Key Results at a Glance

Evaluated on **`336` held-out Swahili articles** (`FakeHealth` — zero reviewer spoilers leaked) and **`25` native Swahili cultural metaphors**:

| Experiment | Model / Method | Raw Macro-F1 (`t=0.50`) | Calibrated Macro-F1 | Fake-F1 | P@10 | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|
| `EXP-01` | LaBSE + Simple Linear (ZS) | **0.6041** | — | 0.4851 | 0.500 | 2.10 GB |
| `EXP-02` | mBERT + LoRA (ZS, 5 seeds) | 0.4603 | 0.5442 | 0.4439 | 0.460 | 2.21 GB |
| `EXP-03` | XLM-R + LoRA (EN 5-Fold CV) | 0.5453 | — | 0.4497 | 0.480 | 2.59 GB |
| `EXP-04` | XLM-R + LoRA (ZS, 5 seeds) | 0.5035 | 0.5359 | 0.5157 | 0.520 | 2.59 GB |
| `EXP-06` | XLM-R + Pseudo-Labeling (GRL OFF) | 0.4793 | 0.5293 | 0.5190 | 0.500 | **1.28 GB** |
| `EXP-07` | XLM-R + PL + GRL Debiasing (`λ=0.15`) | 0.4846 | **0.5712** | **0.5221** | **0.580** | 3.66 GB |
| `EXP-08` | Exported CPU FP32 / INT8 (`EXP-06_s202`) | **0.5977** / 0.2649 | — | 0.5271 / 0.5034 | 0.500 | **0 MB** |

- **Alignment (`150` parallel EN–SW pairs):** GRL debiasing pulled English & Swahili closer — alignment gap **4.7× bigger** (`0.0059 → 0.0276`), language silhouette dropped (`0.5533 → 0.4897`), Retrieval R@1 **+25%** (`0.0933 → 0.1167`).
- **25 Native Swahili Metaphors (zero translation!):** Zero-shot XLM-R panicked and called all 25 *Fake* (`0.3750` Macro-F1). Pseudo-labeling jumped to **`0.6180`** (+24.3 pts!), GRL reached **`0.5404`** (+16.5 pts!). Herbal cure-alls hit **5/5 (100%)**, while EN–SW code-switching (**2/5**) and benign figurative traps (**2/5**) remain hardest.
- **Honest Limits:** Machine translation produces occasional quirks (e.g., `"THURSDAY"` → `"JUMAPILI"`, `"Alzheimer's"` → `"Alzheimer Nebula"`), pseudo-label noise is `29–43%`, 5-seed paired *t*-tests are directional (`p = 0.225`), and naive dynamic INT8 hurts narrow logit margins (so the demo defaults to CPU FP32).

---

## 📁 What's Inside This Repository

```text
P9/
├── app/demo.py                              # Interactive CPU-only Streamlit web app
├── trained_adapter/EXP-06_seed202/          # Bundled 1.17 MB trained LoRA adapter (instant demo!)
├── presentation/
│   ├── Project9.pptx                        # 20-slide light-theme visual deck (+ speaker notes)
│   └── Project9.pdf                         # PDF export of the presentation
├── paper/
│   ├── main.tex                             # IEEE two-column manuscript (compile on Overleaf)
│   ├── references.bib                       # Verified citations
│   └── figures/                             # 300-DPI Figs 1–3
├── docs/
│   ├── 01_proposal.md                       # 2-page project proposal
│   ├── 02_dataset_plan.md                   # Data card, splits & translation SHA manifest
│   ├── 04_evaluation_report.md              # Full metrics, stats tests & metaphor analysis
│   ├── 06_defense_and_poster.md             # Defense & poster guide
│   └── ADR_log.md                           # Key design decisions
├── experiments/                             # Saved JSON/CSV results, stats & t-SNE data
├── data/
│   ├── cultural_metaphors_sw.json           # 25 Swahili cultural-metaphor test cases
│   └── processed/*manifest.json             # Hashes & split counts (raw text excluded)
├── scripts/                                 # Reproducible stage scripts (01–06 + run_all.py)
├── src/cross_lingual_health/                # Modular Python package
├── tests/test_pipeline.py                   # Unit & leakage-hygiene tests
├── Dockerfile & docker-compose.yml          # CPU-only container setup
├── dvc.yaml                                 # Pipeline stages
└── requirements.txt                         # Python dependencies
```

---

## ⚖️ Ethics, Licensing & Academic Use
- **FakeHealth** (Dai et al., 2020) is strictly for **non-commercial academic research**. Raw and translated article texts are excluded via `.gitignore` and **never redistributed** in this repository.
- This demo is an **academic research prototype only** — NOT a medical diagnostic or production moderation tool. Always verify health claims with qualified healthcare professionals.
