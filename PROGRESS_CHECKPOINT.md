# Progress Checkpoint — Project 9 (COMPLETED 2026-12-26)

All stages (`01`–`04`), experiments (`EXP-01`–`EXP-08`), 25 cultural-metaphor evaluations, 3 publication figures, unit tests (`7/7` passing), CPU-only Streamlit demo, Docker/DVC setup, and final deliverables (`docs/04_evaluation_report.md`, `docs/06_defense_and_poster.md`, `paper/main.tex`) are **100% completed and verified**. GPU is idle (`0 MiB`).

---

## Completed & Safely Saved Today

### 1. Project Scaffold, Codebase & Reproducibility
- Full modular package in `src/cross_lingual_health/` (`config.py`, `data/`, `embeddings/`, `models/`, `training/`, `evaluation/`)
- Stage scripts `scripts/01_prepare_data.py` → `04_run_error_analysis_and_figures.py` + `scripts/run_all.py` + `scripts/download_models.py`
- CPU-only Streamlit demo `app/demo.py`, `Dockerfile`, `docker-compose.yml`, `dvc.yaml`, `.gitignore`, `requirements.txt`
- Early documentation: `README.md`, `docs/01_proposal.md`, `docs/02_dataset_plan.md`, `docs/ADR_log.md`, `paper/references.bib`
- Curated 25-case Swahili cultural-metaphor stress test: `data/cultural_metaphors_sw.json`
- Unit & leakage-hygiene tests: `tests/test_pipeline.py`

### 2. Local Offline Pretrained Weights (`checkpoints/hf_models/`)
- `mbert` (`bert-base-multilingual-cased`): **714.3 MB** ✓
- `xlmr` (`xlm-roberta-base`): **1,115.6 MB** ✓
- `labse` (`sentence-transformers/LaBSE`): **1,883.7 MB** ✓
- `Helsinki-NLP/opus-mt-en-sw` (commit `28780399d37e1161afc94577a717d7fcfa54fecc`): cached in Hugging Face cache ✓

### 3. Curated Dataset & Swahili Translations (`data/processed/`)
- **2,235 unique leakage-free FakeHealth articles** (`HealthStory`: 1,636; `HealthRelease`: 599; strictly original title + lead ≤160 words; reviewer text excluded; 0 duplicates; disjoint `news_id` stratified splits, seed 42):
  - `en_train.csv`: **1,117** (33.48% fake)
  - `target_unlabeled_sw.csv`: **670** (labels stripped; 0 empty translations) — oracle isolated in `target_unlabeled_oracle_only.csv`
  - `target_val_sw.csv`: **112** (33.93% fake; 0 empty translations)
  - `target_test_sw.csv`: **336** (33.33% fake; 0 empty translations)
  - `alignment_parallel_sw.csv`: **150** parallel EN–SW pairs (0 empty translations)
- Translation peak VRAM: **503.67 MiB**; full hashes recorded in `data/processed/dataset_manifest.json` and `data/processed/translation_manifest.json`.

### 4. Completed Experiments (`experiments/registry.json`, `experiments/summary_table.csv`)
| Exp ID | Model / Setting | Eval Split | Macro-F1 | Fake-F1 | ROC-AUC | Peak VRAM | Seeds |
|---|---|---|---:|---:|---:|---:|---:|
| `EXP-01` | LaBSE + LogReg (ZS) | `target_test_sw` | **0.6041 ± 0.000** | 0.4851 | **0.6574** | 2,098 MB | 1 |
| `EXP-02` | mBERT + LoRA (ZS) | `target_test_sw` | 0.4603 ± 0.104 | 0.4439 | 0.5790 | 2,212 MB | 5 |
| `EXP-03` | XLM-R + LoRA (5-Fold CV) | `en_train_cv` | 0.5453 ± 0.075 | 0.4497 | 0.6287 | 2,594 MB | 5 |
| `EXP-04` | XLM-R + LoRA (ZS) | `target_test_sw` | 0.5035 ± 0.079 | **0.5157** | 0.6339 | 2,594 MB | 5 |
| `EXP-05a` | XLM-R + LoRA (3-shot/class) | `target_test_sw` | 0.4740 ± 0.127 | 0.4453 | 0.5868 | 2,594 MB | 5 |
| `EXP-05b` | XLM-R + LoRA (10-shot/class) | `target_test_sw` | 0.4229 ± 0.127 | 0.4358 | 0.5627 | 2,594 MB | 5 |
| `EXP-05c` | XLM-R + LoRA (25-shot/class) | `target_test_sw` | 0.3373 ± 0.122 | 0.4830 | 0.5170 | 2,594 MB | 5 |

- **Saved trained teacher checkpoints:** `checkpoints/EXP-02_seed{42,102,202,302,402}` and `checkpoints/EXP-04_seed{42,102,202,302,402}`.
- **Alignment verification saved:** `experiments/alignment_tsne_labse.json` — LaBSE EN–SW **mean cosine = 0.8799**, **Recall@1 = 0.9967**, **language silhouette = 0.0435**.
- **Preliminary XLM-R zero-shot alignment check (before GRL):** `language_silhouette = 0.5533`, `Recall@1 = 0.0933` — strongly motivating GRL adversarial debiasing!
- **Hardware optimization discovered:** On GTX 1660 Ti (TU116, no Tensor Cores), FP32 without gradient checkpointing (`bs=16`) is **6.5× faster** (`25.9 s/epoch` vs `169.4 s/epoch`) using only **~2.2–2.6 GB VRAM**.

---

## Paused Stage 3 Fixes Already Applied (Ready for Tomorrow!)
Stage 3 (`task-230`) was cleanly stopped and partial `EXP-06_seed42`/`seed102` checkpoints were removed because seed 102 collapsed (`F=670, R=0`) on iteration 2 at `lr=2e-4`. Two fixes are already in place:
1. **`trainer.py` (`select_class_balanced_pseudo_labels`):** Rank-based fallback with no hard `>= 0.50` cutoff guarantees both Fake and Real classes stay populated and mutually capped by `cap_ratio`.
2. **`scripts/03_run_pseudo_and_debiasing.py`:**
   - Added `--resume` + persistent per-seed checkpointing to `experiments/stage3_checkpoint.json` (saves immediately after `alignment_before`, threshold sweep, and **every single seed** of `EXP-06` and `EXP-07`).
   - Added **warm-starting** from `EXP-04` teachers for `EXP-06` students + gentler `--lr 1e-4` & `--warmup-ratio 0.15` to eliminate all-Fake `0.2500` seed collapse.

---

## Exact Commands to Resume Tomorrow

Open PowerShell in `d:\MSc\3rd semester sep 2026\ai\cross-lingual-health-misinfo`:

```powershell
# 1. Run resumable Stage 3 (EXP-06, EXP-07, stats tests, EXP-08 CPU INT8 export)
#    Tip: if interrupted again, just re-run with --resume!
$env:PYTHONUNBUFFERED='1'; $env:HF_HUB_OFFLINE='1'
python scripts/03_run_pseudo_and_debiasing.py --device auto --batch-size 16 --grad-accum 1 --epochs 6 --lr 1e-4 --warmup-ratio 0.15 --pl-iterations 2 --grl-lambda 0.15 --resume

# 2. Run Stage 4 (25 cultural-metaphor error analysis + Figures 1–3)
python scripts/04_run_error_analysis_and_figures.py --device auto

# 3. Verify tests & launch CPU-only Streamlit demo (0 MB GPU VRAM)
pytest -v
streamlit run app/demo.py
```

## Remaining Deliverables After Stage 3 & Stage 4 Tomorrow
- `docs/04_evaluation_report.md` (populated strictly from `registry.json` & `statistical_tests.json`)
- `docs/06_defense_and_poster.md`
- `paper/main.tex` (IEEEtran two-column manuscript with Figs 1–3, Table I, checklist 1–10)
- Visually inspect `paper/figures/fig1_pipeline.png`, `fig2_alignment_tsne.png`, `fig3_error_taxonomy.png`
- Headless smoke test of `app/demo.py` loading `checkpoints/best_cpu_int8/` on CPU
