# Defense Presentation & Poster Guide — Project 9

**Title:** Cross-Lingual Transfer for Low-Resource Health Misinformation Detection (English `FakeHealth` → Swahili)

---

## 1. 10-Slide Defense Deck Outline (~12 Minutes + Q&A)

| Slide | Title | Core Content & Visual |
|---:|---|---|
| 1 | Title & Team | Project 9, Societal NLP / Public Health, RQ1, low-GPU local-first positioning |
| 2 | Public-Health Problem | English-centric NLP gap; false health claims in Swahili; cost of clinical annotation |
| 3 | Leakage-Free Data Plan | FakeHealth (`2,235` unique articles); **original title + lead only** (reviewer text banned); 50/30/5/15 disjoint split; MarianMT `opus-mt-en-sw` (`0` empty) |
| 4 | Pipeline Architecture | **`paper/figures/fig1_pipeline.png`** — LoRA (`r=8`), class-balanced 2-iter pseudo-labeling, GRL discriminator (`λ: 0 → 0.15`), CPU-only export |
| 5 | Engineering Highlight | TU116 (GTX 1660 Ti) discovery: FP32 w/o GC is **6.5× faster** (`25.9 s/ep` vs `169.4 s/ep`) at `1.28–3.66 GB` VRAM; Docker + DVC reproducible |
| 6 | Alignment Verification | **`paper/figures/fig2_alignment_tsne.png`** — LaBSE (`sil=0.043, R@1=0.997`) vs XLM-R ZS (`sil=0.553, R@1=0.093`) vs XLM-R + GRL (**`sil=0.490, R@1=0.117, gap 4.7×`**) |
| 7 | Main Results & Ablation | **`paper/figures/fig3_error_taxonomy.png` (a)** + Table I: XLM-R > mBERT; `EXP-07` **#1 Fake-F1 (`0.5221`)**, **#1 P@10 (`0.580`)**, **#1 `val`-cal Macro-F1 (`0.5712`, +4.19 pts over `EXP-06`)**; LaBSE+LR leads fixed `t=0.50` (`0.6041`) |
| 8 | Cultural Metaphor Study | 25 native Swahili cases: `EXP-04` collapsed to all-Fake (`Real-F1=0.00`); `EXP-06` jumped **+24.3 pts** (`0.6180`), `EXP-07` **+16.5 pts** (`0.5404`); code-switching & benign figurative traps remain hardest (`40%`) |
| 9 | Honest Limitations & Ethics | Pseudo-label noise (`28.8–42.6%`), MarianMT hallucinations (`"KAMITUGA, KIVU"`, `"Alzheimer Nebula"`), INT8 logit-margin collapse (`0.5977 → 0.2649`), non-significance at `n=5` seeds, no redistribution of FakeHealth text |
| 10 | Live Demo & Future Work | Live Streamlit CPU demo (`0 MB VRAM`, `248 ms/claim`), hybrid LaBSE + XLM-R ensemble, human-in-the-loop native Swahili validation |

## 2. Live Friday Demo Script (2 Minutes, 0 MB GPU VRAM)
1. Launch: `streamlit run app/demo.py` (uses merged CPU **FP32** default).
2. **Test 1 (Herbal cure-all trap):** Pick `[CM-01]` (*"Dawa ya kienyeji ya mizizi ya porini..."*) → flagged Misinformation at high confidence.
3. **Test 2 (Benign figurative trap):** Pick `[CM-21]` (*"Chanjo ni ngao ya mwili..."*) → correctly cleared as Reliable (or compare `FP32` vs `INT8` toggle in sidebar to demonstrate quantization sensitivity!).
4. Open **EN–SW Alignment** tab to show `fig2_alignment_tsne.png`, and **Cultural Metaphors** tab to show all 25 scored cases + error taxonomy.

## 3. Poster Layout (A1 Portrait — 3 Columns)
- **Header Banner:** Title, RQ1, Git/Docker badge, ethics icon.
- **Left Column:** Motivation + Data Card (`2,235` articles, strict zero-leakage rule) + `fig1_pipeline.png`.
- **Center Column:** `fig2_alignment_tsne.png` + Compact Table I (fixed `t=0.50` & `val`-cal Macro-F1, Fake-F1, P@10, AUC, VRAM) + CPU FP32 vs INT8 box.
- **Right Column:** `fig3_error_taxonomy.png` + 3 Swahili cultural-metaphor callouts (`CM-01`, `CM-11`, `CM-21`) + Key Takeaways & QR link to README/Docker.

## 4. Rubric Alignment Matrix (Section 6.4)
| Criterion | Pts | Project Evidence |
|---|---:|---|
| Proposal | 10 | `docs/01_proposal.md` |
| Progress demos | 15 | `PROGRESS_CHECKPOINT.md`, `docs/ADR_log.md`, live Streamlit app |
| Prototype | 25 | Modular OOP `src/cross_lingual_health/`, LoRA + PL + GRL, CPU demo, Docker, `pytest` |
| Evaluation | 15 | `EXP-01..08`, 5-fold EN CV, 5-seed matched tests, paired *t*-test + McNemar, 25 metaphors |
| Manuscript | 25 | `paper/main.tex` (`IEEEtran` two-column), verified `references.bib`, 300-DPI Figs 1–3 |
| Defense | 10 | This slide deck + poster outline + honest limitations & ethics |
