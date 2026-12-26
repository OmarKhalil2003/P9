# Project Proposal — Project 9: Cross-Lingual Transfer for Low-Resource Health Misinformation Detection

**Domain:** Societal NLP / Public Health  
**Source Language:** English (`en`) — *FakeHealth* (`HealthStory` + `HealthRelease`)  
**Target Low-Resource Language:** Swahili (`sw`)  
**Compute Target:** Local workstation / light GPU (≤2.2 GB VRAM) + CPU-only INT8 deployment

---

## 1. Problem Statement & Motivation
Automated health misinformation detection has matured rapidly in English, yet public-health moderation remains severely under-resourced in non-English communities. False claims regarding herbal cure-alls, vaccines, and folk causation circulate widely in low-resource languages such as Swahili, where expert-annotated fact-checking corpora are scarce. Manual annotation campaigns by clinicians are slow and costly. Consequently, public-health organizations need a reproducible **cross-lingual transfer pipeline** that bootstraps health misinformation detection in a new language using **only English labeled data** and **unlabeled target-language text**.

## 2. Research Objective (RQ1)
> *Build a system that detects health misinformation in a target low-resource language (Swahili) using only English labeled data and unlabeled target-language data.*

To answer this rigorously while avoiding methodological pitfalls (such as reporting only English-test F1 or leaking reviewer commentary), we decompose the task into four testable hypotheses:
1. **Cross-lingual alignment:** Do English and Swahili representations share sufficient semantic geometry (via LaBSE/t-SNE and XLM-R embeddings) to support zero-shot transfer?
2. **Baseline gap:** How well do zero-shot multilingual encoders (`mBERT`, `XLM-R`, `LaBSE + LogisticRegression`) perform on strictly held-out Swahili health claims compared to 5-fold English CV and `k`-shot target adaptation (`3`, `10`, `25` shots/class)?
3. **Iterative pseudo-labeling + adversarial debiasing:** Does class-balanced confidence-thresholded pseudo-labeling combined with a Gradient-Reversal-Layer (GRL) language discriminator improve Swahili Macro-F1 and Fake-F1 over zero-shot transfer while reducing language separation?
4. **Cultural failure modes & efficiency:** Where do transfer models fail on Swahili cultural metaphors, folk idioms, code-switching, and benign figurative language — and can the best model be quantized to CPU INT8 with zero GPU VRAM required for deployment?

## 3. Scope
| In Scope | Out of Scope |
|---|---|
| English-labeled (`FakeHealth`) → Swahili pseudo-labeling pipeline | Native-language annotation from scratch |
| XLM-RoBERTa + PEFT/LoRA fine-tuning + GRL adversarial debiasing | Multimodal misinformation (images/video) |
| Zero-shot, few-shot (3/10/25-shot), pseudo-labeled, and debiased evaluation | Real-time social-media API scraping at scale |
| Structured error analysis on ≥25 Swahili cultural-metaphor cases | Deployment as a production moderation tool |
| Low-GPU training + CPU-only INT8 quantized Streamlit demo + Docker | Multi-language scaling beyond Swahili |

## 4. Methodology & Low-GPU Architecture
1. **Leakage-Free Data Curation:** Download `FakeHealth` (`Dai et al., 2020`), join `HealthStory` and `HealthRelease` review ratings (`rating < 3 → 1` Misinformation; `rating ≥ 3 → 0` Reliable) strictly with **original article titles and lead bodies** (`≤160` words). HealthNewsReview reviewer titles, descriptions, summaries, and criteria explanations are excluded. Split disjointly by `news_id` (stratified by source × label, seed 42): **50% `en_train` / 30% `target_unlabeled` / 5% `target_val` / 15% `target_test`**.
2. **Deterministic Local Translation:** Translate target splits offline using pinned `Helsinki-NLP/opus-mt-en-sw` (MarianMT, beam=2, sentence chunked, cached locally). Record full commit SHA for reproducibility.
3. **Parameter-Efficient Fine-Tuning:** Train `xlm-roberta-base` and `bert-base-multilingual-cased` using **PEFT LoRA (`r=8, α=16, query/value`)**, FP16 AMP, gradient checkpointing, micro-batch 8 (`grad_accum=2`), and `max_length=192`, keeping peak VRAM below ~2.2 GB.
4. **Class-Balanced Pseudo-Labeling:** Run 2 iterative self-training rounds using a frozen confidence threshold `τ` selected solely on `target_val`, with class-balance capping (`1.6×`) and confidence-weighted loss (`0.7 × conf`). Oracle labels on the unlabeled pool are isolated solely for diagnostic noise-rate logging.
5. **Adversarial Language Debiasing:** Attach a `GradientReversalLayer` + MLP language discriminator (`EN=0` vs `SW=1`) trained jointly on labeled EN, pseudo-labeled SW, and unlabeled SW using a smooth DANN schedule `λ(p): 0 → λ_max`.
6. **CPU-Only Deployment:** Merge LoRA weights into the base encoder and apply PyTorch dynamic INT8 quantization (`qint8` on `nn.Linear`) for zero-VRAM live serving in Streamlit and Docker.

## 5. Evaluation Protocol & Success Criteria
- **Seeds & CV:** 5-fold Stratified CV on English (`EXP-03`); 5 matched seeds (`42, 102, 202, 302, 402`) on every Swahili transformer experiment (`EXP-02`, `EXP-04`, `EXP-05a–c`, `EXP-06`, `EXP-07`).
- **Metrics:** Macro-F1, Fake-F1 (class 1), Accuracy, ROC-AUC, **Precision@10/25/50**, Confusion Matrix, language-cluster cosine silhouette, and bitext Retrieval Recall@1/5.
- **Statistical Testing:** Two-sided paired *t*-test across seeds (95% CI) and exact/continuity-corrected McNemar test on item-level Swahili predictions.
- **Error Study:** 25 curated Swahili cultural-metaphor claims spanning 5 categories plus top confident target-test errors.
- **Ethics:** Raw FakeHealth text is gitignored and never redistributed; research prototype disclaimer displayed prominently in demo and manuscript.
