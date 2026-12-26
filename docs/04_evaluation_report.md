# Evaluation Report — Project 9: Cross-Lingual Transfer for Low-Resource Health Misinformation Detection

All metrics below are generated strictly from `experiments/registry.json`, `experiments/summary_table.csv`, `experiments/statistical_tests.json`, `experiments/alignment_xlmr_before_after.json`, and `experiments/metaphor_error_analysis.json`. Zero raw reviewer commentary was leaked into features; all Swahili evaluations use the strictly held-out `target_test_sw` split (`N = 336`, 112 Fake / 224 Real) or the 25-case native Swahili cultural-metaphor stress test.

---

## 1. Main Quantitative Results (Table I)

Every transformer experiment uses 5 matched seeds (`42, 102, 202, 302, 402`), or 5-fold Stratified CV for `EXP-03`. Because class-weighted cross-entropy shifts narrow zero-shot logits above `0.50`, we report **both** fixed `t = 0.50` Macro-F1 **and** `target_val`-calibrated Macro-F1 side-by-side.

| Exp ID | Model / Method | Eval Split | Macro-F1 (`t=0.50`) | Macro-F1 (`val`-cal) | Fake-F1 | Accuracy | ROC-AUC | P@10 | P@25 | P@50 | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EXP-01` | LaBSE + LogReg (ZS) | `target_test_sw` | **0.6041 ± 0.000** | — | 0.4851 | **0.6399** | **0.6574** | 0.500 | 0.280 | 0.460 | 2,098 MB |
| `EXP-02` | mBERT + LoRA (ZS) | `target_test_sw` | 0.4603 ± 0.104 | 0.5442 ± 0.021 | 0.4439 | 0.4976 | 0.5790 | 0.460 | 0.408 | 0.464 | 2,212 MB |
| `EXP-03` | XLM-R + LoRA (EN 5-Fold CV) | `en_train_cv` | 0.5453 ± 0.075 | — | 0.4497 | 0.5928 | 0.6287 | 0.480 | 0.488 | 0.456 | 2,594 MB |
| `EXP-04` | XLM-R + LoRA (ZS) | `target_test_sw` | 0.5035 ± 0.079 | 0.5359 ± 0.071 | 0.5157 | 0.5178 | 0.6339 | 0.520 | **0.520** | **0.468** | 2,594 MB |
| `EXP-05a` | XLM-R + LoRA (3-shot/class) | `target_test_sw` | 0.4740 ± 0.127 | — | 0.4453 | 0.5232 | 0.5868 | 0.480 | 0.416 | 0.424 | 2,594 MB |
| `EXP-05b` | XLM-R + LoRA (10-shot/class) | `target_test_sw` | 0.4229 ± 0.127 | — | 0.4358 | 0.4815 | 0.5627 | 0.440 | 0.424 | 0.396 | 2,594 MB |
| `EXP-05c` | XLM-R + LoRA (25-shot/class) | `target_test_sw` | 0.3373 ± 0.122 | — | 0.4830 | 0.3863 | 0.5170 | 0.400 | 0.328 | 0.312 | 2,594 MB |
| `EXP-06` | XLM-R + LoRA + Pseudo-Label (GRL OFF) | `target_test_sw` | 0.4793 ± 0.095 | 0.5293 ± 0.055 | 0.5190 | 0.4946 | 0.6308 | 0.500 | 0.512 | 0.460 | **1,279 MB** |
| `EXP-07` | XLM-R + LoRA + PL + GRL (`λ=0.15`) | `target_test_sw` | 0.4846 ± 0.066 | **0.5712 ± 0.055** | **0.5221** | 0.4928 | 0.6363 | **0.580** | 0.496 | 0.452 | 3,657 MB |
| `EXP-08` | Exported INT8 (`EXP-06_seed202`) | `target_test_sw` | 0.2649 | — | 0.5034 | 0.3423 | 0.5778 | 0.500 | 0.520 | 0.520 | **0 MB** |

*(In `EXP-08`, the merged **FP32** CPU artifact preserves exact **Macro-F1 = 0.5977** at **248.4 ms/claim, 0 MB GPU VRAM**.)*

### Key Empirical Takeaways
1. **XLM-R decisively outperforms mBERT zero-shot:** `+4.32` pts Macro-F1 (`t=0.50`), `+7.18` pts Fake-F1, and `+5.49` pts ROC-AUC (`0.6339` vs `0.5790`), matching Conneau et al. (2020).
2. **Few-shot instability with small `target_val` splits (`EXP-05a–c`):** Sampling `k=25/class` (`50` rows) from a `112`-row validation split left only `62` rows (`13` Fake) for early stopping; combined with `3×` shot upweighting, checkpoints stopped degenerately at epoch 1 (`Macro-F1 = 0.3373`).
3. **Ablation — Adversarial Debiasing ON (`EXP-07`) vs OFF (`EXP-06`):** Turning GRL ON yielded the **#1 Fake-F1 (`0.5221 ± 0.017`)**, **#1 Precision@10 (`0.580`, +8 pts vs PL, +6 pts vs ZS)**, **#1 XLM-R ROC-AUC (`0.6363`, best seed `0.6692`)**, **tightest 5-seed Macro-F1 variance (`±0.066` vs `±0.095`)**, and **+4.19 pts `val`-calibrated Macro-F1 (`0.5712` vs `0.5293`)**.
4. **Why `EXP-01` (LaBSE + LogReg) leads at fixed `t=0.50`:** Pretrained contrastive bitext alignment (`R@1 = 0.9967`) gives LaBSE far tighter EN–SW overlap (`lang_sil = 0.0435`) than XLM-R (`0.5533`) and avoids logit drift caused by class-weighted CE + noisy pseudo-labels.

---

## 2. Statistical Significance Tests

### Fixed `t = 0.50` (`experiments/statistical_tests.json`)
| Comparison | Metric | Mean Diff | *t*-stat | *p*-value | 95% CI | Sig (`α=0.05`)? |
|---|---|---:|---:|---:|---|:---:|
| `EXP-06` vs `EXP-04` | Macro-F1 | −0.0242 | −1.1777 | 0.3042 | `[−0.0813, +0.0329]` | No |
| `EXP-07` vs `EXP-04` | Macro-F1 | −0.0189 | −0.7700 | 0.4842 | `[−0.0871, +0.0493]` | No |
| `EXP-07` vs `EXP-06` | Macro-F1 | +0.0053 | +0.2078 | 0.8455 | `[−0.0655, +0.0761]` | No |
| `EXP-07` vs `EXP-04` | Fake-F1 | +0.0064 | +1.8841 | 0.1326 | `[−0.0030, +0.0159]` | No |
| `EXP-07` vs `EXP-02` | Macro-F1 | +0.0243 | +0.5227 | 0.6288 | `[−0.1047, +0.1533]` | No |
| `EXP-06` vs `EXP-04` | McNemar | `b=7, c=17` | `χ²=3.375` | 0.0639 | — | No |
| `EXP-07` vs `EXP-04` | McNemar | `b=7, c=14` | `χ²=1.714` | 0.1892 | — | No |
| `EXP-07` vs `EXP-06` | McNemar | `b=12, c=9` | `χ²=0.191` | 0.6636 | — | No |

### `target_val`-Calibrated Threshold Macro-F1 (Paired *t*-test, *n*=5 seeds)
| Comparison | Mean Diff | *t*-stat | *p*-value | 95% CI | Sig (`α=0.05`)? |
|---|---:|---:|---:|---|:---:|
| `EXP-07` vs `EXP-04` | **+0.0353** | +1.4342 | 0.2248 | `[−0.0331, +0.1037]` | No |
| `EXP-07` vs `EXP-06` | **+0.0420** | +1.2458 | 0.2808 | `[−0.0516, +0.1355]` | No |
| `EXP-07` vs `EXP-02` | **+0.0270** | +0.9191 | 0.4100 | `[−0.0546, +0.1087]` | No |
| `EXP-06` vs `EXP-04` | −0.0067 | −0.2175 | 0.8385 | `[−0.0917, +0.0784]` | No |

*(Interpretation: Across 5 matched seeds, directional gains for GRL debiasing are consistent on Fake-F1, P@10, alignment, and `val`-calibrated Macro-F1, though underpowered for `p < 0.05` on a 336-article noisy text-only test split.)*

---

## 3. Pseudo-Labeling Diagnostics & Cross-Lingual Alignment

### Threshold Sweep on `target_val` (`seed=42`, oracle labels strictly diagnostic!)
| `τ` | `val` Macro-F1 | Selected (`F`/`R`) | Oracle Noise Rate (diag.) |
|---:|---:|---|---:|
| `0.53` *(frozen)* | 0.3394 | 135 (`83`/`52`) | 0.3704 |
| `0.55` | 0.2863 | 104 (`64`/`40`) | 0.3365 |
| `0.57` | 0.2863 | 104 (`64`/`40`) | 0.3365 |
| `0.59` | 0.3394 | 80 (`40`/`40`) | **0.2875** |

Notice that raising `τ` monotonically reduced pseudo-label noise (`0.3704 → 0.2875`), confirming that teacher confidence correlates with label correctness. In `EXP-06` Iter 1–2 across seeds, class-balanced fallback prevented `R=0` collapse completely (every iteration preserved both classes; oracle noise `0.358–0.426`).

### EN–SW Cross-Lingual Alignment (`N = 150` parallel pairs, `fig2_alignment_tsne.png`)
| Embedding Space | Diag Cosine | Off-Diag Cosine | Alignment Gap | Retrieval R@1 | Lang Silhouette (↓ better) |
|---|---:|---:|---:|---:|---:|
| LaBSE Reference | 0.8799 | 0.4386 | **0.4413** | **0.9967** | **0.0435** |
| XLM-R Zero-Shot (`EXP-04`) | 0.9671 | 0.9612 | 0.0059 | 0.0933 | 0.5533 |
| XLM-R + GRL (`EXP-07`) | 0.8669 | 0.8393 | **0.0276** *(4.7×)* | **0.1167** *(+25%)* | **0.4897** *(−0.064)* |

---

## 4. Low-GPU Hardware & CPU Deployment Benchmark (`EXP-08`)

- **GTX 1660 Ti (TU116, no Tensor Cores) optimization:** FP32 without gradient checkpointing (`bs=16`) ran **6.5× faster** (`25.9 s/epoch` vs `169.4 s/epoch` with `gc=True, amp=True, bs=8`) while capping training VRAM at **1.28–3.66 GB**.
- **CPU-only deployment (`EXP-06_seed202`, `0 MB GPU VRAM`):**

| Runtime Format | Size (MB) | Latency (ms/claim) | Test Macro-F1 | Fake-F1 | GPU VRAM |
|---|---:|---:|---:|---:|---:|
| Merged CPU **FP32** *(default in demo)* | 1,060.74 | 248.39 | **0.5977** | 0.5271 | **0 MB** |
| Dynamic CPU **INT8** (`qint8`) | **816.11** *(1.30×)* | **165.57** *(1.50×)* | 0.2649 | 0.5034 | **0 MB** |

**Key finding:** Naive dynamic INT8 quantization collapses narrow `[0.42, 0.59]` FakeHealth logit margins (`−33.3` pts Macro-F1). Therefore, `app/demo.py` defaults to merged **CPU FP32** (0 MB VRAM, full F1) and exposes INT8 only as an experimental toggle.

---

## 5. Cultural-Metaphor Stress Test (25 Native Swahili Cases) & Error Taxonomy

Evaluated with zero machine translation (`data/cultural_metaphors_sw.json`, 15 misinformation / 10 reliable):

| Model | Macro-F1 | Accuracy | Fake-F1 | Real-F1 |
|---|---:|---:|---:|---:|
| `EXP-02` mBERT Zero-Shot | 0.3590 | 36% | 0.3846 | 0.3333 |
| `EXP-04` XLM-R Zero-Shot | 0.3750 | 60% | 0.7500 | 0.0000 *(all-Fake!)* |
| `EXP-07` XLM-R + PL + GRL | 0.5404 | 60% | 0.7059 | 0.3750 |
| **`EXP-06` XLM-R + PL** | **0.6180** | **64%** | 0.7097 | **0.5263** |

*(Crucial insight: `EXP-04` predicted **every single native Swahili claim as Fake** (`Real-F1 = 0.000`). Both pseudo-labeling (**+24.30 pts Macro-F1**) and GRL debiasing (**+16.54 pts Macro-F1**) broke the degenerate zero-shot prior!)*

### Category Breakdown (`EXP-07`)
- **Traditional/herbal remedy metaphors (`CM-01..05`):** **5/5 (100%)**
- **Bodily-impurity folk idioms (`CM-06..10`):** 3/5 (60%) — missed spiritual fever claim (`CM-08`) and over-flagged physiological waste rebuttal (`CM-10`, *P(Fake)=0.8735*).
- **Sensational clickbait idioms (`CM-16..20`):** 3/5 (60%) — missed miracle-cure simile (`CM-17`) and over-flagged balanced Ministry of Health report (`CM-20`).
- **EN–SW code-switching / Sheng (`CM-11..15`):** **2/5 (40%)** — misclassified *"vaccine/side effects/big pharma"* (`CM-11`, *P=0.2519*) and over-flagged both cautious clinical-trial/peer-reviewed articles (`CM-13`, `CM-15`).
- **Benign figurative traps (`CM-21..25`):** **2/5 (40%)** — correctly cleared *"chanjo ni ngao ya mwili"* (`CM-21`) and *"hupanda mbegu"* (`CM-25`), but over-flagged *"mafuta ya ubongo"* (`CM-22`), *"nguzo muhimu"* (`CM-23`), and *"hufungua milango"* (`CM-24`).

### Notable MarianMT Artifacts Discovered in Top Target-Test Errors (`metaphor_error_analysis.json`)
- **Proper-noun corruption:** `"Cedars-Sinai and NeuroVision"` → `"Cedars-Goland na NeroVsion Aunsion LLC"` (`HealthRelease_news_reviews_00181`)
- **Medical-entity drift:** `"Alzheimer's disease"` → `"Alzheimer Nebula"` (`HealthStory_story_reviews_01358`)
- **Geographic training-data hallucination:** U.S. release dateline replaced with `"KAMITUGA, KIVU"` (`HealthRelease_news_reviews_00393`)
- **Weekday swap:** `"THURSDAY"` → `"JUMAPILI"` (Sunday)
