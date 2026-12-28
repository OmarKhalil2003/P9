"""CPU-only interactive Streamlit demo for Cross-Lingual Health Misinformation Detection."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cross_lingual_health.models.classifier import (
    CrossLingualMisinfoClassifier,
    _InferenceWrapper,
    load_cpu_int8_bundle,
    mean_pool,
)

st.set_page_config(
    page_title="Cross-Lingual Health Misinfo Detector (Swahili)",
    page_icon="🛡️",
    layout="wide",
)

EXPORT_DIR = ROOT / "checkpoints" / "best_cpu_int8"
ADAPTER_DIR = ROOT / "trained_adapter" / "EXP-06_seed202"
EXPERIMENTS_DIR = ROOT / "experiments"
FIGURES_DIR = ROOT / "paper" / "figures"
METAPHORS_PATH = ROOT / "data" / "cultural_metaphors_sw.json"


@st.cache_resource
def get_model(precision: str = "fp32"):
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    meta_path = EXPORT_DIR / "export_meta.json"
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as f:
            meta = json.load(f)
        if precision == "int8" and (EXPORT_DIR / "model_int8.pt").exists():
            mod, tok, m = load_cpu_int8_bundle(EXPORT_DIR)
            m["mode_label"] = "Dynamic INT8"
            m["size_mb_display"] = float(m.get("int8_size_mb", 0))
            return mod, tok, m
        fp32_path = EXPORT_DIR / "model_fp32.pt"
        if fp32_path.exists():
            tok = AutoTokenizer.from_pretrained(EXPORT_DIR / "tokenizer")
            local_base = ROOT / "checkpoints" / "hf_models" / "xlmr"
            base_id = str(local_base) if (local_base / "config.json").exists() else meta["backbone_name"]
            hf_cfg = AutoConfig.from_pretrained(base_id)
            enc = AutoModel.from_config(hf_cfg)
            head = torch.nn.Linear(hf_cfg.hidden_size, 2)
            mod = _InferenceWrapper(encoder=enc, misinfo_head=head)
            mod.load_state_dict(torch.load(fp32_path, map_location="cpu", weights_only=True))
            mod.eval()
            meta["mode_label"] = "Merged FP32"
            meta["size_mb_display"] = float(meta.get("fp32_size_mb", 0))
            return mod, tok, meta

    # Instant clone-and-run fallback: load bundled 1.17 MB LoRA adapter + xlm-roberta-base on CPU
    if (ADAPTER_DIR / "heads.pt").exists() and (ADAPTER_DIR / "lora_adapter").exists():
        mod = CrossLingualMisinfoClassifier.load_light_checkpoint(
            ADAPTER_DIR, device=torch.device("cpu")
        )
        mod.eval()
        tok = AutoTokenizer.from_pretrained(mod.config.backbone_name)
        meta = {
            "source_exp_id": "EXP-06_seed202",
            "backbone_name": mod.config.backbone_id,
            "max_length": mod.config.max_length,
            "mode_label": "LoRA Adapter (1.17 MB)",
            "size_mb_display": 1.17,
        }
        return mod, tok, meta

    return None, None, None


def predict_cpu(model, tokenizer, text: str, max_length: int = 192):
    t0 = time.perf_counter()
    with torch.inference_mode():
        enc = tokenizer(
            text,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = model(enc["input_ids"], enc["attention_mask"])
        logits = out["logits"] if isinstance(out, dict) else out
        probs = torch.softmax(logits, dim=-1)[0].numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return float(probs[0]), float(probs[1]), latency_ms


st.title("🛡️ Cross-Lingual Health Misinformation Detector")
st.caption(
    "Project 9 — English FakeHealth → Low-Resource Swahili | "
    "XLM-RoBERTa + LoRA + Pseudo-Labeling + GRL Adversarial Debiasing | "
    "**Runs 100% on CPU (0 MB GPU VRAM)**"
)

has_merged = (EXPORT_DIR / "export_meta.json").exists()
if has_merged:
    precision_choice = st.sidebar.radio(
        "CPU Runtime Precision",
        options=["fp32", "int8"],
        format_func=lambda x: "FP32 Merged (Recommended — Full F1)" if x == "fp32" else "Dynamic INT8 (1.5× faster, degraded F1)",
        index=0,
    )
else:
    precision_choice = "fp32"
    st.sidebar.info("Running instant-clone mode using the bundled **1.17 MB LoRA adapter** (`EXP-06_seed202`) on CPU.")

model, tokenizer, meta = get_model(precision_choice)
if meta is not None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Runtime Device", "CPU (0 MB VRAM)")
    c2.metric("Source Checkpoint", meta.get("source_exp_id", "N/A"))
    size_mb = meta.get("size_mb_display", 0)
    c3.metric("Model File Size", f"{size_mb:.2f} MB" if size_mb < 10 else f"{size_mb:.1f} MB")
    c4.metric("Loaded Mode", meta.get("mode_label", precision_choice.upper()))

tab_live, tab_results, tab_align, tab_errors = st.tabs(
    ["🔍 Live Claim Checker", "📊 Experiment Results", "🧭 EN–SW Alignment", "🧪 Cultural Metaphors"]
)

with tab_live:
    st.subheader("Test a Swahili or English Health Claim")
    metaphors = []
    if METAPHORS_PATH.exists():
        with METAPHORS_PATH.open("r", encoding="utf-8") as f:
            metaphors = json.load(f)

    presets = {"— Custom Input —": ""}
    for m in metaphors[:12]:
        tag = "Misinfo" if m["expected_label"] == 1 else "Reliable"
        presets[f"[{m['id']} | {tag}] {m['text_sw'][:65]}..."] = m["text_sw"]

    choice = st.selectbox("Quick cultural-metaphor preset:", list(presets.keys()))
    user_text = st.text_area(
        "Enter health news headline / claim (Swahili or English):",
        value=presets[choice],
        height=120,
        placeholder="e.g., Dawa ya kienyeji ya mizizi inasafisha tumbo na kutibu ugonjwa wa moyo...",
    )

    if st.button(f"Analyze Claim (CPU {precision_choice.upper()})", type="primary"):
        if model is None:
            st.error("CPU INT8 checkpoint not found at checkpoints/best_cpu_int8/. Run Stage 3 first.")
        elif not user_text.strip():
            st.warning("Please enter a health claim to analyze.")
        else:
            p_real, p_fake, lat_ms = predict_cpu(
                model, tokenizer, user_text.strip(), max_length=int(meta.get("max_length", 192))
            )
            col_a, col_b = st.columns([1.2, 1.0])
            with col_a:
                if p_fake >= 0.5:
                    st.error(f"### ⚠️ Likely Misinformation / Unreliable (Confidence: {p_fake*100:.1f}%)")
                else:
                    st.success(f"### ✅ Likely Reliable / Evidence-Consistent (Confidence: {p_real*100:.1f}%)")
                st.progress(min(max(p_fake, 0.0), 1.0), text=f"Misinformation Probability: {p_fake:.3f}")
            with col_b:
                st.metric("Misinfo Prob (Class 1)", f"{p_fake:.4f}")
                st.metric("Reliable Prob (Class 0)", f"{p_real:.4f}")
                st.metric("CPU Inference Latency", f"{lat_ms:.1f} ms")
            st.info(
                "Academic research prototype only — NOT a medical diagnostic or production moderation tool. "
                "Always verify health claims with qualified clinicians or ministries of health."
            )

with tab_results:
    st.subheader("Experiment Registry Summary")
    summary_path = EXPERIMENTS_DIR / "summary_table.csv"
    if summary_path.exists():
        st.dataframe(pd.read_csv(summary_path), use_container_width=True)
    fig3 = FIGURES_DIR / "fig3_error_taxonomy.png"
    if fig3.exists():
        st.image(str(fig3), caption="Target-test F1 comparison, error taxonomy, and confusion matrix")
    sig_path = EXPERIMENTS_DIR / "statistical_tests.json"
    if sig_path.exists():
        st.subheader("Statistical Significance Tests")
        with sig_path.open("r", encoding="utf-8") as f:
            st.json(json.load(f))

with tab_align:
    st.subheader("Cross-Lingual Representation Alignment (EN–SW)")
    fig2 = FIGURES_DIR / "fig2_alignment_tsne.png"
    if fig2.exists():
        st.image(str(fig2), caption="t-SNE alignment: LaBSE reference, XLM-R before vs after GRL debiasing")
    fig1 = FIGURES_DIR / "fig1_pipeline.png"
    if fig1.exists():
        st.image(str(fig1), caption="End-to-end low-GPU pipeline architecture")

with tab_errors:
    st.subheader("Cultural-Metaphor Stress Test (25 Swahili Cases)")
    err_path = EXPERIMENTS_DIR / "metaphor_error_analysis.json"
    if err_path.exists():
        with err_path.open("r", encoding="utf-8") as f:
            ea = json.load(f)
        st.write(f"Primary model: **{ea['primary_exp']}** | Metaphor errors: **{ea['n_primary_metaphor_errors']}/{ea['n_metaphor_cases']}**")
        rows = [
            {
                "ID": c["id"],
                "Category": c["category"],
                "Expected": "Fake" if c["expected_label"] == 1 else "Real",
                "Pred": "Fake" if c["pred_primary"] == 1 else "Real",
                "P(Fake)": c["prob_fake_primary"],
                "Correct": "✅" if c["correct_primary"] else "❌",
                "Swahili Claim": c["text_sw"],
            }
            for c in ea["detailed_metaphor_cases"]
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
