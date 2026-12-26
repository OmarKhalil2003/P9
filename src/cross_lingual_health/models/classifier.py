"""LoRA-enabled multilingual transformer classifier with optional GRL debiasing."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModel

from cross_lingual_health.config import ModelConfig
from cross_lingual_health.models.grl import GradientReversalLayer, LanguageDiscriminator


def mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Attention-mask-aware mean pooling over sequence tokens."""
    mask = attention_mask.unsqueeze(-1).type_as(last_hidden_state)
    summed = (last_hidden_state * mask).sum(dim=1)
    denom = mask.sum(dim=1).clamp(min=1e-6)
    return summed / denom


class CrossLingualMisinfoClassifier(nn.Module):
    """Parameter-efficient XLM-R / mBERT classifier with optional language GRL."""

    def __init__(
        self,
        config: ModelConfig,
        gradient_checkpointing: bool = True,
        pretrained_encoder: Optional[nn.Module] = None,
        skip_lora: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.use_adversarial = config.use_adversarial

        if pretrained_encoder is not None:
            self.encoder = pretrained_encoder
            hidden_size = self.encoder.config.hidden_size
        else:
            hf_cfg = AutoConfig.from_pretrained(config.backbone_name)
            base_encoder = AutoModel.from_pretrained(config.backbone_name, config=hf_cfg)
            hidden_size = hf_cfg.hidden_size

            if not skip_lora:
                lora_cfg = LoraConfig(
                    r=config.lora_r,
                    lora_alpha=config.lora_alpha,
                    lora_dropout=config.lora_dropout,
                    target_modules=config.target_modules,
                    bias="none",
                )
                self.encoder = get_peft_model(base_encoder, lora_cfg)
                if gradient_checkpointing:
                    if hasattr(self.encoder, "enable_input_require_grads"):
                        self.encoder.enable_input_require_grads()
                    if hasattr(self.encoder, "gradient_checkpointing_enable"):
                        self.encoder.gradient_checkpointing_enable()
            else:
                self.encoder = base_encoder

        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(config.head_dropout)
        self.misinfo_head = nn.Linear(hidden_size, config.num_labels)

        if self.use_adversarial:
            self.grl = GradientReversalLayer(lambd=0.0)
            self.lang_discriminator = LanguageDiscriminator(
                input_dim=hidden_size,
                hidden_dim=config.grl_hidden,
                dropout=config.head_dropout,
            )
        else:
            self.grl = None
            self.lang_discriminator = None

    def set_grl_lambda(self, lambd: float) -> None:
        if self.grl is not None:
            self.grl.set_lambda(lambd)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        return_embeddings: bool = False,
        return_lang_logits: bool = False,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool(outputs.last_hidden_state, attention_mask)
        dropped = self.dropout(pooled)
        logits = self.misinfo_head(dropped)

        out: Dict[str, torch.Tensor] = {"logits": logits}
        if return_embeddings:
            out["embeddings"] = pooled
        if return_lang_logits and self.use_adversarial and self.grl is not None and self.lang_discriminator is not None:
            rev = self.grl(pooled)
            out["lang_logits"] = self.lang_discriminator(rev)
        return out

    def parameter_counts(self) -> Dict[str, float]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        pct = 100.0 * trainable / max(total, 1)
        return {
            "total_params": int(total),
            "trainable_params": int(trainable),
            "trainable_pct": round(pct, 4),
        }

    def save_light_checkpoint(self, save_dir: Path) -> None:
        """Save only LoRA adapter weights + task/discriminator heads (few MB!)."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(self.encoder, "save_pretrained"):
            self.encoder.save_pretrained(save_dir / "lora_adapter")
        heads = {
            "misinfo_head": self.misinfo_head.state_dict(),
            "config": self.config.__dict__,
        }
        if self.lang_discriminator is not None:
            heads["lang_discriminator"] = self.lang_discriminator.state_dict()
        torch.save(heads, save_dir / "heads.pt")

    @classmethod
    def load_light_checkpoint(
        cls,
        load_dir: Path,
        device: torch.device,
        gradient_checkpointing: bool = False,
    ) -> "CrossLingualMisinfoClassifier":
        """Reload model from lightweight LoRA adapter + head weights."""
        from peft import PeftModel

        load_dir = Path(load_dir)
        heads = torch.load(load_dir / "heads.pt", map_location="cpu", weights_only=False)
        cfg = ModelConfig(**heads["config"])
        hf_cfg = AutoConfig.from_pretrained(cfg.backbone_name)
        base_encoder = AutoModel.from_pretrained(cfg.backbone_name, config=hf_cfg)
        peft_encoder = PeftModel.from_pretrained(base_encoder, load_dir / "lora_adapter")

        model = cls(
            config=cfg,
            gradient_checkpointing=gradient_checkpointing,
            pretrained_encoder=peft_encoder,
            skip_lora=True,
        )
        model.misinfo_head.load_state_dict(heads["misinfo_head"])
        if model.lang_discriminator is not None and "lang_discriminator" in heads:
            model.lang_discriminator.load_state_dict(heads["lang_discriminator"])
        return model.to(device)

    def build_merged_cpu_fp32(self) -> nn.Module:
        """Merge LoRA weights into base encoder and return a clean CPU FP32 inference module."""
        import copy

        if hasattr(self.encoder, "merge_and_unload"):
            # Deep copy on CPU to avoid mutating the training instance
            encoder_cpu = copy.deepcopy(self.encoder).cpu().float()
            merged_encoder = encoder_cpu.merge_and_unload()
        else:
            merged_encoder = copy.deepcopy(self.encoder).cpu().float()

        cpu_model = _InferenceWrapper(
            encoder=merged_encoder,
            misinfo_head=copy.deepcopy(self.misinfo_head).cpu().float(),
        )
        cpu_model.eval()
        return cpu_model


class _InferenceWrapper(nn.Module):
    """Minimal inference-only module ideal for dynamic INT8 CPU quantization."""

    def __init__(self, encoder: nn.Module, misinfo_head: nn.Linear) -> None:
        super().__init__()
        self.encoder = encoder
        self.misinfo_head = misinfo_head

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = mean_pool(out.last_hidden_state, attention_mask)
        return self.misinfo_head(pooled)


def export_cpu_int8_bundle(
    checkpoint_dir: Path,
    export_dir: Path,
    tokenizer_name: Optional[str] = None,
    metadata: Optional[Dict] = None,
) -> Dict:
    """Merge LoRA checkpoint and export dynamic INT8 quantized CPU-only artifact."""
    from transformers import AutoTokenizer

    export_dir = Path(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)

    cpu = torch.device("cpu")
    model = CrossLingualMisinfoClassifier.load_light_checkpoint(checkpoint_dir, device=cpu)
    fp32_model = model.build_merged_cpu_fp32()

    fp32_path = export_dir / "model_fp32.pt"
    torch.save(fp32_model.state_dict(), fp32_path)
    fp32_size_mb = fp32_path.stat().st_size / (1024 ** 2)

    # Dynamic INT8 quantization strictly on CPU nn.Linear layers (0 GB GPU required!)
    int8_model = torch.ao.quantization.quantize_dynamic(
        fp32_model, {nn.Linear}, dtype=torch.qint8
    )
    int8_model.eval()

    int8_path = export_dir / "model_int8.pt"
    # Save entire quantized module for straightforward loading across PyTorch versions
    torch.save(int8_model, int8_path)
    int8_size_mb = int8_path.stat().st_size / (1024 ** 2)

    tok_name = tokenizer_name or model.config.backbone_name
    tok = AutoTokenizer.from_pretrained(tok_name)
    tok.save_pretrained(export_dir / "tokenizer")

    meta = {
        "backbone_name": model.config.backbone_id,
        "max_length": model.config.max_length,
        "use_adversarial": model.config.use_adversarial,
        "quantization": "torch.ao.quantization.quantize_dynamic(nn.Linear, qint8)",
        "fp32_size_mb": round(fp32_size_mb, 2),
        "int8_size_mb": round(int8_size_mb, 2),
        "compression_ratio": round(fp32_size_mb / max(int8_size_mb, 1e-6), 2),
        "device_required": "cpu (0 MB GPU VRAM)",
    }
    if metadata:
        meta.update(metadata)
    with (export_dir / "export_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def load_cpu_int8_bundle(export_dir: Path) -> Tuple[nn.Module, object, Dict]:
    """Load quantized CPU-only inference model, tokenizer, and metadata."""
    from transformers import AutoTokenizer

    export_dir = Path(export_dir)
    with (export_dir / "export_meta.json").open("r", encoding="utf-8") as f:
        meta = json.load(f)
    tok = AutoTokenizer.from_pretrained(export_dir / "tokenizer")
    # Required for unpickling quantized _InferenceWrapper
    int8_model = torch.load(export_dir / "model_int8.pt", map_location="cpu", weights_only=False)
    int8_model.eval()
    return int8_model, tok, meta
