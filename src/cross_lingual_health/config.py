"""Central configuration, seeds, pinned models, and hardware helpers."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
FIGURES_DIR = PROJECT_ROOT / "paper" / "figures"

SEEDS: List[int] = [42, 102, 202, 302, 402]

# Pinned model identifiers and short commit SHAs verified on Hugging Face Hub (2026-12-25)
MODEL_REGISTRY = {
    "xlmr": {
        "name": "xlm-roberta-base",
        "verified_sha_prefix": "e73636d4",
        "target_modules": ["query", "value"],
    },
    "mbert": {
        "name": "bert-base-multilingual-cased",
        "verified_sha_prefix": "3f076fdb",
        "target_modules": ["query", "value"],
    },
    "translator": {
        "name": "Helsinki-NLP/opus-mt-en-sw",
        "verified_sha_prefix": "28780399",
    },
    "labse": {
        "name": "sentence-transformers/LaBSE",
        "verified_sha_prefix": "836121a0",
    },
}

FAKEHEALTH_ZIP_URL = "https://github.com/EnyanDai/FakeHealth/archive/refs/heads/master.zip"


def get_model_path_or_id(backbone_key: str) -> str:
    """Prefer verified local model folder under checkpoints/hf_models/<key> if complete."""
    local_dir = CHECKPOINTS_DIR / "hf_models" / backbone_key
    if (local_dir / "model.safetensors").exists() and (local_dir / "config.json").exists():
        return str(local_dir)
    return MODEL_REGISTRY[backbone_key]["name"]


@dataclass
class ModelConfig:
    backbone_key: str = "xlmr"
    max_length: int = 192
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    head_dropout: float = 0.2
    num_labels: int = 2
    use_adversarial: bool = False
    grl_hidden: int = 128
    grl_max_lambda: float = 0.15
    grl_gamma: float = 10.0

    @property
    def backbone_name(self) -> str:
        return get_model_path_or_id(self.backbone_key)

    @property
    def backbone_id(self) -> str:
        return MODEL_REGISTRY[self.backbone_key]["name"]

    @property
    def target_modules(self) -> List[str]:
        return MODEL_REGISTRY[self.backbone_key]["target_modules"]


@dataclass
class TrainingConfig:
    batch_size: int = 16
    grad_accum_steps: int = 1
    lr: float = 2e-4
    weight_decay: float = 0.01
    warmup_ratio: float = 0.10
    epochs: int = 6
    patience: int = 2
    max_grad_norm: float = 1.0
    use_amp: bool = False  # FP32 is 6.5x faster than FP16 AMP on TU116 (GTX 1660 Ti, no Tensor Cores)
    gradient_checkpointing: bool = False  # Disabled by default: bs=16 uses only ~2.2 GB VRAM
    eval_batch_size: int = 32
    seed: int = 42


@dataclass
class PseudoLabelConfig:
    threshold_grid: List[float] = field(default_factory=lambda: [0.53, 0.55, 0.57, 0.59])
    default_threshold: float = 0.55
    pseudo_loss_weight: float = 0.70
    num_iterations: int = 2
    min_per_class: int = 40
    class_balanced_cap_ratio: float = 1.6


@dataclass
class ProjectConfig:
    split_seed: int = 42
    en_train_frac: float = 0.50
    target_unlabeled_frac: float = 0.30
    target_val_frac: float = 0.05
    target_test_frac: float = 0.15
    lead_max_words: int = 160
    alignment_sample_size: int = 150
    target_lang: str = "sw"
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    pseudo: PseudoLabelConfig = field(default_factory=PseudoLabelConfig)


def set_seed(seed: int) -> None:
    """Fix all relevant RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(device_arg: str = "auto") -> torch.device:
    """Resolve runtime device supporting strict CPU-only or light GPU mode."""
    arg = device_arg.lower()
    if arg == "cpu":
        return torch.device("cpu")
    if arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unknown device argument: {device_arg}")


def reset_peak_vram(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_vram_mb(device: torch.device) -> float:
    if device.type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    return 0.0
