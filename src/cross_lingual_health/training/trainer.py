"""Low-VRAM training pipelines: supervised LoRA, few-shot, pseudo-labeling, and GRL debiasing."""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

from cross_lingual_health.config import (
    ModelConfig,
    PseudoLabelConfig,
    TrainingConfig,
    get_peak_vram_mb,
    reset_peak_vram,
    set_seed,
)
from cross_lingual_health.evaluation.metrics import compute_metrics, tune_binary_threshold
from cross_lingual_health.models.classifier import CrossLingualMisinfoClassifier
from cross_lingual_health.models.grl import grl_lambda_schedule


class TextClassificationDataset(Dataset):
    """Lightweight pre-tokenized dataset for fast low-memory training/eval."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer,
        max_length: int = 192,
        labels: Optional[Sequence[int]] = None,
        sample_weights: Optional[Sequence[float]] = None,
        lang_ids: Optional[Sequence[int]] = None,
        has_task_label: Optional[Sequence[int]] = None,
    ) -> None:
        self.enc = tokenizer(
            list(texts),
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        n = len(texts)
        self.labels = (
            torch.tensor(list(labels), dtype=torch.long)
            if labels is not None
            else torch.zeros(n, dtype=torch.long)
        )
        self.weights = (
            torch.tensor(list(sample_weights), dtype=torch.float32)
            if sample_weights is not None
            else torch.ones(n, dtype=torch.float32)
        )
        self.lang_ids = (
            torch.tensor(list(lang_ids), dtype=torch.long)
            if lang_ids is not None
            else torch.zeros(n, dtype=torch.long)
        )
        self.has_task_label = (
            torch.tensor(list(has_task_label), dtype=torch.float32)
            if has_task_label is not None
            else torch.ones(n, dtype=torch.float32)
        )

    def __len__(self) -> int:
        return int(self.enc["input_ids"].size(0))

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.enc["input_ids"][idx],
            "attention_mask": self.enc["attention_mask"][idx],
            "labels": self.labels[idx],
            "weights": self.weights[idx],
            "lang_ids": self.lang_ids[idx],
            "has_task_label": self.has_task_label[idx],
        }


def compute_class_weights(labels: Sequence[int], device: torch.device) -> torch.Tensor:
    """Inverse-frequency class weights normalized to mean 1.0."""
    arr = np.asarray(labels, dtype=int)
    counts = np.bincount(arr, minlength=2).astype(float)
    counts = np.maximum(counts, 1.0)
    weights = counts.sum() / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


class CrossLingualTrainer:
    """Low-GPU trainer for LoRA XLM-R/mBERT with optional GRL adversarial debiasing."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainingConfig,
        device: torch.device,
    ) -> None:
        self.model_cfg = model_cfg
        self.train_cfg = train_cfg
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg.backbone_name)

    def make_loader(
        self,
        texts: Sequence[str],
        labels: Optional[Sequence[int]] = None,
        sample_weights: Optional[Sequence[float]] = None,
        lang_ids: Optional[Sequence[int]] = None,
        has_task_label: Optional[Sequence[int]] = None,
        batch_size: Optional[int] = None,
        shuffle: bool = False,
    ) -> DataLoader:
        ds = TextClassificationDataset(
            texts=texts,
            tokenizer=self.tokenizer,
            max_length=self.model_cfg.max_length,
            labels=labels,
            sample_weights=sample_weights,
            lang_ids=lang_ids,
            has_task_label=has_task_label,
        )
        return DataLoader(
            ds,
            batch_size=batch_size or self.train_cfg.batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=(self.device.type == "cuda"),
        )

    @torch.inference_mode()
    def predict(
        self,
        model: CrossLingualMisinfoClassifier,
        texts: Sequence[str],
        return_embeddings: bool = False,
        batch_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        model.eval()
        loader = self.make_loader(
            texts=texts,
            batch_size=batch_size or self.train_cfg.eval_batch_size,
            shuffle=False,
        )
        probs_all: List[np.ndarray] = []
        embs_all: List[np.ndarray] = []
        use_amp = self.train_cfg.use_amp and self.device.type == "cuda"

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attn_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    return_embeddings=return_embeddings,
                )
            p = F.softmax(out["logits"].float(), dim=-1)[:, 1].cpu().numpy()
            probs_all.append(p)
            if return_embeddings:
                embs_all.append(out["embeddings"].float().cpu().numpy())

        probs = np.concatenate(probs_all, axis=0)
        embs = np.concatenate(embs_all, axis=0) if return_embeddings else None
        return probs, embs

    def train_supervised(
        self,
        train_texts: Sequence[str],
        train_labels: Sequence[int],
        val_texts: Sequence[str],
        val_labels: Sequence[int],
        seed: int = 42,
        train_weights: Optional[Sequence[float]] = None,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
        save_dir: Optional[Path] = None,
        init_model: Optional[CrossLingualMisinfoClassifier] = None,
    ) -> Tuple[CrossLingualMisinfoClassifier, Dict]:
        """Fine-tune LoRA classifier with class-weighted CE, FP16 AMP, and grad accum."""
        set_seed(seed)
        reset_peak_vram(self.device)
        t0 = time.time()

        cfg_epochs = epochs if epochs is not None else self.train_cfg.epochs
        cfg_lr = lr if lr is not None else self.train_cfg.lr
        use_amp = self.train_cfg.use_amp and self.device.type == "cuda"

        if init_model is not None:
            model = init_model.to(self.device)
        else:
            model = CrossLingualMisinfoClassifier(
                config=self.model_cfg,
                gradient_checkpointing=self.train_cfg.gradient_checkpointing and (self.device.type == "cuda"),
            ).to(self.device)

        param_counts = model.parameter_counts()
        train_loader = self.make_loader(
            texts=train_texts,
            labels=train_labels,
            sample_weights=train_weights,
            shuffle=True,
        )
        cls_weights = compute_class_weights(train_labels, self.device)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg_lr,
            weight_decay=self.train_cfg.weight_decay,
        )
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.train_cfg.grad_accum_steps))
        total_steps = steps_per_epoch * cfg_epochs
        warmup_steps = max(1, int(total_steps * self.train_cfg.warmup_ratio))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_f1 = -1.0
        best_state = None
        patience_left = self.train_cfg.patience
        history: List[Dict] = []

        for epoch in range(1, cfg_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            running_loss = 0.0
            n_batches = 0

            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attn_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                weights = batch["weights"].to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(input_ids=input_ids, attention_mask=attn_mask)
                    per_sample = F.cross_entropy(
                        out["logits"], labels, weight=cls_weights, reduction="none"
                    )
                    loss = (per_sample * weights).mean() / self.train_cfg.grad_accum_steps

                scaler.scale(loss).backward()
                running_loss += float(loss.item() * self.train_cfg.grad_accum_steps)
                n_batches += 1

                if step % self.train_cfg.grad_accum_steps == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.train_cfg.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()

            val_probs, _ = self.predict(model, val_texts)
            val_f1 = float(
                f1_score(val_labels, (val_probs >= 0.5).astype(int), average="macro", zero_division=0)
            )
            avg_loss = running_loss / max(n_batches, 1)
            history.append(
                {
                    "epoch": epoch,
                    "train_loss": round(avg_loss, 4),
                    "val_macro_f1": round(val_f1, 4),
                }
            )
            if val_f1 > best_val_f1 + 1e-4:
                best_val_f1 = val_f1
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if "lora_" in k or "misinfo_head" in k or "lang_discriminator" in k
                }
                patience_left = self.train_cfg.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)

        if save_dir is not None:
            model.save_light_checkpoint(save_dir)

        info = {
            "seed": seed,
            "best_val_macro_f1": round(best_val_f1, 4),
            "epochs_run": len(history),
            "history": history,
            "params": param_counts,
            "peak_vram_mb": get_peak_vram_mb(self.device),
            "duration_sec": round(time.time() - t0, 2),
        }
        return model, info

    def train_adversarial_joint(
        self,
        en_texts: Sequence[str],
        en_labels: Sequence[int],
        sw_pseudo_texts: Sequence[str],
        sw_pseudo_labels: Sequence[int],
        sw_pseudo_weights: Sequence[float],
        sw_unlabeled_texts: Sequence[str],
        val_texts: Sequence[str],
        val_labels: Sequence[int],
        seed: int = 42,
        grl_max_lambda: float = 0.15,
        grl_gamma: float = 10.0,
        lang_loss_weight: float = 0.30,
        epochs: Optional[int] = None,
        lr: Optional[float] = None,
        save_dir: Optional[Path] = None,
        init_teacher_dir: Optional[Path] = None,
    ) -> Tuple[CrossLingualMisinfoClassifier, Dict]:
        """Joint training on EN labeled + SW pseudo-labeled + SW unlabeled via GRL discriminator."""
        set_seed(seed)
        reset_peak_vram(self.device)
        t0 = time.time()

        adv_cfg = copy.deepcopy(self.model_cfg)
        adv_cfg.use_adversarial = True
        adv_cfg.grl_max_lambda = grl_max_lambda
        adv_cfg.grl_gamma = grl_gamma

        cfg_epochs = epochs if epochs is not None else self.train_cfg.epochs
        cfg_lr = lr if lr is not None else self.train_cfg.lr
        use_amp = self.train_cfg.use_amp and self.device.type == "cuda"

        if init_teacher_dir is not None:
            from peft import PeftModel
            from transformers import AutoConfig, AutoModel

            t_dir = Path(init_teacher_dir)
            heads = torch.load(t_dir / "heads.pt", map_location="cpu", weights_only=False)
            hf_cfg = AutoConfig.from_pretrained(adv_cfg.backbone_name)
            base_encoder = AutoModel.from_pretrained(adv_cfg.backbone_name, config=hf_cfg)
            peft_encoder = PeftModel.from_pretrained(
                base_encoder, t_dir / "lora_adapter", is_trainable=True
            )
            if self.train_cfg.gradient_checkpointing and (self.device.type == "cuda"):
                if hasattr(peft_encoder, "enable_input_require_grads"):
                    peft_encoder.enable_input_require_grads()
                if hasattr(peft_encoder, "gradient_checkpointing_enable"):
                    peft_encoder.gradient_checkpointing_enable()
            model = CrossLingualMisinfoClassifier(
                config=adv_cfg,
                gradient_checkpointing=self.train_cfg.gradient_checkpointing and (self.device.type == "cuda"),
                pretrained_encoder=peft_encoder,
                skip_lora=True,
            ).to(self.device)
            model.misinfo_head.load_state_dict(heads["misinfo_head"])
        else:
            model = CrossLingualMisinfoClassifier(
                config=adv_cfg,
                gradient_checkpointing=self.train_cfg.gradient_checkpointing and (self.device.type == "cuda"),
            ).to(self.device)
        param_counts = model.parameter_counts()

        # Combined pool: EN labeled (task=1, lang=0) + SW pseudo-labeled (task=1, lang=1) + SW unlabeled (task=0, lang=1)
        all_texts = list(en_texts) + list(sw_pseudo_texts) + list(sw_unlabeled_texts)
        all_labels = list(en_labels) + list(sw_pseudo_labels) + [0] * len(sw_unlabeled_texts)
        all_weights = (
            [1.0] * len(en_texts)
            + list(sw_pseudo_weights)
            + [0.0] * len(sw_unlabeled_texts)
        )
        all_lang = [0] * len(en_texts) + [1] * (len(sw_pseudo_texts) + len(sw_unlabeled_texts))
        all_has_task = (
            [1.0] * len(en_texts)
            + [1.0] * len(sw_pseudo_texts)
            + [0.0] * len(sw_unlabeled_texts)
        )

        train_loader = self.make_loader(
            texts=all_texts,
            labels=all_labels,
            sample_weights=all_weights,
            lang_ids=all_lang,
            has_task_label=all_has_task,
            shuffle=True,
        )
        cls_weights = compute_class_weights(en_labels, self.device)
        lang_counts = np.bincount(np.asarray(all_lang, dtype=int), minlength=2).astype(float)
        lang_w = torch.tensor(
            lang_counts.sum() / (2.0 * np.maximum(lang_counts, 1.0)),
            dtype=torch.float32,
            device=self.device,
        )

        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad],
            lr=cfg_lr,
            weight_decay=self.train_cfg.weight_decay,
        )
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.train_cfg.grad_accum_steps))
        total_steps = steps_per_epoch * cfg_epochs
        warmup_steps = max(1, int(total_steps * self.train_cfg.warmup_ratio))
        scheduler = get_cosine_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        best_val_f1 = -1.0
        best_state = None
        best_lang_acc = None
        patience_left = self.train_cfg.patience
        history: List[Dict] = []
        global_step = 0

        for epoch in range(1, cfg_epochs + 1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            task_loss_sum = 0.0
            lang_loss_sum = 0.0
            lang_correct = 0
            lang_total = 0
            n_batches = 0

            for step, batch in enumerate(train_loader, start=1):
                progress = global_step / max(total_steps, 1)
                cur_lambda = grl_lambda_schedule(
                    progress, max_lambda=grl_max_lambda, gamma=grl_gamma
                )
                model.set_grl_lambda(cur_lambda)

                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attn_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)
                weights = batch["weights"].to(self.device, non_blocking=True)
                lang_ids = batch["lang_ids"].to(self.device, non_blocking=True)
                has_task = batch["has_task_label"].to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    out = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        return_lang_logits=True,
                    )
                    # Task loss on labeled EN + pseudo-labeled SW only
                    eff_w = weights * has_task
                    if float(eff_w.sum().item()) > 1e-6:
                        per_sample_task = F.cross_entropy(
                            out["logits"], labels, weight=cls_weights, reduction="none"
                        )
                        task_loss = (per_sample_task * eff_w).sum() / eff_w.sum().clamp(min=1e-6)
                    else:
                        task_loss = out["logits"].sum() * 0.0

                    # Adversarial language discriminator loss on ALL samples
                    lang_loss = F.cross_entropy(out["lang_logits"], lang_ids, weight=lang_w)
                    total_loss = (
                        task_loss + lang_loss_weight * lang_loss
                    ) / self.train_cfg.grad_accum_steps

                scaler.scale(total_loss).backward()
                task_loss_sum += float(task_loss.item())
                lang_loss_sum += float(lang_loss.item())
                preds_lang = out["lang_logits"].detach().argmax(dim=-1)
                lang_correct += int((preds_lang == lang_ids).sum().item())
                lang_total += int(lang_ids.size(0))
                n_batches += 1

                if step % self.train_cfg.grad_accum_steps == 0 or step == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), self.train_cfg.max_grad_norm
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    scheduler.step()
                    global_step += 1

            lang_acc = lang_correct / max(lang_total, 1)
            val_probs, _ = self.predict(model, val_texts)
            val_f1 = float(
                f1_score(val_labels, (val_probs >= 0.5).astype(int), average="macro", zero_division=0)
            )
            history.append(
                {
                    "epoch": epoch,
                    "task_loss": round(task_loss_sum / max(n_batches, 1), 4),
                    "lang_loss": round(lang_loss_sum / max(n_batches, 1), 4),
                    "lang_disc_acc": round(lang_acc, 4),
                    "grl_lambda": round(cur_lambda, 4),
                    "val_macro_f1": round(val_f1, 4),
                }
            )
            if val_f1 > best_val_f1 + 1e-4:
                best_val_f1 = val_f1
                best_lang_acc = lang_acc
                best_state = {
                    k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()
                    if "lora_" in k or "misinfo_head" in k or "lang_discriminator" in k
                }
                patience_left = self.train_cfg.patience
            else:
                patience_left -= 1
                if patience_left <= 0:
                    break

        if best_state is not None:
            model.load_state_dict(best_state, strict=False)

        if save_dir is not None:
            model.save_light_checkpoint(save_dir)

        info = {
            "seed": seed,
            "grl_max_lambda": grl_max_lambda,
            "best_val_macro_f1": round(best_val_f1, 4),
            "best_lang_disc_acc": round(best_lang_acc, 4) if best_lang_acc is not None else None,
            "epochs_run": len(history),
            "history": history,
            "params": param_counts,
            "peak_vram_mb": get_peak_vram_mb(self.device),
            "duration_sec": round(time.time() - t0, 2),
        }
        return model, info


def select_class_balanced_pseudo_labels(
    texts: Sequence[str],
    probs_pos: np.ndarray,
    threshold: float,
    pseudo_weight: float = 0.70,
    min_per_class: int = 40,
    cap_ratio: float = 1.6,
    oracle_labels: Optional[Sequence[int]] = None,
) -> Tuple[List[str], List[int], List[float], Dict]:
    """Select confident pseudo-labels with class-balance protection against collapse.

    Note: `oracle_labels` is strictly for post-hoc noise-rate logging and NEVER
    influences which samples are selected or what labels/weights they receive.
    """
    n = len(texts)
    pos_conf = probs_pos
    neg_conf = 1.0 - probs_pos

    pos_idx = np.where(pos_conf >= threshold)[0]
    neg_idx = np.where(neg_conf >= threshold)[0]

    # Sort each class pool by descending confidence
    pos_idx = pos_idx[np.argsort(-pos_conf[pos_idx])]
    neg_idx = neg_idx[np.argsort(-neg_conf[neg_idx])]

    # Rank-based fallback if a strict threshold or shifted logits starve either class
    # (never enforces a hard >= 0.50 cutoff that could leave 0 items in one class)
    if len(pos_idx) < min_per_class:
        k_pos = min(min_per_class, max(1, n // 4))
        pos_idx = np.argsort(-pos_conf)[:k_pos]
    if len(neg_idx) < min_per_class:
        k_neg = min(min_per_class, max(1, n // 4))
        neg_idx = np.argsort(-neg_conf)[:k_neg]

    # Ensure strictly disjoint indices if both fallbacks somehow overlapped on tiny pools
    neg_set = set(neg_idx.tolist())
    pos_set = set(pos_idx.tolist())
    overlap = pos_set.intersection(neg_set)
    if overlap:
        pos_idx = np.array([i for i in pos_idx if i not in overlap or pos_conf[i] >= neg_conf[i]], dtype=int)
        neg_idx = np.array([i for i in neg_idx if i not in overlap or neg_conf[i] > pos_conf[i]], dtype=int)

    # Cap majority pseudo-class relative to minority pseudo-class
    if len(pos_idx) > 0 and len(neg_idx) > 0:
        max_pos = max(min_per_class, int(round(len(neg_idx) * cap_ratio)))
        max_neg = max(min_per_class, int(round(len(pos_idx) * cap_ratio)))
        pos_idx = pos_idx[:max_pos]
        neg_idx = neg_idx[:max_neg]

    sel_texts: List[str] = []
    sel_labels: List[int] = []
    sel_weights: List[float] = []
    sel_indices: List[int] = []

    for i in pos_idx:
        sel_texts.append(str(texts[int(i)]))
        sel_labels.append(1)
        sel_weights.append(float(pseudo_weight * pos_conf[int(i)]))
        sel_indices.append(int(i))
    for i in neg_idx:
        sel_texts.append(str(texts[int(i)]))
        sel_labels.append(0)
        sel_weights.append(float(pseudo_weight * neg_conf[int(i)]))
        sel_indices.append(int(i))

    diag: Dict = {
        "threshold": float(threshold),
        "n_pool": int(n),
        "n_selected": int(len(sel_indices)),
        "coverage_pct": round(100.0 * len(sel_indices) / max(n, 1), 2),
        "n_fake_pseudo": int(len(pos_idx)),
        "n_real_pseudo": int(len(neg_idx)),
        "oracle_noise_rate_diagnostic_only": None,
        "oracle_fake_precision_diagnostic_only": None,
    }
    if oracle_labels is not None and len(sel_indices) > 0:
        o_arr = np.asarray(oracle_labels, dtype=int)
        y_sel_true = o_arr[sel_indices]
        y_sel_pred = np.asarray(sel_labels, dtype=int)
        diag["oracle_noise_rate_diagnostic_only"] = round(
            float(np.mean(y_sel_true != y_sel_pred)), 4
        )
        fake_mask = y_sel_pred == 1
        if fake_mask.any():
            diag["oracle_fake_precision_diagnostic_only"] = round(
                float(np.mean(y_sel_true[fake_mask] == 1)), 4
            )
    return sel_texts, sel_labels, sel_weights, diag
