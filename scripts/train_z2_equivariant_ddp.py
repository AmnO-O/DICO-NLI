"""Exact Z2-Equivariant Dual-Stream NLI Trainer with R-Drop & 2-GPU DDP.

Implements:
1. Span-aware Siamese encoding of (P, H) and (H, P):
   Pool = [CLS, u_P, u_H, u_P - u_H] (4 * hidden_size).
2. Even/Odd subspace decomposition under Z2 swap symmetry:
   h_sym = 0.5 * (h+ + h-), h_anti = 0.5 * (h+ - h-).
   s_even = [h_sym || |h_anti|] -> z_EQ, z_NEG, z_dir.
   delta = g_odd(h_anti) (bias-free odd MLP with tanh) -> z_FWD = z_dir + delta, z_BWD = z_dir - delta.
   Guarantees SoftCons = 1.0 by construction on every single instance.
3. Training-time auxiliary 2-bit entailment loss + R-Drop (no L_kl / L_attn_cc).
4. Layer-wise Learning Rate Decay (LLRD) & 2-GPU DDP via ``torchrun --nproc_per_node=2``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset, DistributedSampler, SequentialSampler
from transformers import AutoConfig, AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

LABELS = [
    "BACKWARD_ENTAILMENT",  # 0
    "EQUIVALENCE",          # 1
    "FORWARD_ENTAILMENT",   # 2
    "NEGATIVE_OTHER",       # 3
]
LABEL_TO_ID = {lbl: idx for idx, lbl in enumerate(LABELS)}
REV_PERM = [2, 1, 0, 3]
REV_LABEL_STR = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
}

# Auxiliary 2-bit targets: (P |= H, H |= P)
TWO_BIT_TARGETS = [
    [0.0, 1.0],  # 0: BACKWARD_ENTAILMENT
    [1.0, 1.0],  # 1: EQUIVALENCE
    [1.0, 0.0],  # 2: FORWARD_ENTAILMENT
    [0.0, 0.0],  # 3: NEGATIVE_OTHER
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_distributed() -> Tuple[int, int, int, torch.device]:
    if "WORLD_SIZE" in os.environ and int(os.environ["WORLD_SIZE"]) > 1:
        local_rank = int(os.environ["LOCAL_RANK"])
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return rank, local_rank, world_size, device

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def cleanup_distributed(world_size: int) -> None:
    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


def build_span_masks(
    input_ids: List[int],
    attention_mask: List[int],
    sep_token_id: int,
) -> Tuple[List[int], List[int]]:
    """Return binary masks (mask1, mask2) for first and second text spans."""
    sep_positions = [i for i, tid in enumerate(input_ids) if tid == sep_token_id and attention_mask[i] == 1]
    n = len(input_ids)
    mask1 = [0] * n
    mask2 = [0] * n
    if len(sep_positions) >= 2:
        s1 = sep_positions[0]
        s2 = sep_positions[-1]
        for i in range(1, s1):
            if attention_mask[i] == 1:
                mask1[i] = 1
        start2 = s1 + 1
        while start2 < s2 and input_ids[start2] == sep_token_id:
            start2 += 1
        for i in range(start2, s2):
            if attention_mask[i] == 1:
                mask2[i] = 1
    return mask1, mask2


class PairedNLIDataset(Dataset):
    """Stores both (P, H) and reversed (H, P) tokenizations with span masks."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
        has_labels: bool = True,
        teacher_map: Optional[Dict[str, Tuple[List[float], List[float]]]] = None,
    ) -> None:
        self.ids = df["instance_id"].astype(str).tolist()
        t1 = df["text1"].fillna("").astype(str).tolist()
        t2 = df["text2"].fillna("").astype(str).tolist()

        self.enc_fwd = tokenizer(t1, t2, truncation=True, max_length=max_length, padding=False)
        self.enc_rev = tokenizer(t2, t1, truncation=True, max_length=max_length, padding=False)

        sep_id = tokenizer.sep_token_id
        if sep_id is None:
            sep_id = tokenizer.eos_token_id

        self.fwd_m1, self.fwd_m2 = [], []
        self.rev_m1, self.rev_m2 = [], []
        for i in range(len(self.ids)):
            m1_f, m2_f = build_span_masks(
                self.enc_fwd["input_ids"][i], self.enc_fwd["attention_mask"][i], sep_id
            )
            # In (H, P), first span is H, second span is P
            m1_r, m2_r = build_span_masks(
                self.enc_rev["input_ids"][i], self.enc_rev["attention_mask"][i], sep_id
            )
            self.fwd_m1.append(m1_f)
            self.fwd_m2.append(m2_f)
            self.rev_m1.append(m1_r)
            self.rev_m2.append(m2_r)

        self.teacher_fwd: Optional[List[List[float]]] = None
        self.teacher_rev: Optional[List[List[float]]] = None
        if teacher_map is not None:
            self.teacher_fwd = [teacher_map[iid][0] for iid in self.ids]
            self.teacher_rev = [teacher_map[iid][1] for iid in self.ids]

        self.labels: Optional[List[int]] = None
        if has_labels and "label" in df.columns:
            self.labels = [LABEL_TO_ID[str(x).strip()] for x in df["label"].tolist()]

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        item: Dict[str, object] = {
            "id": self.ids[idx],
            "fwd_input_ids": self.enc_fwd["input_ids"][idx],
            "fwd_attention_mask": self.enc_fwd["attention_mask"][idx],
            "fwd_m1": self.fwd_m1[idx],
            "fwd_m2": self.fwd_m2[idx],
            "rev_input_ids": self.enc_rev["input_ids"][idx],
            "rev_attention_mask": self.enc_rev["attention_mask"][idx],
            "rev_m1": self.rev_m1[idx],
            "rev_m2": self.rev_m2[idx],
        }
        if "token_type_ids" in self.enc_fwd:
            item["fwd_token_type_ids"] = self.enc_fwd["token_type_ids"][idx]
            item["rev_token_type_ids"] = self.enc_rev["token_type_ids"][idx]
        if self.teacher_fwd is not None and self.teacher_rev is not None:
            item["t_fwd"] = self.teacher_fwd[idx]
            item["t_rev"] = self.teacher_rev[idx]
        if self.labels is not None:
            item["label"] = self.labels[idx]
        return item


def make_collate_fn(pad_token_id: int):
    def _pad_seq(seqs: List[List[int]], pad_val: int) -> torch.Tensor:
        max_len = max(len(s) for s in seqs)
        out = torch.full((len(seqs), max_len), pad_val, dtype=torch.long)
        for i, s in enumerate(seqs):
            out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        return out

    def collate(batch: List[Dict[str, object]]) -> Dict[str, object]:
        out: Dict[str, object] = {
            "ids": [b["id"] for b in batch],
            "fwd_input_ids": _pad_seq([b["fwd_input_ids"] for b in batch], pad_token_id),
            "fwd_attention_mask": _pad_seq([b["fwd_attention_mask"] for b in batch], 0),
            "fwd_m1": _pad_seq([b["fwd_m1"] for b in batch], 0),
            "fwd_m2": _pad_seq([b["fwd_m2"] for b in batch], 0),
            "rev_input_ids": _pad_seq([b["rev_input_ids"] for b in batch], pad_token_id),
            "rev_attention_mask": _pad_seq([b["rev_attention_mask"] for b in batch], 0),
            "rev_m1": _pad_seq([b["rev_m1"] for b in batch], 0),
            "rev_m2": _pad_seq([b["rev_m2"] for b in batch], 0),
        }
        if "fwd_token_type_ids" in batch[0]:
            out["fwd_token_type_ids"] = _pad_seq([b["fwd_token_type_ids"] for b in batch], 0)
            out["rev_token_type_ids"] = _pad_seq([b["rev_token_type_ids"] for b in batch], 0)
        if "t_fwd" in batch[0]:
            out["t_fwd"] = torch.tensor([b["t_fwd"] for b in batch], dtype=torch.float32)
            out["t_rev"] = torch.tensor([b["t_rev"] for b in batch], dtype=torch.float32)
        if "label" in batch[0]:
            out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out

    return collate


class OddMLP(nn.Module):
    """Strictly odd function g(-x) = -g(x) using bias-free Linear + tanh."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim, bias=False)
        self.fc2 = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(torch.tanh(self.fc1(x)))


class Z2EquivariantNLI(nn.Module):
    """Exact Z2-Equivariant Dual-Stream Network with Even/Odd decomposition."""

    def __init__(
        self,
        model_name: str,
        dropout: float = 0.15,
        freeze_embeddings: bool = True,
        freeze_bottom_layers: int = 0,
        teacher_dim: int = 0,
        teacher_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        self.encoder = self.encoder.float()
        self.teacher_dim = teacher_dim
        self.teacher_dropout = teacher_dropout

        if freeze_embeddings:
            for p in self.encoder.get_input_embeddings().parameters():
                p.requires_grad = False

        # BERT/RoBERTa/ALBERT AutoModel includes a pooler that is unused when
        # pooling from last_hidden_state; freeze it so DDP never sees unused grads.
        if hasattr(self.encoder, "pooler") and self.encoder.pooler is not None:
            for p in self.encoder.pooler.parameters():
                p.requires_grad = False

        if freeze_bottom_layers > 0:
            layers = self._find_encoder_layers()
            if layers is not None:
                for i, layer in enumerate(layers):
                    if i < freeze_bottom_layers:
                        for p in layer.parameters():
                            p.requires_grad = False

        h = self.config.hidden_size
        pool_dim = 4 * h
        even_dim = 2 * pool_dim  # [h_sym || |h_anti|]

        self.pool_norm = nn.LayerNorm(pool_dim)
        self.even_norm = nn.LayerNorm(even_dim)
        self.drop = nn.Dropout(dropout)

        if teacher_dim > 0:
            self.teacher_even_mlp = nn.Sequential(
                nn.Linear(2 * teacher_dim, 32),
                nn.GELU(),
            )
            self.teacher_odd = nn.Linear(teacher_dim, 1, bias=False)
            head_in_dim = even_dim + 32
        else:
            self.teacher_even_mlp = None
            self.teacher_odd = None
            head_in_dim = even_dim

        # Even heads: z_EQ, z_NEG, z_dir
        self.head_even = nn.Sequential(
            nn.Linear(head_in_dim, h),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h, 3),  # [z_EQ, z_NEG, z_dir]
        )
        # Odd head: delta = g_odd(h_anti)
        self.head_odd = OddMLP(pool_dim, h // 2)

        # Training-time auxiliary directed entailment scorer e(X -> Y)
        self.aux_entail = nn.Linear(pool_dim, 1)

    def _find_encoder_layers(self):
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            return self.encoder.encoder.layer
        if hasattr(self.encoder, "layers"):
            return self.encoder.layers
        return None

    def _span_pool(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids
        seq = self.encoder(**kwargs).last_hidden_state  # [B, L, H]

        cls_vec = seq[:, 0, :]
        mask1 = m1.unsqueeze(-1).float()
        mask2 = m2.unsqueeze(-1).float()
        u_1 = (seq * mask1).sum(dim=1) / mask1.sum(dim=1).clamp(min=1e-6)
        u_2 = (seq * mask2).sum(dim=1) / mask2.sum(dim=1).clamp(min=1e-6)

        pooled = torch.cat([cls_vec, u_1, u_2, u_1 - u_2], dim=-1)
        return self.pool_norm(pooled)

    def forward(
        self,
        fwd_input_ids: torch.Tensor,
        fwd_attention_mask: torch.Tensor,
        fwd_m1: torch.Tensor,
        fwd_m2: torch.Tensor,
        rev_input_ids: torch.Tensor,
        rev_attention_mask: torch.Tensor,
        rev_m1: torch.Tensor,
        rev_m2: torch.Tensor,
        fwd_token_type_ids: Optional[torch.Tensor] = None,
        rev_token_type_ids: Optional[torch.Tensor] = None,
        t_fwd: Optional[torch.Tensor] = None,
        t_rev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_plus = self._span_pool(
            fwd_input_ids, fwd_attention_mask, fwd_m1, fwd_m2, fwd_token_type_ids
        )
        h_minus = self._span_pool(
            rev_input_ids, rev_attention_mask, rev_m1, rev_m2, rev_token_type_ids
        )

        h_sym = 0.5 * (h_plus + h_minus)
        h_anti = 0.5 * (h_plus - h_minus)

        s_even = self.drop(self.even_norm(torch.cat([h_sym, h_anti.abs()], dim=-1)))
        delta = self.head_odd(self.drop(h_anti)).squeeze(-1)

        if self.teacher_even_mlp is not None and self.teacher_odd is not None and t_fwd is not None and t_rev is not None:
            t_sym = 0.5 * (t_fwd + t_rev)
            t_anti = 0.5 * (t_fwd - t_rev)
            if self.training and self.teacher_dropout > 0.0:
                keep = (torch.rand(t_fwd.size(0), 1, device=t_fwd.device) >= self.teacher_dropout).float()
                t_sym = t_sym * keep
                t_anti = t_anti * keep
            t_feat = self.teacher_even_mlp(torch.cat([t_sym, t_anti.abs()], dim=-1))
            s_even = torch.cat([s_even, t_feat], dim=-1)
            delta = delta + self.teacher_odd(t_anti).squeeze(-1)

        even_out = self.head_even(s_even)
        z_eq = even_out[:, 0]
        z_neg = even_out[:, 1]
        z_dir = even_out[:, 2]

        z_fwd = z_dir + delta
        z_bwd = z_dir - delta

        # Order: [BACKWARD_ENTAILMENT, EQUIVALENCE, FORWARD_ENTAILMENT, NEGATIVE_OTHER]
        logits = torch.stack([z_bwd, z_eq, z_fwd, z_neg], dim=-1)

        # Auxiliary 2-bit entailment logits: [e(P -> H), e(H -> P)]
        e_12 = self.aux_entail(self.drop(h_plus)).squeeze(-1)
        e_21 = self.aux_entail(self.drop(h_minus)).squeeze(-1)
        aux_bits = torch.stack([e_12, e_21], dim=-1)
        return logits, aux_bits


def rdrop_kl_loss(logits_1: torch.Tensor, logits_2: torch.Tensor) -> torch.Tensor:
    p1 = F.log_softmax(logits_1, dim=-1)
    p2 = F.log_softmax(logits_2, dim=-1)
    q1 = p1.exp()
    q2 = p2.exp()
    kl_12 = F.kl_div(p1, q2, reduction="batchmean")
    kl_21 = F.kl_div(p2, q1, reduction="batchmean")
    return 0.5 * (kl_12 + kl_21)


def build_optimizer_with_llrd(
    model: Z2EquivariantNLI,
    lr: float,
    weight_decay: float,
    llrd: float = 0.9,
) -> torch.optim.AdamW:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    layers = model._find_encoder_layers()
    num_layers = len(layers) if layers is not None else 0

    param_groups = []
    seen = set()

    head_decay, head_no_decay = [], []
    head_mods = [model.pool_norm, model.even_norm, model.head_even, model.head_odd, model.aux_entail]
    if model.teacher_even_mlp is not None:
        head_mods.append(model.teacher_even_mlp)
    if model.teacher_odd is not None:
        head_mods.append(model.teacher_odd)
    for mod in head_mods:
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            seen.add(id(p))
            if any(nd in name for nd in no_decay):
                head_no_decay.append(p)
            else:
                head_decay.append(p)
    if head_decay:
        param_groups.append({"params": head_decay, "lr": lr * 3.0, "weight_decay": weight_decay})
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": lr * 3.0, "weight_decay": 0.0})

    if layers is not None:
        for idx in range(num_layers - 1, -1, -1):
            layer_lr = lr * (llrd ** (num_layers - 1 - idx))
            decay_p, no_decay_p = [], []
            for name, p in layers[idx].named_parameters():
                if not p.requires_grad or id(p) in seen:
                    continue
                seen.add(id(p))
                if any(nd in name for nd in no_decay):
                    no_decay_p.append(p)
                else:
                    decay_p.append(p)
            if decay_p:
                param_groups.append({"params": decay_p, "lr": layer_lr, "weight_decay": weight_decay})
            if no_decay_p:
                param_groups.append({"params": no_decay_p, "lr": layer_lr, "weight_decay": 0.0})

    rem_decay, rem_no_decay = [], []
    for name, p in model.encoder.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if any(nd in name for nd in no_decay):
            rem_no_decay.append(p)
        else:
            rem_decay.append(p)
    if rem_decay:
        param_groups.append({"params": rem_decay, "lr": lr, "weight_decay": weight_decay})
    if rem_no_decay:
        param_groups.append({"params": rem_no_decay, "lr": lr, "weight_decay": 0.0})

    return torch.optim.AdamW(param_groups)


def compute_metrics_fallback(ref_df: pd.DataFrame, pred_df: pd.DataFrame) -> Dict[str, float]:
    from sklearn.metrics import f1_score

    merged = ref_df.merge(pred_df, on="instance_id", suffixes=("_gold", "_pred"))
    wf1 = float(f1_score(merged["label_gold"], merged["label_pred"], average="weighted"))
    mf1 = float(f1_score(merged["label_gold"], merged["label_pred"], average="macro"))

    soft_cons = 0.0
    hard_cons = 0.0
    if "reverse_pair_id" in ref_df.columns:
        pred_map = dict(zip(pred_df["instance_id"], pred_df["label"]))
        gold_map = dict(zip(ref_df["instance_id"], ref_df["label"]))
        rev_map = dict(zip(ref_df["instance_id"], ref_df["reverse_pair_id"]))
        seen = set()
        total_pairs = 0
        soft_ok = 0
        hard_ok = 0
        for iid, rid in rev_map.items():
            if pd.isna(rid) or not str(rid).strip():
                continue
            rid = str(rid).strip()
            pair_key = tuple(sorted((iid, rid)))
            if pair_key in seen:
                continue
            seen.add(pair_key)
            total_pairs += 1
            p1, p2 = pred_map[iid], pred_map[rid]
            g1, g2 = gold_map[iid], gold_map[rid]
            if p1 in REV_LABEL_STR and REV_LABEL_STR[p1] == p2:
                soft_ok += 1
            if p1 == g1 and p2 == g2:
                hard_ok += 1
        if total_pairs > 0:
            soft_cons = soft_ok / total_pairs
            hard_cons = hard_ok / total_pairs

    return {"weighted_f1": wf1, "soft_cons": soft_cons, "hard_cons": hard_cons, "macro_f1": mf1}


@torch.no_grad()
def verify_z2_equivariance(model: Z2EquivariantNLI, loader: DataLoader, device: torch.device) -> float:
    """Verify max |logits(P, H) - rev(logits(H, P))| == 0 in eval mode."""
    model.eval()
    batch = next(iter(loader))
    rev_perm_t = torch.tensor(REV_PERM, device=device, dtype=torch.long)

    logits_ph, _ = model(
        fwd_input_ids=batch["fwd_input_ids"].to(device),
        fwd_attention_mask=batch["fwd_attention_mask"].to(device),
        fwd_m1=batch["fwd_m1"].to(device),
        fwd_m2=batch["fwd_m2"].to(device),
        rev_input_ids=batch["rev_input_ids"].to(device),
        rev_attention_mask=batch["rev_attention_mask"].to(device),
        rev_m1=batch["rev_m1"].to(device),
        rev_m2=batch["rev_m2"].to(device),
        fwd_token_type_ids=batch["fwd_token_type_ids"].to(device) if "fwd_token_type_ids" in batch else None,
        rev_token_type_ids=batch["rev_token_type_ids"].to(device) if "rev_token_type_ids" in batch else None,
        t_fwd=batch["t_fwd"].to(device) if "t_fwd" in batch else None,
        t_rev=batch["t_rev"].to(device) if "t_rev" in batch else None,
    )
    logits_hp, _ = model(
        fwd_input_ids=batch["rev_input_ids"].to(device),
        fwd_attention_mask=batch["rev_attention_mask"].to(device),
        fwd_m1=batch["rev_m1"].to(device),
        fwd_m2=batch["rev_m2"].to(device),
        rev_input_ids=batch["fwd_input_ids"].to(device),
        rev_attention_mask=batch["fwd_attention_mask"].to(device),
        rev_m1=batch["fwd_m1"].to(device),
        rev_m2=batch["fwd_m2"].to(device),
        fwd_token_type_ids=batch["rev_token_type_ids"].to(device) if "rev_token_type_ids" in batch else None,
        rev_token_type_ids=batch["fwd_token_type_ids"].to(device) if "fwd_token_type_ids" in batch else None,
        t_fwd=batch["t_rev"].to(device) if "t_rev" in batch else None,
        t_rev=batch["t_fwd"].to(device) if "t_fwd" in batch else None,
    )
    max_diff = (logits_ph - logits_hp[:, rev_perm_t]).abs().max().item()
    return float(max_diff)


@torch.no_grad()
def evaluate_dev(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    dev_ref_path: Path,
    out_pred_path: Path,
) -> Dict[str, float]:
    model.eval()
    all_ids: List[str] = []
    all_preds: List[int] = []

    for batch in loader:
        logits, _ = model(
            fwd_input_ids=batch["fwd_input_ids"].to(device),
            fwd_attention_mask=batch["fwd_attention_mask"].to(device),
            fwd_m1=batch["fwd_m1"].to(device),
            fwd_m2=batch["fwd_m2"].to(device),
            rev_input_ids=batch["rev_input_ids"].to(device),
            rev_attention_mask=batch["rev_attention_mask"].to(device),
            rev_m1=batch["rev_m1"].to(device),
            rev_m2=batch["rev_m2"].to(device),
            fwd_token_type_ids=batch["fwd_token_type_ids"].to(device) if "fwd_token_type_ids" in batch else None,
            rev_token_type_ids=batch["rev_token_type_ids"].to(device) if "rev_token_type_ids" in batch else None,
            t_fwd=batch["t_fwd"].to(device) if "t_fwd" in batch else None,
            t_rev=batch["t_rev"].to(device) if "t_rev" in batch else None,
        )
        preds = logits.argmax(dim=-1).cpu().tolist()
        all_ids.extend(batch["ids"])
        all_preds.extend(preds)

    pred_df = pd.DataFrame({"instance_id": all_ids, "label": [LABELS[p] for p in all_preds]})
    out_pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_df.to_csv(out_pred_path, index=False, lineterminator="\n")

    try:
        from evaluation_functions.scorer import score_files

        report = score_files(str(dev_ref_path), str(out_pred_path))
        return {
            "weighted_f1": float(report.weighted_f1),
            "soft_cons": float(report.soft_cons),
            "hard_cons": float(report.hard_cons),
            "macro_f1": float(report.classification.macro_f1),
        }
    except Exception:
        ref_df = pd.read_csv(dev_ref_path)
        return compute_metrics_fallback(ref_df, pred_df)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_name", type=str, default="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
    p.add_argument("--train_path", type=str, required=True)
    p.add_argument("--dev_path", type=str, required=True)
    p.add_argument("--dev_ref_path", type=str, default=None)
    p.add_argument("--output_dir", type=str, default="results/z2_equivariant_ddp")
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--llrd", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lambda_aux", type=float, default=0.25)
    p.add_argument("--lambda_rdrop", type=float, default=0.5)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--freeze_embeddings", action="store_true", default=True)
    p.add_argument("--no_freeze_embeddings", dest="freeze_embeddings", action="store_false")
    p.add_argument("--freeze_bottom_layers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_rows", type=int, default=0)
    p.add_argument("--teacher_cache", type=str, default=None, help="Optional .pt dict {instance_id: (t_fwd, t_rev)}")
    p.add_argument("--teacher_dropout", type=float, default=0.3)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    is_main = rank == 0
    set_seed(args.seed + rank)

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Running Z2-Equivariant NLI on world_size={world_size}, device={device}, model={args.model_name}")

    train_df = pd.read_csv(args.train_path)
    if args.max_train_rows > 0:
        train_df = train_df.head(args.max_train_rows).reset_index(drop=True)
    dev_df = pd.read_csv(args.dev_path)
    dev_ref_path = Path(args.dev_ref_path or args.dev_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_id)

    teacher_map = None
    teacher_dim = 0
    if args.teacher_cache:
        teacher_map = torch.load(args.teacher_cache, map_location="cpu", weights_only=False)
        sample_val = next(iter(teacher_map.values()))
        teacher_dim = len(sample_val[0])
        if is_main:
            print(f"Loaded teacher cache ({len(teacher_map)} rows, dim={teacher_dim}) from {args.teacher_cache}")

    train_ds = PairedNLIDataset(train_df, tokenizer, args.max_length, has_labels=True, teacher_map=teacher_map)
    dev_ds = PairedNLIDataset(dev_df, tokenizer, args.max_length, has_labels=False, teacher_map=teacher_map)

    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if world_size > 1
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        collate_fn=collate_fn,
        num_workers=0,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size * 2,
        shuffle=False,
        sampler=SequentialSampler(dev_ds),
        collate_fn=collate_fn,
        num_workers=0,
    )

    model = Z2EquivariantNLI(
        model_name=args.model_name,
        dropout=args.dropout,
        freeze_embeddings=args.freeze_embeddings,
        freeze_bottom_layers=args.freeze_bottom_layers,
        teacher_dim=teacher_dim,
        teacher_dropout=args.teacher_dropout,
    ).to(device)

    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        max_dev = verify_z2_equivariance(model, dev_loader, device)
        print(f"Trainable params: {trainable:,} / {total:,} ({trainable / total:.1%}) | Z2_equiv_max_diff={max_dev:.2e}")

    if world_size > 1:
        ddp_model: nn.Module = DDP(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            broadcast_buffers=False,
            find_unused_parameters=True,
        )
    else:
        ddp_model = model

    optimizer = build_optimizer_with_llrd(model, lr=args.lr, weight_decay=args.weight_decay, llrd=args.llrd)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    two_bit_table = torch.tensor(TWO_BIT_TARGETS, device=device, dtype=torch.float32)

    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}
    history: List[Dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        ddp_model.train()
        total_loss = 0.0
        steps = 0

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            labels = batch["labels"].to(device)
            fwd_ids = batch["fwd_input_ids"].to(device)
            fwd_mask = batch["fwd_attention_mask"].to(device)
            fwd_m1 = batch["fwd_m1"].to(device)
            fwd_m2 = batch["fwd_m2"].to(device)
            rev_ids = batch["rev_input_ids"].to(device)
            rev_mask = batch["rev_attention_mask"].to(device)
            rev_m1 = batch["rev_m1"].to(device)
            rev_m2 = batch["rev_m2"].to(device)
            fwd_tti = batch["fwd_token_type_ids"].to(device) if "fwd_token_type_ids" in batch else None
            rev_tti = batch["rev_token_type_ids"].to(device) if "rev_token_type_ids" in batch else None
            t_fwd = batch["t_fwd"].to(device) if "t_fwd" in batch else None
            t_rev = batch["t_rev"].to(device) if "t_rev" in batch else None

            logits_1, aux_1 = ddp_model(
                fwd_ids, fwd_mask, fwd_m1, fwd_m2,
                rev_ids, rev_mask, rev_m1, rev_m2,
                fwd_tti, rev_tti, t_fwd, t_rev,
            )
            if args.lambda_rdrop > 0.0:
                logits_2, aux_2 = ddp_model(
                    fwd_ids, fwd_mask, fwd_m1, fwd_m2,
                    rev_ids, rev_mask, rev_m1, rev_m2,
                    fwd_tti, rev_tti, t_fwd, t_rev,
                )
                loss_ce = 0.5 * (
                    F.cross_entropy(logits_1, labels, label_smoothing=args.label_smoothing)
                    + F.cross_entropy(logits_2, labels, label_smoothing=args.label_smoothing)
                )
                loss_rdrop = rdrop_kl_loss(logits_1, logits_2)
                loss_aux = 0.5 * (
                    F.binary_cross_entropy_with_logits(aux_1, two_bit_table[labels])
                    + F.binary_cross_entropy_with_logits(aux_2, two_bit_table[labels])
                )
            else:
                loss_ce = F.cross_entropy(logits_1, labels, label_smoothing=args.label_smoothing)
                loss_rdrop = logits_1.sum() * 0.0
                loss_aux = F.binary_cross_entropy_with_logits(aux_1, two_bit_table[labels])

            loss = loss_ce + args.lambda_aux * loss_aux + args.lambda_rdrop * loss_rdrop
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp_model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            total_loss += float(loss.item())
            steps += 1

        if world_size > 1:
            dist.barrier()

        if is_main:
            avg_loss = total_loss / max(1, steps)
            pred_path = out_dir / f"predictions_dev_epoch{epoch:02d}.csv"
            metrics = evaluate_dev(model, dev_loader, device, dev_ref_path, pred_path)
            elapsed = time.time() - t0
            row = {"epoch": epoch, "train_loss": avg_loss, "seconds": elapsed, **metrics}
            history.append(row)
            print(
                f"[Epoch {epoch:02d}/{args.epochs}] loss={avg_loss:.4f} "
                f"wF1={metrics['weighted_f1']:.4f} soft={metrics['soft_cons']:.4f} "
                f"hard={metrics['hard_cons']:.4f} ({elapsed:.1f}s)"
            )
            if metrics["weighted_f1"] > best_f1:
                best_f1 = metrics["weighted_f1"]
                best_metrics = row
                pred_path.replace(out_dir / "best_dev_predictions.csv")
                torch.save(model.state_dict(), out_dir / "best_model.pt")

        if world_size > 1:
            dist.barrier()

    if is_main:
        summary = {"args": vars(args), "best": best_metrics, "history": history}
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Done. Best dev metrics: {best_metrics}")

    cleanup_distributed(world_size)


if __name__ == "__main__":
    main()
