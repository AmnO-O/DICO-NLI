"""Reversal-Equivariant Dual-Head NLI Trainer with ConText-CIR Attention Consistency & 2-GPU DDP.

Implements:
1. Dual-view paired-batch training: every (text1, text2) is paired with (text2, text1).
2. ConText-CIR-inspired concept pooling & attention consistency:
   - Extracts [CLS] attention over text1 and text2 token spans to form concept vectors (v1, v2).
   - Combines [CLS, MeanPool, v1 - v2, v1 * v2] into 4-way and 2-bit directed entailment heads.
   - Penalizes attention-map divergence between (text1, text2) and (text2, text1) on each phrase span.
3. Jensen-Shannon logit consistency loss + Layer-wise Learning Rate Decay (LLRD).
4. Multi-GPU DistributedDataParallel (DDP) via ``torchrun --nproc_per_node=2``.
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
    """Return binary masks (mask1, mask2) for text1 and text2 content tokens."""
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
        # Skip consecutive SEP tokens (e.g. RoBERTa </s></s>)
        start2 = s1 + 1
        while start2 < s2 and input_ids[start2] == sep_token_id:
            start2 += 1
        for i in range(start2, s2):
            if attention_mask[i] == 1:
                mask2[i] = 1
    return mask1, mask2


class PairedNLIDataset(Dataset):
    """Stores both (text1, text2) and reversed (text2, text1) tokenizations with span masks."""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int,
        has_labels: bool = True,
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
            m2_r, m1_r = build_span_masks(
                self.enc_rev["input_ids"][i], self.enc_rev["attention_mask"][i], sep_id
            )
            self.fwd_m1.append(m1_f)
            self.fwd_m2.append(m2_f)
            self.rev_m1.append(m1_r)  # mask for text1 inside (text2, text1)
            self.rev_m2.append(m2_r)  # mask for text2 inside (text2, text1)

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
        if "label" in batch[0]:
            out["labels"] = torch.tensor([b["label"] for b in batch], dtype=torch.long)
        return out

    return collate


class EquivariantDualHeadNLI(nn.Module):
    """Cross-encoder with ConText-CIR attention-guided concept pooling + 4-way & 2-bit heads."""

    def __init__(
        self,
        model_name: str,
        dropout: float = 0.15,
        alpha_2bit: float = 0.5,
        freeze_embeddings: bool = True,
        freeze_bottom_layers: int = 0,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(model_name, attn_implementation="eager")
        self.encoder = AutoModel.from_pretrained(model_name, config=self.config)
        self.encoder = self.encoder.float()
        self.alpha_2bit = alpha_2bit

        if freeze_embeddings:
            for p in self.encoder.get_input_embeddings().parameters():
                p.requires_grad = False

        if freeze_bottom_layers > 0:
            layers = self._find_encoder_layers()
            if layers is not None:
                for i, layer in enumerate(layers):
                    if i < freeze_bottom_layers:
                        for p in layer.parameters():
                            p.requires_grad = False

        hidden = self.config.hidden_size
        self.norm = nn.LayerNorm(hidden * 4)
        self.drop = nn.Dropout(dropout)
        self.head_4way = nn.Linear(hidden * 4, 4)
        self.head_2bit = nn.Linear(hidden * 4, 2)

    def _find_encoder_layers(self):
        if hasattr(self.encoder, "encoder") and hasattr(self.encoder.encoder, "layer"):
            return self.encoder.encoder.layer
        if hasattr(self.encoder, "layers"):
            return self.encoder.layers
        return None

    def _concept_pool(
        self,
        seq: torch.Tensor,
        cls_attn: torch.Tensor,
        span_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pool concept vector over span_mask weighted by normalized [CLS] attention."""
        m = span_mask.float()
        w = cls_attn * m
        denom = w.sum(dim=-1, keepdim=True)
        # Fallback to uniform over span if attention mass is near zero
        uniform = m / m.sum(dim=-1, keepdim=True).clamp(min=1.0)
        weights = torch.where(denom > 1e-6, w / denom.clamp(min=1e-6), uniform)
        vec = (seq * weights.unsqueeze(-1)).sum(dim=1)
        return vec, weights

    def encode_pair(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        m1: torch.Tensor,
        m2: torch.Tensor,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_attentions": True,
        }
        if token_type_ids is not None:
            kwargs["token_type_ids"] = token_type_ids

        outputs = self.encoder(**kwargs)
        seq = outputs.last_hidden_state  # [B, L, H]
        # Last-layer [CLS] attention averaged across heads: [B, L]
        last_attn = outputs.attentions[-1]  # [B, Heads, L, L]
        cls_attn = last_attn[:, :, 0, :].mean(dim=1)

        cls_vec = seq[:, 0, :]
        mask = attention_mask.unsqueeze(-1).float()
        mean_vec = (seq * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        v1, w1 = self._concept_pool(seq, cls_attn, m1)
        v2, w2 = self._concept_pool(seq, cls_attn, m2)

        feat = self.drop(self.norm(torch.cat([cls_vec, mean_vec, v1 - v2, v1 * v2], dim=-1)))
        logits_4way = self.head_4way(feat)
        bits = self.head_2bit(feat)

        log_p1 = F.logsigmoid(bits[:, 0])
        log_1mp1 = F.logsigmoid(-bits[:, 0])
        log_p2 = F.logsigmoid(bits[:, 1])
        log_1mp2 = F.logsigmoid(-bits[:, 1])

        log_probs_2bit = torch.stack(
            [
                log_1mp1 + log_p2,
                log_p1 + log_p2,
                log_p1 + log_1mp2,
                log_1mp1 + log_1mp2,
            ],
            dim=-1,
        )
        combined_logits = logits_4way + self.alpha_2bit * log_probs_2bit
        return combined_logits, bits, w1, w2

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
    ) -> Tuple[torch.Tensor, ...]:
        logits_fwd, bits_fwd, w1_fwd, w2_fwd = self.encode_pair(
            fwd_input_ids, fwd_attention_mask, fwd_m1, fwd_m2, fwd_token_type_ids
        )
        logits_rev, bits_rev, w1_rev, w2_rev = self.encode_pair(
            rev_input_ids, rev_attention_mask, rev_m2, rev_m1, rev_token_type_ids
        )
        # Note: in encode_pair(rev), first span is text2 (w2_rev), second span is text1 (w1_rev)
        return logits_fwd, bits_fwd, logits_rev, bits_rev, w1_fwd, w2_fwd, w1_rev, w2_rev


def js_divergence(logits_a: torch.Tensor, logits_b: torch.Tensor) -> torch.Tensor:
    p = F.softmax(logits_a, dim=-1).clamp(min=1e-7)
    q = F.softmax(logits_b, dim=-1).clamp(min=1e-7)
    m = 0.5 * (p + q)
    kl_pm = (p * (p.log() - m.log())).sum(dim=-1)
    kl_qm = (q * (q.log() - m.log())).sum(dim=-1)
    return 0.5 * (kl_pm + kl_qm).mean()


def attention_cc_loss(
    w1_fwd: torch.Tensor,
    m1_fwd: torch.Tensor,
    w1_rev: torch.Tensor,
    m1_rev: torch.Tensor,
) -> torch.Tensor:
    """ConText-CIR-style attention consistency between span distributions across views.

    Extracts the non-zero span weights in order (same token sequence in both views)
    and penalizes MSE/L1 difference in attention distribution.
    """
    losses = []
    for i in range(w1_fwd.size(0)):
        a = w1_fwd[i][m1_fwd[i] == 1]
        b = w1_rev[i][m1_rev[i] == 1]
        if a.numel() > 0 and a.numel() == b.numel():
            losses.append(F.l1_loss(a, b))
    if not losses:
        return w1_fwd.sum() * 0.0
    return torch.stack(losses).mean()


def build_optimizer_with_llrd(
    model: EquivariantDualHeadNLI,
    lr: float,
    weight_decay: float,
    llrd: float = 0.9,
) -> torch.optim.AdamW:
    no_decay = ("bias", "LayerNorm.weight", "LayerNorm.bias")
    layers = model._find_encoder_layers()
    num_layers = len(layers) if layers is not None else 0

    param_groups = []
    seen = set()

    head_params_decay, head_params_no_decay = [], []
    for mod in (model.norm, model.head_4way, model.head_2bit):
        for name, p in mod.named_parameters():
            if not p.requires_grad:
                continue
            seen.add(id(p))
            if any(nd in name for nd in no_decay):
                head_params_no_decay.append(p)
            else:
                head_params_decay.append(p)
    if head_params_decay:
        param_groups.append({"params": head_params_decay, "lr": lr * 3.0, "weight_decay": weight_decay})
    if head_params_no_decay:
        param_groups.append({"params": head_params_no_decay, "lr": lr * 3.0, "weight_decay": 0.0})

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
    """Compute weighted_f1, macro_f1, soft_cons, and hard_cons without external package."""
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
def evaluate_dev(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    dev_ref_path: Path,
    out_pred_path: Path,
) -> Dict[str, float]:
    model.eval()
    rev_perm_t = torch.tensor(REV_PERM, device=device, dtype=torch.long)
    all_ids: List[str] = []
    all_preds: List[int] = []

    for batch in loader:
        outputs = model(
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
        )
        logits_fwd, _, logits_rev = outputs[0], outputs[1], outputs[2]
        logits_sym = 0.5 * (logits_fwd + logits_rev[:, rev_perm_t])
        preds = logits_sym.argmax(dim=-1).cpu().tolist()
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
    p.add_argument("--output_dir", type=str, default="results/equivariant_cc_ddp")
    p.add_argument("--max_length", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--llrd", type=float, default=0.9)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--alpha_2bit", type=float, default=0.5)
    p.add_argument("--lambda_2bit", type=float, default=0.5)
    p.add_argument("--lambda_cons", type=float, default=0.5)
    p.add_argument("--lambda_attn_cc", type=float, default=0.25)
    p.add_argument("--neg_weight", type=float, default=1.10)
    p.add_argument("--label_smoothing", type=float, default=0.05)
    p.add_argument("--freeze_embeddings", action="store_true", default=True)
    p.add_argument("--no_freeze_embeddings", dest="freeze_embeddings", action="store_false")
    p.add_argument("--freeze_bottom_layers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_train_rows", type=int, default=0)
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
        print(f"Running on world_size={world_size}, device={device}, model={args.model_name}")

    train_df = pd.read_csv(args.train_path)
    if args.max_train_rows > 0:
        train_df = train_df.head(args.max_train_rows).reset_index(drop=True)
    dev_df = pd.read_csv(args.dev_path)
    dev_ref_path = Path(args.dev_ref_path or args.dev_path)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate_fn = make_collate_fn(pad_id)

    train_ds = PairedNLIDataset(train_df, tokenizer, args.max_length, has_labels=True)
    dev_ds = PairedNLIDataset(dev_df, tokenizer, args.max_length, has_labels=False)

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

    model = EquivariantDualHeadNLI(
        model_name=args.model_name,
        dropout=args.dropout,
        alpha_2bit=args.alpha_2bit,
        freeze_embeddings=args.freeze_embeddings,
        freeze_bottom_layers=args.freeze_bottom_layers,
    ).to(device)

    if is_main:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"Trainable params: {trainable:,} / {total:,} ({trainable / total:.1%})")

    if world_size > 1:
        ddp_model: nn.Module = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
    else:
        ddp_model = model

    optimizer = build_optimizer_with_llrd(model, lr=args.lr, weight_decay=args.weight_decay, llrd=args.llrd)
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    rev_perm_t = torch.tensor(REV_PERM, device=device, dtype=torch.long)
    two_bit_table = torch.tensor(TWO_BIT_TARGETS, device=device, dtype=torch.float32)
    class_weights = torch.tensor([1.0, 1.0, 1.0, args.neg_weight], device=device, dtype=torch.float32)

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
            fwd_m1 = batch["fwd_m1"].to(device)
            fwd_m2 = batch["fwd_m2"].to(device)
            rev_m1 = batch["rev_m1"].to(device)
            rev_m2 = batch["rev_m2"].to(device)

            logits_fwd, bits_fwd, logits_rev, bits_rev, w1_fwd, w2_fwd, w1_rev, w2_rev = ddp_model(
                fwd_input_ids=batch["fwd_input_ids"].to(device),
                fwd_attention_mask=batch["fwd_attention_mask"].to(device),
                fwd_m1=fwd_m1,
                fwd_m2=fwd_m2,
                rev_input_ids=batch["rev_input_ids"].to(device),
                rev_attention_mask=batch["rev_attention_mask"].to(device),
                rev_m1=rev_m1,
                rev_m2=rev_m2,
                fwd_token_type_ids=batch["fwd_token_type_ids"].to(device) if "fwd_token_type_ids" in batch else None,
                rev_token_type_ids=batch["rev_token_type_ids"].to(device) if "rev_token_type_ids" in batch else None,
            )

            logits_sym = 0.5 * (logits_fwd + logits_rev[:, rev_perm_t])
            bits_sym = 0.5 * (bits_fwd + bits_rev[:, [1, 0]])

            loss_ce = F.cross_entropy(
                logits_sym, labels, weight=class_weights, label_smoothing=args.label_smoothing
            )
            loss_2bit = F.binary_cross_entropy_with_logits(bits_sym, two_bit_table[labels])
            loss_cons = js_divergence(logits_fwd, logits_rev[:, rev_perm_t])
            loss_attn = 0.5 * (
                attention_cc_loss(w1_fwd, fwd_m1, w1_rev, rev_m1)
                + attention_cc_loss(w2_fwd, fwd_m2, w2_rev, rev_m2)
            )
            loss = (
                loss_ce
                + args.lambda_2bit * loss_2bit
                + args.lambda_cons * loss_cons
                + args.lambda_attn_cc * loss_attn
            )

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
