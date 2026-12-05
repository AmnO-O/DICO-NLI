# DiCo-NLI — Working Repository

Working copy for **SemEval 2027 Task 2: Directional-Consistent Fine-Grained Natural Language Inference (DiCo-NLI)**.

This repository contains the task-relevant resources needed to build, run, and locally evaluate a system. Organizer-only material (website, advertising, LaTeX, references) is intentionally excluded.

## Contents

| Path | Description |
|------|-------------|
| [`starter_kit/`](starter_kit/) | Minimal Hugging Face fine-tuning pipeline, prediction writer, optional official-scorer integration, dependency pins, and SLURM templates. |
| [`scripts/`](scripts/) | Custom 2-GPU DDP training scripts (`train_z2_equivariant_ddp.py`, `train_equivariant_ddp.py`, `build_multitrack_train.py`). |
| [`notebooks/kaggle/`](notebooks/kaggle/) | Kaggle 2x T4 GPU notebooks for the best per-track and multitrack runs. |
| [`docs/`](docs/) | Architecture rationale ([`ARCHITECTURE_RATIONALE.md`](docs/ARCHITECTURE_RATIONALE.md)) and full dev benchmark ([`experiment_summary.json`](docs/experiment_summary.json)). |
| [`final_data/`](final_data/) | Organizer-provided training and development data per track. |
| [`trial_data/`](trial_data/) | Sample/trial data with scored random and majority baselines. |
| [`evaluation_functions/`](evaluation_functions/) | Official scorer and submission validator. |

## Tracks

| Track | Name | Description |
|-------|------|-------------|
| 1 | English | Monolingual English phrase-pair NLI. |
| 2 | Spanish | Monolingual Spanish phrase-pair NLI. |
| 3 | Basque | Monolingual Basque phrase-pair NLI. |
| 4 | Mixed multilingual | Premise and hypothesis may appear in any EN/ES/EU combination. |

## Labels

```text
EQUIVALENCE
FORWARD_ENTAILMENT
BACKWARD_ENTAILMENT
NEGATIVE_OTHER
```

## Quick start

```bash
pip install -r starter_kit/requirements.txt
```

Local scoring with the official scorer (Python 3.10+):

```bash
python3 -m evaluation_functions \
  --gold final_data/dev/dico_nli_dev_track1_reference.csv \
  --predictions results/my_dev_track1_predictions.csv \
  --output-dir results/dev_track1_scores
```

See [`starter_kit/README.md`](starter_kit/README.md) and [`evaluation_functions/README.md`](evaluation_functions/README.md) for details.

## Evaluation

The official scorer reports three main scores per track:

- **Weighted F1** — item-level label-prediction quality.
- **SoftCons** — directional self-consistency under the reversal operator.
- **HardCons** — paired directional correctness under reversal.

## Architecture & Best Results

Our primary architecture ([`scripts/train_z2_equivariant_ddp.py`](scripts/train_z2_equivariant_ddp.py)) is an **Exact $\mathbb{Z}_2$-Equivariant Dual-Stream Network with R-Drop and Frozen NLI Teacher Fusion** (guaranteeing exact `SoftCons = 1.0` on reversible predictions by construction without test-time `pair_id` lookup):

```mermaid
flowchart LR
    IN["Input (P, H) & (H, P)"] --> ENC["Shared Backbone (mDeBERTa-v3-base, LLRD=0.9)"]
    ENC --> POOL["Span Pool: CLS, uP, uH, uP-uH"]
    POOL --> EVEN["Even: h_sym, |h_anti| -> z_EQ, z_NEG, z_dir"]
    POOL --> ODD["Odd: h_anti -> OddMLP (no bias, tanh) -> delta"]
    TEACH["Frozen Teacher T(P,H), T(H,P)"] --> TE["t_sym, |t_anti| (Even)"]
    TEACH --> TO["t_anti -> Linear no-bias (Odd)"]
    TE --> EVEN
    TO --> ODD
    EVEN --> OUT["z_BWD = z_dir - delta, z_EQ, z_FWD = z_dir + delta, z_NEG"]
    ODD --> OUT
```

- **Tracks 1–3 (Monolingual):** Trained per-track with `Z2-Equivariant + R-Drop + Frozen Teacher` (`DeBERTa-v3-large` for Track 1, `XLM-R-large-xnli` for Tracks 2–3).
- **Track 4 (Mixed):** Trained jointly across Tracks 1–4 with [`scripts/train_equivariant_ddp.py`](scripts/train_equivariant_ddp.py) (`Dual-Head + ConText-CIR`).

| Track | Best Strategy & Architecture | `weighted_f1` | `macro_f1` | `soft_cons` | `hard_cons` |
|---|---|---:|---:|---:|---:|
| **1 (EN)** | Per-track `Z2 + R-Drop + DeBERTa-v3-large` | **0.8536** | 0.8351 | 0.9134 | 0.8664 |
| **2 (ES)** | Per-track `Z2 + R-Drop + XLM-R-large-xnli` | **0.8298** | 0.8100 | 0.9097 | 0.8484 |
| **3 (EU)** | Per-track `Z2 + R-Drop + XLM-R-large-xnli` | **0.7946** | 0.7680 | 0.9170 | 0.8412 |
| **4 (Mixed)** | Multitrack 1–4 `V2 + ConText-CIR` | **0.7591** | 0.7344 | 0.8959 | 0.7912 |

See [`docs/ARCHITECTURE_RATIONALE.md`](docs/ARCHITECTURE_RATIONALE.md) for the full design rationale and [`docs/experiment_summary.json`](docs/experiment_summary.json) for all runs.

## Resources

- Competition website: https://www.codabench.org/competitions/18038/
- LREC 2026 pilot paper: https://lrec.elra.info/lrec2026-main-423
- PhrasIS: https://doi.org/10.1093/jigpal/jzae037
