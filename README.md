# OSCC Histopathological Image Classification: Magnification Study

[![Status](https://img.shields.io/badge/Status-Completed-2ea44f?style=flat-square)](outputs/README.md)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Mendeley%20Data%20v2-1f5a96?style=flat-square)](https://doi.org/10.17632/ftmp4cvtmb.2)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f7b6c?style=flat-square)](LICENSE)

## Project Overview

This project investigates the effect of microscopic magnification levels (100× and 400×) on deep learning performance in classifying Oral Squamous Cell Carcinoma (OSCC) and normal oral tissue using histopathological images.

The study compares transfer-learning performance across magnifications and CNN architectures under strict duplicate auditing, zero-leakage stratified splitting, and multi-seed held-out evaluation.

## Research Questions

- **RQ1:** How does magnification level (100× vs. 400×) affect classification performance?
- **RQ2:** Does the effect of magnification vary between different CNN architectures?
- **RQ3:** Which experimental configuration provides the most balanced classification performance?

## Project Status

**Completed** — All 14 experimental runs have been trained and evaluated on the held-out test set across three random seeds (`42`, `123`, `456`) for full fine-tuning (12 runs), plus two seed-42 frozen-backbone ablation runs at 100×. Detailed per-run tables, deltas, and 300-DPI figures are documented in [outputs/README.md](outputs/README.md).

## Dataset

The study uses the following public dataset:

**Histopathological Imaging Database for Oral Cancer Analysis**

- Dataset: Mendeley Data, Version 2
- DOI: `10.17632/ftmp4cvtmb.2`
- Total raw images: `1,224`

### Raw Dataset Distribution

| Magnification | Normal | OSCC | Total |
|---|---:|---:|---:|
| 100× | 89 | 439 | 528 |
| 400× | 201 | 495 | 696 |

Dataset source: https://data.mendeley.com/datasets/ftmp4cvtmb/2

## Dataset Hygiene & Split Summary

Exact MD5 duplicate auditing scans strictly `data/raw/` and removes **28** cross-class label-conflict images (14 identical-hash pairs) and **2** extra same-class duplicate copies from the original `1,224` images, leaving **1,194 clean images**. Excluded copies are archived under `data/quarantine_duplicates/` without modifying `data/raw/`.

| Magnification | Normal | OSCC | Total | Train (70%) | Val (15%) | Test (15%) |
|---|---:|---:|---:|---:|---:|---:|
| 100× | 85 | 436 | 521 | 364 | 78 | 79 |
| 400× | 190 | 483 | 673 | 471 | 101 | 101 |

Splits are generated separately per magnification using fixed stratified 70/15/15 splits (`random_state=42`) with verified zero MD5 and path overlap across `train`, `val`, and `test` as well as across magnifications. Class weights and random data augmentations (flips and 15° rotation) are applied strictly to `train`; validation and held-out test splits use deterministic 224×224 resizing and ImageNet normalization.

## Key Findings & Summary Table

Held-out test set performance across all conditions (**Mean ± SD** for 3-seed fine-tuning; single seed `42` for frozen-backbone ablations; **OSCC = positive class**). Exact values are read directly from [`outputs/metrics/results_all_conditions.csv`](outputs/metrics/results_all_conditions.csv):

| Model | Magnification | Mode | Runs | Accuracy | Precision | Recall (Sens.) | Specificity | OSCC-F1 | Normal-F1 | Macro-F1 | ROC-AUC |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 | 100× | finetune | 3 | 0.9662 ± 0.0073 | 0.9900 ± 0.0172 | 0.9697 ± 0.0152 | 0.9487 ± 0.0888 | 0.9796 ± 0.0044 | 0.9017 ± 0.0247 | 0.9407 ± 0.0144 | 0.9926 ± 0.0029 |
| ResNet50 | 400× | finetune | 3 | 0.9076 ± 0.0468 | 0.9355 ± 0.0267 | 0.9352 ± 0.0561 | 0.8391 ± 0.0718 | 0.9347 ± 0.0341 | 0.8407 ± 0.0761 | 0.8877 ± 0.0548 | 0.9644 ± 0.0209 |
| **EfficientNetB0** | **100×** | **finetune** | **3** | **0.9747 ± 0.0000** | **1.0000 ± 0.0000** | **0.9697 ± 0.0000** | **1.0000 ± 0.0000** | **0.9846 ± 0.0000** | **0.9286 ± 0.0000** | **0.9566 ± 0.0000** | **0.9984 ± 0.0018** |
| EfficientNetB0 | 400× | finetune | 3 | 0.9142 ± 0.0114 | 0.9280 ± 0.0061 | 0.9537 ± 0.0212 | 0.8161 ± 0.0199 | 0.9406 ± 0.0087 | 0.8455 ± 0.0158 | 0.8930 ± 0.0122 | 0.9729 ± 0.0135 |
| ResNet50 | 100× | frozen | 1 | 0.7595 | 0.9434 | 0.7576 | 0.7692 | 0.8403 | 0.5128 | 0.6766 | 0.8706 |
| EfficientNetB0 | 100× | frozen | 1 | 0.8354 | 0.9206 | 0.8788 | 0.6154 | 0.8992 | 0.5517 | 0.7255 | 0.9044 |

### Visual Results Summary

![Held-Out Test Performance Comparison: Magnification Effect & Frozen-Backbone Ablation](outputs/figures/performance_comparison_test.png)
*Figure 1: Held-out test performance across magnifications and architectures (3-seed Mean ± SD, upper error bars bounded at 1.0) and full fine-tuning vs. frozen-backbone ablation at 100×.*

<table>
  <tr>
    <td width="54%" align="center">
      <img src="outputs/figures/confusion_matrices_test.png" alt="Held-Out Test Confusion Matrices (seed=42)" />
      <br /><sub><em>Figure 2: Held-out test confusion matrices across primary conditions (seed=42).</em></sub>
    </td>
    <td width="46%" align="center">
      <img src="outputs/figures/roc_curves_test.png" alt="Held-Out Test ROC Curves (seed=42)" />
      <br /><sub><em>Figure 3: Combined held-out test ROC curves (seed=42).</em></sub>
    </td>
  </tr>
</table>

<details>
  <summary><strong>View Dual-Axis Training &amp; Validation Learning Curves (seed=42)</strong></summary>
  <br />
  <img src="outputs/figures/training_curves_seed42.png" alt="Dual-Axis Training and Validation Curves (seed=42)" />
  <br /><sub><em>Figure 4: Training/validation cross-entropy loss (left axis) and macro-F1 (right axis) across epochs until early stopping (patience=7).</em></sub>
</details>

## Concise Answers to Research Questions (RQ1–RQ3)

- **RQ1 — Magnification Effect (100× vs. 400×):** Lower magnification (**100×**) substantially outperforms **400×** across every metric for both fine-tuned architectures. Moving from 100× to 400× decreases Accuracy (`0.9662 → 0.9076` for ResNet50; `0.9747 → 0.9142` for EfficientNetB0), Macro-F1 (`0.9407 → 0.8877`; `0.9566 → 0.8930`), ROC-AUC (`0.9926 → 0.9644`; `0.9984 → 0.9729`), and especially Specificity (`0.9487 → 0.8391`; `1.0000 → 0.8161`). Broader tissue-level architectural context at 100× provides stronger Normal vs. OSCC discrimination than narrower high-magnification fields at 400×.
- **RQ2 — Architecture × Magnification Interaction:** Both CNN architectures exhibit the same directional magnification effect (`400× − 100×` is negative across all 8 metrics in [`outputs/metrics/rq2_magnification_delta.csv`](outputs/metrics/rq2_magnification_delta.csv)), with modest metric-level differences in sensitivity. EfficientNetB0 shows a steeper drop at 400× in Specificity (`-0.1839` vs. `-0.1096` for ResNet50), Normal-F1 (`-0.0830` vs. `-0.0610`), and Macro-F1 (`-0.0635` vs. `-0.0529`), whereas ResNet50 experiences a larger drop in Recall (`-0.0345` vs. `-0.0160`), a slightly larger ROC-AUC drop (`-0.0282` vs. `-0.0256`), and markedly higher cross-seed variance at 400× (Macro-F1 SD `± 0.0548` vs. `± 0.0122`). Across both magnifications and the frozen ablation, EfficientNetB0 consistently exceeds ResNet50.
- **RQ3 — Best Balanced Configuration:** **Full fine-tuned EfficientNetB0 at 100×** delivers the highest and most balanced performance across all three seeds, achieving Accuracy `0.9747 ± 0.0000`, Precision `1.0000 ± 0.0000`, Recall (Sensitivity) `0.9697 ± 0.0000`, Specificity `1.0000 ± 0.0000`, Macro-F1 `0.9566 ± 0.0000`, and ROC-AUC `0.9984 ± 0.0018` (`TN=13`, `FP=0`, `FN=2`, `TP=64` in every seed). Full fine-tuning is critical: freezing the pretrained backbone at 100× reduces Macro-F1 by `0.2311` for EfficientNetB0 (`0.9566 → 0.7255`) and `0.2641` for ResNet50 (`0.9407 → 0.6766`).

## Methodology

```mermaid
flowchart LR
    A["Raw Dataset (1,224 images)"] --> B["MD5 Audit & Quarantine (-30)"]
    B --> C["Clean Dataset (1,194 images)"]
    C --> D["Stratified 70/15/15 Splits (100x & 400x)"]
    D --> E["14 Training Runs (ResNet50 & EfficientNetB0)"]
    E --> F["Held-Out Test Evaluation & 300-DPI Figures"]
```

The implemented workflow is organized into four notebooks executed in numerical order on Google Colab:

1. `01_Dataset_Audit.ipynb` — Audit raw images with exact MD5 hashing, quarantine excluded copies, and generate fixed stratified 70/15/15 splits.
2. `02_Data_Preparation.ipynb` — Sync validated clean split images to fast local Colab storage and run a DataLoader sanity check.
3. `03_Model_Training.ipynb` — Train ResNet50 and EfficientNetB0 (full fine-tuning across seeds `42`, `123`, `456`, plus seed-42 frozen-backbone ablations at 100×) and log histories, checkpoints, and `training_metadata.json`.
4. `04_Evaluation.ipynb` — Evaluate all 14 best-validation checkpoints on the held-out test sets and export summary tables and 300-DPI figures.

Training defaults: 30 max epochs, batch size 16, AdamW (`lr=1e-4`, `weight_decay=1e-4`), weighted cross-entropy loss (computed from `train` only), and early-stopping patience 7 based on validation Macro-F1. Held-out test data is never used for training, checkpoint selection, or early stopping.

## Runtime

The notebooks are configured for **Google Colab** (GPU runtime with Google Drive mounting) using the Colab-provided PyTorch and Torchvision builds. Platform-independent Python dependencies are listed in `requirements.txt`.

## Repository Structure

```text
OSCC-Magnification-Study/
├── data/
│   ├── raw/
│   └── quarantine_duplicates/
│       ├── remove_label_conflict/
│       └── remove_same_class_dup/
├── notebooks/
│   ├── 01_Dataset_Audit.ipynb
│   ├── 02_Data_Preparation.ipynb
│   ├── 03_Model_Training.ipynb
│   └── 04_Evaluation.ipynb
├── outputs/
│   ├── dataset_audit/
│   ├── figures/
│   ├── metrics/
│   ├── models/
│   └── README.md
├── paper/
├── src/
│   └── oscc_study/
│       ├── __init__.py
│       ├── dataset_audit.py
│       ├── data_pipeline.py
│       ├── evaluation.py
│       ├── paths.py
│       └── training.py
├── LICENSE
├── requirements.txt
├── .gitignore
└── README.md
```

See [outputs/README.md](outputs/README.md) for the complete technical results guide, RQ2 magnification deltas, individual 14-run breakdown, and figure descriptions.

## Dataset Citation

Rahman, T. Y., Mahanta, L. B., Das, A. K., & Sarma, J. D. (2023).
Histopathological imaging database for Oral Cancer analysis.
Mendeley Data, Version 2.
https://doi.org/10.17632/ftmp4cvtmb.2

## License

The source code in this repository is licensed under the [MIT License](LICENSE). The histopathological image dataset is governed separately by its original terms of use on [Mendeley Data](https://doi.org/10.17632/ftmp4cvtmb.2).
