
# OSCC Histopathological Image Classification: Magnification Study

## Project Overview

This project investigates the effect of microscopic magnification levels (100× and 400×) on deep learning performance in classifying Oral Squamous Cell Carcinoma (OSCC) and normal oral tissue using histopathological images.

The study focuses on comparing model performance across different magnification levels and evaluating the influence of image resolution and tissue detail on classification results.

## Research Questions

- RQ1: How does magnification level (100× vs. 400×) affect classification performance?
- RQ2: Does the effect of magnification vary between different CNN architectures?
- RQ3: Which experimental configuration provides the most balanced classification performance?

## Dataset

The study uses the following public dataset:

**Histopathological Imaging Database for Oral Cancer Analysis**

- Dataset: Mendeley Data, Version 2
- DOI: 10.17632/ftmp4cvtmb.2
- Total images: 1,224

### Dataset Distribution

| Magnification | Normal | OSCC | Total |
|---|---:|---:|---:|
| 100× | 89 | 439 | 528 |
| 400× | 201 | 495 | 696 |

Dataset source:
https://data.mendeley.com/datasets/ftmp4cvtmb/2

## Dataset Hygiene & Split Summary

Exact MD5 auditing removes all 28 images belonging to 14 cross-class label
conflicts and the two extra same-class duplicate copies. This leaves 1,194
clean images. Excluded copies are placed under `data/quarantine_duplicates/`;
the original files under `data/raw/` are not modified.

| Magnification | Normal | OSCC | Total | Train | Val | Test |
|---|---:|---:|---:|---:|---:|---:|
| 100x | 85 | 436 | 521 | 364 | 78 | 79 |
| 400x | 190 | 483 | 673 | 471 | 101 | 101 |

Splits are generated separately by magnification using stratified 70/15/15
splits with `random_state=42`. Class weights are computed from training data
only. Random flips and rotations are applied only to training images;
validation and test use deterministic resize and ImageNet normalization.
All split rows are validated to reference strictly `data/raw/` with zero
MD5 or path overlap across splits or magnifications.

## Methodology

The implemented workflow is organized into four notebooks:

1. Audit raw images and identify exact duplicates or label conflicts
2. Create fixed stratified train/validation/test splits and prepare local copies
3. Train the selected models and save checkpoints and training histories
4. Evaluate held-out test performance and generate summary figures

Training defaults are 30
epochs, batch size 16, AdamW learning rate `1e-4`, weight decay `1e-4`, and
early-stopping patience 7 based on validation macro F1.

Once training has started, do not rerun split generation:
`create_stratified_splits` loads existing split files by default. Pass
`overwrite=True` only when intentionally regenerating splits for a new
experiment.

## Models

Implemented architectures:

- ResNet50
- EfficientNetB0

## Evaluation Metrics

Training histories record loss, accuracy, and macro F1 for the training and
validation sets, while `outputs/metrics/training_metadata.json` records
per-run hyperparameters, split checksums, class weights, and runtime versions.
The evaluation pipeline reports held-out test metrics across
the three full-fine-tuning seeds (42, 123, and 456); two seed-42
frozen-backbone runs are reported separately.

The test-set metrics are:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- Macro F1-score
- ROC-AUC

Confusion matrices and ROC curves will also be used for analysis.
Report the full-fine-tuning results across seeds 42, 123, and 456 as mean ±
standard deviation, with OSCC as the positive class. Test data is not used for
checkpoint selection or early stopping; validation macro F1 is used for both.

## Runtime

The notebooks are configured for Google Colab (GPU + Google Drive mounting) as
the primary training runtime and also auto-resolve local Windows/VS Code paths
for offline auditing, code checks, and testing. Use the Colab-provided PyTorch
and Torchvision builds (or install platform-specific builds locally); these
hardware-dependent packages are intentionally omitted from `requirements.txt`.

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
├── src/
│   └── oscc_study/
│       ├── __init__.py
│       ├── dataset_audit.py
│       ├── data_pipeline.py
│       ├── paths.py
│       ├── evaluation.py
│       └── training.py
├── outputs/
│   ├── dataset_audit/
│   ├── figures/
│   ├── metrics/
│   └── models/
├── paper/
├── requirements.txt
├── .gitignore
└── README.md
```

Run the notebooks in numerical order in Google Colab. Notebook 01 writes the
audit CSV and creates splits only when they are absent. Do not rerun split
generation after training starts.
Reusable data and training logic is maintained in `src/oscc_study/`.

## Project Status

Dataset auditing, split generation, data loading, training, and held-out
evaluation are implemented. Re-run the pipeline to recreate fresh outputs
before reporting final results; the research write-up remains in progress.

## Dataset Citation

Rahman, T. Y., Mahanta, L. B., Das, A. K., & Sarma, J. D. (2023).
Histopathological imaging database for Oral Cancer analysis.
Mendeley Data, Version 2.
https://doi.org/10.17632/ftmp4cvtmb.2

## License

The license for the source code and the terms of use for the dataset will be specified separately.
