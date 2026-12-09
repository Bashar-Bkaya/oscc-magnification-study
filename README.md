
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

The distribution above describes the published raw dataset. Excluded copies
are stored separately in `data/quarantine_duplicates` and must not be included
in train/validation/test splits. Check saved split paths before training to
ensure they refer only to `data/raw`.

## Methodology

The implemented workflow is organized into three notebooks:

1. Audit raw images and identify exact duplicates or label conflicts
2. Create fixed stratified train/validation/test splits and prepare local copies
3. Train the selected models and save checkpoints and training histories

Splits use a 70/15/15 ratio with random seed 42. Training defaults are 30
epochs, batch size 16, AdamW learning rate `1e-4`, weight decay `1e-4`, and
early-stopping patience 7 based on validation macro F1.

The intended clean split totals are 520 images for 100x and 673 for 400x.
Confirm every saved row refers to `data/raw` before treating the CSVs as clean.
Once training has started, do not rerun split generation:
`create_stratified_splits` loads existing split files by default. Pass
`overwrite=True` only when intentionally regenerating splits for a new
experiment.

## Models

Implemented architectures:

- ResNet50
- EfficientNetB0

## Evaluation Metrics

Training histories currently record loss, accuracy, and macro F1 for the
training and validation sets. Final held-out test evaluation is still pending.

The planned test-set metrics are:

- Accuracy
- Precision
- Recall (Sensitivity)
- Specificity
- Macro F1-score
- ROC-AUC

Confusion matrices and ROC curves will also be used for analysis.
Report the full-fine-tuning results across seeds 42, 123, and 456 as mean ±
standard deviation, with OSCC as the positive class.

## Runtime

The notebooks target Google Colab and require Google Drive mounting. Use the
Colab-provided PyTorch and Torchvision builds so the runtime can select
compatible CPU or GPU packages; these platform-specific packages are not
pinned in `requirements.txt`.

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
│   └── 03_Model_Training.ipynb
├── src/
│   └── oscc_study/
│       ├── __init__.py
│       ├── dataset_audit.py
│       ├── data_pipeline.py
│       ├── paths.py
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
audit CSV and, when split CSVs are absent, creates the fixed splits. Do not
rerun split generation after training starts.
Reusable data and training logic is maintained in `src/oscc_study/`.

## Project Status

Dataset auditing, split generation, data loading, and model training are
implemented. Held-out test evaluation, comparison figures, and the final
research write-up remain in progress.

## Dataset Citation

Rahman, T. Y., Mahanta, L. B., Das, A. K., & Sarma, J. D. (2023).
Histopathological imaging database for Oral Cancer analysis.
Mendeley Data, Version 2.
https://doi.org/10.17632/ftmp4cvtmb.2

## License

The license for the source code and the terms of use for the dataset will be specified separately.
