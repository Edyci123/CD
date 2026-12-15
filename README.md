# Detecting Breast Cancer Lymph Node Metastases in Histopathology Patches

**Authors:** Eduard Bicu, Mihnea Zamfir. Data Science in Medicine (DSM), Faculty of Automatic Control and Computers, POLITEHNICA Bucharest.

Binary classification of 96×96 H&E patches from PatchCamelyon (PCam) as metastatic tumour or normal tissue.

## M2: Dataset and baseline results

The report is at `reports/m2/m2_report.pdf` (its source is `m2_report.tex`).

| Baseline | Test AUC [95% CI] | Accuracy | Recall | Specificity | F1 |
|---|---|---|---|---|---|
| Colour-only logistic regression (58 features) | 0.870 [0.867, 0.874] | 0.794 | 0.760 | 0.829 | 0.787 |
| ResNet-18, ImageNet-pretrained (epoch 4 of 10) | 0.928 [0.925, 0.931] | 0.844 | 0.732 | 0.955 | 0.824 |

## M3: Own contribution (stain robustness, unseen hospital, label budget)

The report is at `reports/m3/m3_report.pdf` (source `m3_report.tex`; all numbers in `reports/m3/results.json`).

| Model (ImageNet init unless noted) | Clean test AUC [95% CI] | + D4 TTA | Worst shift (HSV level 4) |
|---|---|---|---|
| Geometric aug. (M2 baseline, seed 0 / 1) | 0.931 / 0.948 | 0.937 / 0.955 | 0.613 / 0.696 |
| + HED/HSV colour aug. (seed 0 / 1) | 0.950 / 0.952 | 0.958 / 0.958 | 0.918 / 0.922 |
| Trained on RUMC only, tested on unseen UMCU: geometric / + colour | 0.506 / 0.928 | | |
| From scratch, 100% labels / ImageNet, 10% labels | 0.876 / 0.921 | 0.883 / 0.933 | |

To reproduce, run `colab_m3.ipynb` in Colab (Runtime → Run all, T4 GPU, about 2 h; resumable after a disconnect). It trains the runs below, evaluates them, and copies tables and figures to `MyDrive/DSM_PCam/m3_results`.

| Run | Question | Change from the M2 baseline |
|---|---|---|
| `rq1_color_s0`, `rq1_color_s1` (+ `rq1_geo_s1`) | RQ1: does stain-aware colour augmentation buy robustness? | `--aug geo+color` (HED + HSV jitter) |
| `hosp_rumc_geo`, `hosp_rumc_color` | Real shift: a hospital the model never saw | train and select on RUMC only; test on every UMCU patch |
| `rq2_{pre,scr}_{10,25}`, `rq2_scr_100` | RQ2: ImageNet vs. scratch with 10/25/100% labels | `--scratch`, `--label-frac`, equal step budget (`--steps 10240`) |

Every model is scored on the clean test set (also with 8-fold dihedral test-time augmentation), on 12 shifted copies of the test set (`pcam/shifts.py`: HED stain amount, HSV, and stain colour, which no augmentation produces, each at 4 levels), and with a threshold chosen on validation for 90% sensitivity. Confidence intervals and paired tests use a bootstrap over slides.

## Layout

| Path | What it is |
|---|---|
| `eda.py` | Dataset audit: splits, slide and hospital provenance, duplicates, train/test leakage, stain statistics, figures, and the colour-only baseline. Writes to `reports/m2/`. |
| `train.py` | ResNet-18 training. The checkpoint is chosen by validation AUC and the test set is evaluated once. The M3 variants are flags (`--scratch`, `--label-frac`, `--aug`, `--steps`, `--train-centre`, `--val-centre`). |
| `evaluate.py` | M3 inference on trained runs: clean, test-time augmentation, stain shifts, unseen hospital. |
| `analyze_m3.py` | M3 tables, slide-bootstrap statistics and figures (`reports/m3/`). |
| `pcam/` | Data loading (GPU-resident on CUDA, memmap otherwise), augmentation (geometric, HED, HSV), stain shifts, metrics, model. |
| `colab_m3.ipynb` | Colab runner for all of M3. |
| `colab_m2.ipynb` | Colab runner: downloads PCam with MD5 checks, trains, plots. |
| `reports/m2/` | Report, figures, `dataset_stats.json`, and the ResNet-18 run (`resnet18/`: config, per-epoch history, test metrics). |

## Reproduce

1. **Data:** put the PCam HDF5 files and the `*_meta.csv` files ([Zenodo 2546921](https://zenodo.org/records/2546921)) in `data/`. The Colab notebook downloads the HDF5 files itself.
2. **Dataset audit and colour baseline (CPU, about 5 min):** `python eda.py`
3. **ResNet-18 (GPU, about 10 min on a Colab T4):** `python train.py --name m2_baseline --amp`, or open `colab_m2.ipynb` in Colab and choose Run all.

Dependencies are listed in `requirements.txt`, with exact versions in `requirements.lock.txt`.
