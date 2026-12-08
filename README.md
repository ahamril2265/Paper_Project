# Household electricity load forecasting: gradient boosting, deep learning and peak-aware training

Code and results for the revised manuscript (revision of an IAES IJ-AI submission; the reviewer
comments are in `revision/reviewer_comments_ijai.md`).

Author: Ahamed Rilwan Mohaaideen, Department of Electrical and Electronics Engineering, Kumaraguru College of Technology, Coimbatore, India. [TODO: ORCID]

The study compares ten forecasters (naive, seasonal naive, random forest, LightGBM, XGBoost,
CatBoost, GRU, LSTM, TCN and a small PatchTST-style Transformer) for household load forecasting
1, 3, 6 and 24 hours ahead. It also tests peak-aware training objectives (quantile, asymmetric and
peak-weighted losses) that reduce the systematic under-prediction of demand peaks.

Every number in the manuscript comes from the scripts below. Nothing is estimated.

## Data

UCI *Individual Household Electric Power Consumption* (Hebrail and Berard, 2006,
doi:10.24432/C58K54). This is the full file: 2,075,259 minute rows, 16 Dec 2006 to 26 Nov 2010.

```bash
cd src
../.venv/Scripts/python.exe download_data.py
```

The script checks the file. The expected SHA-256 is
`4259c9d7ece5dbee9ab8d53682baac68d791c864f0f64a52b4043cb3b90894b7`. The raw file is not
committed (`datasets/raw/` is in `.gitignore`).

## Environments

Results were produced with Python 3.13.14 on Windows 11 (10.0.26300). The hardware was an Intel
Core Ultra 9 275HX (24 logical CPUs), 31.4 GB RAM and an NVIDIA GeForce RTX 5070 Ti Laptop GPU
(12 GB).

| Environment | Used for | Install |
|---|---|---|
| `.venv` | Stages 1-2 (CPU) | `pip install -r requirements.txt` (torch CPU build, see file) |
| `.venv-gpu` | Stages 3-6 (neural models on CUDA 12.8) | see `requirements-gpu.txt` |

The two environments use different PyTorch versions (2.15.0 CPU and 2.11.0+cu128). The GRU
baseline gave the same validation MAE in both (0.3604 vs 0.3607 kW).

## Pipeline (leakage-free)

`src/pipeline.py`, shared by every stage:

1. Load the minutes and regrid them to a complete minute index.
2. Compute hourly means. An hour with fewer than 30 observed minutes is set to missing.
3. Split chronologically 70/15/15 (train / validation / test), **before** imputation.
4. Forward-fill causally inside each split, seeded only by earlier data.
5. Build calendar features: hour, day-of-week and month (sin/cos), a weekend flag, and French
   public holidays.
6. Fit scalers on training rows only.

Imputed hours can appear as inputs but are never used as targets.

## Scripts (run from `src/`)

| Script | Stage | Output |
|---|---|---|
| `download_data.py` | data | `datasets/raw/` |
| `stage1.py` | audit, input-window test, tree input representation | `results/stage1/` |
| `stage2.py` | equal-budget Optuna tuning (50 TPE trials per model) | `results/stage2/` |
| `stage3.py` | peak-aware objectives for LightGBM and GRU | `results/stage3/` |
| `stage4.py` | test set at 1/3/6/24 h, DM tests, load regimes, rolling origin, data scaling, resolution | `results/stage4/` |
| `stage5.py` | SHAP (LightGBM), permutation importance, feature ablation | `results/stage5/`, `results/figures/` |
| `timing.py` | controlled timing protocol (CPU and GPU) | `results/stage6/` |
| `refit_study.py` | second dataset: REFIT Houses 1-5 (Zenodo 5063428, CC BY 4.0), same protocol, 1 h and 24 h | `results/refit/house{N}/` |
| `save_splits.py` | exact target timestamps of every split | `results/splits/` |
| `dm_tests.py` | standalone Diebold-Mariano tests on saved predictions | console |
| `make_figures.py` | manuscript figures (300 dpi) from saved results | `results/figures/` |
| `build_manuscript.py` | Word manuscript on the IJ-AI template; all tables computed from result files | `revision/Manuscript_IJAI.docx`, `manuscript_numbers.json` |
| `build_response.py` | point-by-point response to reviewers | `revision/Response_to_Reviewers.docx` |

For example:

```bash
cd src
../.venv/Scripts/python.exe stage1.py
../.venv/Scripts/python.exe stage2.py --trials 50
../.venv-gpu/Scripts/python.exe stage3.py
../.venv-gpu/Scripts/python.exe stage4.py
../.venv-gpu/Scripts/python.exe stage5.py
FORECAST_DEVICE=cpu  ../.venv-gpu/Scripts/python.exe timing.py
FORECAST_DEVICE=cuda ../.venv-gpu/Scripts/python.exe timing.py
../.venv/Scripts/python.exe save_splits.py
../.venv/Scripts/python.exe dm_tests.py --h 1 --a LightGBM --b GRU
```

Every stage writes its configuration, library versions, seeds and wall-clock timings to a
`run_log.json` (or to the result file itself).

The random seeds are:

- Optuna TPE sampler: 0.
- Final fits: seeds 0, 1 and 2.
- Rolling origin: seed 0.

## Legacy code

`src/preprocess.py`, `models.py`, `train.py`, `experiments.py`, `make_plots.py`,
`make_comparison_plots.py`, `run.bat` and `run.sh` belong to the original submission. That
version used a truncated 1,048,575-row copy of the data, imputed before splitting and had no
tuning. Its results are superseded and must not be cited. The `phase_*` folders are the original
planning notes.
