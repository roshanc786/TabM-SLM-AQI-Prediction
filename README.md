# SLM-Based Framework for Imputation and Prediction (Regression)

## Project Overview
This project builds a machine learning framework for predicting **Air Quality Index (AQI)**
using **FT-Transformer (Small Language Model for tabular data)**.

It compares two imputation approaches:
- **Traditional Imputation** — Mean / Median / KNN
- **SLM-Based Imputation** — RandomForest predicts each missing feature column

---

## Folder Structure

```
SLM_AQI_Project/
│
├── data/
│   ├── raw/                  # Original unmodified CSV datasets
│   │   ├── city_day.csv
│   │   ├── AP001.csv
│   │   └── PRSA_Data_Aotizhongxin.csv
│   │
│   └── processed/            # Cleaned & imputed datasets (auto-saved by notebook)
│       ├── city_day_median_imputed.csv
│       ├── city_day_slm_imputed.csv
│       └── train_test_splits/
│
├── notebooks/
│   └── project.ipynb         # Main experiment notebook
│
├── models/                   # Saved model weights (.pt files)
│   ├── ft_transformer_median.pt
│   └── ft_transformer_slm.pt
│
├── results/                  # Output CSVs and plots
│   ├── ft_transformer_results.csv
│   ├── eda_plots.png
│   ├── training_curves.png
│   ├── pred_vs_actual.png
│   ├── ablation_study.png
│   ├── shap_summary.png
│   └── final_comparison.png
│
├── logs/                     # Training logs
│   └── training_log.txt
│
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Datasets
| File | Source | Description |
|------|--------|-------------|
| city_day.csv | Kaggle | India city-wise daily AQI with pollutants |
| AP001.csv | Kaggle | Large air quality sensor readings |
| PRSA_Data_Aotizhongxin.csv | Kaggle | Beijing multi-site air quality data |

Place all raw CSV files inside `data/raw/` before running the notebook.

---

## Model: FT-Transformer
- **FeatureTokenizer** — Each scalar feature projected to d_model-dim token
- **CLS Token** — Learnable classification token prepended
- **TransformerEncoder** — Multi-head self-attention layers
- **Regression Head** — Linear → ReLU → Dropout → Linear → AQI prediction

---

## Metrics
| Metric | Description |
|--------|-------------|
| RMSE | Root Mean Squared Error (lower is better) |
| MAE  | Mean Absolute Error (lower is better) |
| R²   | Coefficient of Determination (higher is better) |

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Place datasets in data/raw/

# 3. Open and run the notebook
jupyter notebook notebooks/project.ipynb
```

---

## Results Summary
After running the notebook, results are saved in `results/` folder:
- `ft_transformer_results.csv` — RMSE, MAE, R² for all experiments
- All plots (training curves, predicted vs actual, ablation, SHAP)
