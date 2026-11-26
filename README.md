# EV Battery RUL Prediction

Regression project: predict the **Remaining Useful Life (RUL)** of a lithium-ion battery, in cycles, from its cycling data.
`RUL = true cycle life - current cycle`. End of life = discharge capacity falls to 0.88 Ah (80% of 1.1 Ah).

**Data:** Severson et al., *Nature Energy* 2019 (A123 LFP/graphite cells, 3 batches, 140 cells).
After cleaning: **128 batteries**, **10,273 samples** (every 10 cycles from cycle 20), **35 features** (26 used for modelling).

## Results

| Model (5-fold GroupKFold on 102 dev batteries) | RMSE | MAE | R² |
|---|---|---|---|
| Baseline (median) | 391.1 | 287.4 | -0.05 |
| Ridge | 192.2 | 138.3 | 0.74 |
| Random Forest | 146.7 | 82.4 | 0.84 |
| Gradient Boosting | 136.1 | 81.2 | 0.86 |
| XGBoost | 130.5 | 78.6 | 0.87 |
| SVR | 129.6 | 85.4 | 0.87 |
| **Ensemble SVR + XGBoost (final)** | **123.9** | **77.9** | **0.88** |

**Test set (26 unseen batteries, evaluated only after the model was final): RMSE 86.4, MAE 62.0, R² 0.96** (baseline RMSE 441.7).

## Notebooks

| Notebook | What it does |
|---|---|
| `01_eda_and_cleaning` | Checks the raw data, flags bad rows, joins 5 batteries tested across two batches |
| `02_feature_extraction` | Builds the sample table, RUL target and 35 features (no future information) |
| `03_feature_eda` | Splits train/test **by battery**, checks the features, selects 26 |
| `04_modelling` | Cross-validation setup and baseline |
| `05` - `09` | Linear/Ridge, Random Forest, SVR, Gradient Boosting, XGBoost (tuned with the same CV) |
| `10_final_comparison` | Model comparison, ensemble, checks, final test, saved model |

`model_utils.py` gives every model notebook the same data, folds and scoring.

## Run it

```
pip install -r requirements.txt
jupyter notebook
```

- Notebooks **04-10** only need the files in `outputs/` (included here), so they run as they are.
- Notebooks **01-03** also need the converted data in `csv/`, which is **not included** (about 19 GB with the original `.mat` files).
  Get the original `.mat` files from the paper's data release, then run `mat_to_csv.py` and `metadata_to_json.py`.
- The trained final model is `outputs/final_model.joblib` (`outputs/final_model_info.json` lists its features and library versions).

## Limitations

- Errors grow with the amount of life left: very long-life batteries are underestimated.
- Batteries unlike the training ones are hard (one test battery lived 148 cycles; the shortest training battery lived 335).
- Only 128 batteries of one cell type, so results may not transfer to other batteries.
- The test score is better than the cross-validation score; the reason is not proven. Cross-validation is the more cautious estimate.
- Features, settings and the ensemble were chosen on the same dev batteries, so the CV scores are slightly optimistic.
