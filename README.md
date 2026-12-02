# Water Potability Prediction — Water Quality Dataset
An ML notebook, with a full 30-cell EDA,
model training and validation.
Training and results are identical to the checked baseline (same group-mean
imputation, same 75/25 split with seed 42, same SMOTE balancing and
StandardScaler, same six-model comparison and GridSearchCV over
n_estimators, same final GradientBoosting (n_estimators=300) and Bagging
(n_estimators=80)). Only the variable names were renamed consistently
throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new
models were added and nothing in the training pipeline was changed.
- **Dataset:** Water Quality — 3,276 samples, 9 chemical features, target `Potability` (0 = not potable, 1,998; 1 = potable, 1,278)
- **Notebook:** `water-potability-76.ipynb` (44 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=819, seed 42)
The verified GradientBoosting result matches the ~76% figure (accuracy 0.7631, F1 macro 0.7573). The H2O AutoML step could not be run here (no H2O/Java in this environment), so its 80% figure is not verified in this run.
| Model | Accuracy | Balanced accuracy | F1 (macro) | ROC-AUC |
|---|---|---|---|---|
| GradientBoosting | **0.7631** | 0.7715 | 0.7573 | 0.8721 |
| Bagging | 0.7473 | 0.7416 | 0.7362 | — |
Per class, GradientBoosting: not potable (0): 0.86/0.74/0.79; potable (1): 0.65/0.81/0.72. Confusion matrix (test, n=819): [[376, 134], [60, 249]].
5-fold CV (training set, GradientBoosting): mean **0.7550**, std 0.0100; fold scores 0.7399, 0.7714, 0.7563, 0.7546, 0.7529. Six-model CV: Bagging 0.7440, GradientBoosting 0.7423, Decision Tree 0.7147, AdaBoost 0.6875, KNN 0.6354, Extra Tree 0.5847. Grid search best: GradientBoosting n_estimators=700 (CV 0.7594), Bagging n_estimators=100 (CV 0.7749) — the final models use 300/80 as the baseline does. Strongest features: Sulfate 0.4125, ph 0.2583. Majority-class baseline: 0.6227.
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Ranked correlation with target](outputs/figures/eda25_feature_target_corr.png)
![Confusion matrix](outputs/figures/confusion_matrix.png)
![Feature importance](outputs/figures/feature_importance.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `water-potability-76.ipynb` — clean notebook: 44 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30),
GradientBoosting and Bagging training, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/water_potability.csv` — dataset (3,276 rows)
- `outputs/figures/` — 29 PNG charts
- `outputs/tables/` — 23 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 44-water-potability-76
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
water-potability-76.ipynb \
--output water-potability-76.ipynb \
--ExecutePreprocessor.timeout=1200
```
Runs in roughly half an hour, most of it the GridSearchCV step, and regenerates `outputs/figures/` and `outputs/tables/`.
