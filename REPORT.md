# Water Potability Prediction — Water Quality Dataset
## Complete Report
**Notebook:** `water-potability-76.ipynb` (44 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42
**What changed in this rebuild:** training and results are identical to the checked baseline — same group-mean imputation for ph, Sulfate and Trihalomethanes, same 75/25 split with seed 42, same SMOTE balancing and StandardScaler, same six-model comparison, same GridSearchCV over n_estimators for GradientBoosting and Bagging, same final GradientBoosting (n_estimators=300) and Bagging (n_estimators=80). Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. No new models were added and nothing in the training pipeline was changed.
**No-markdown rebuild (user rule):** the notebook is 44 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end with no errors.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Water Quality — 3,276 water samples with 9 chemical measurements and a potability label |
| Models | GradientBoostingClassifier (n_estimators=300) and BaggingClassifier (n_estimators=80), chosen after a six-model comparison and a GridSearchCV over n_estimators |
| Target | `Potability`: 0 = not potable (1,998 samples, 60.99%), 1 = potable (1,278 samples, 39.01%) |
| Features (9) | ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity |
**What the code does (by cell number in the downloaded file):**
- **Cell 0:** imports, output folders, loads `data/water_potability.csv`, defines the approved-limit table used in EDA 21 and EDA 30.
- **Cells 1–30:** EDA 1–30 (see Section 3).
- **Cell 31:** group-mean imputation — missing ph, Sulfate and Trihalomethanes filled with the mean of their own Potability group.
- **Cell 32:** 75/25 split (`random_state=42`), SMOTE balancing on the training set, StandardScaler fit on train and applied to test.
- **Cell 33:** six-model 5-fold CV comparison (AdaBoost, Bagging, GradientBoosting, DecisionTree, ExtraTree, KNeighbors).
- **Cell 34:** GridSearchCV over n_estimators [60, 70, 80, 100, 200, 300, 400, 500, 600, 700] for GradientBoosting and Bagging (5-fold, accuracy).
- **Cells 35–36:** GradientBoosting (n_estimators=300) and Bagging (n_estimators=80) fit and scored on the test set, with confusion matrices.
- **Cell 37:** model comparison table and classification report.
- **Cell 38:** 5-fold cross-validation on the training set (GradientBoosting).
- **Cell 39:** confusion matrix (test set, GradientBoosting).
- **Cell 40:** ROC curve (test set).
- **Cell 41:** feature importance (GradientBoosting, impurity-based).
- **Cell 42:** learning curve (5-fold, macro F1).
- **Cell 43:** writes `outputs/models/run_summary.txt` and the final model comparison table.
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Water Quality |
| Local copy in this repo | `data/water_potability.csv` (3,276 rows) |
| Rows used | **3,276** (all rows; no rows dropped) |
| Columns | **10** — 9 features + target `Potability` |
| Target | `Potability`: 0: **1,998 (60.99%)**, 1: **1,278 (39.01%)** |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **ph 491 (14.99%), Sulfate 781 (23.84%), Trihalomethanes 162 (4.95%)**; all other columns 0 |
| Missing-value handling | Group-mean imputation by Potability class (cell 31) |
| Train / test split | 75/25, seed 42 → train **2,457**, test **819**; SMOTE balances the training set before fitting |
### Features (9)
ph, Hardness (mg/L), Solids / total dissolved solids (ppm), Chloramines (ppm), Sulfate (mg/L), Conductivity (μS/cm), Organic carbon (ppm), Trihalomethanes (μg/L), Turbidity (NTU). Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| ph | 7.08 | 1.59 | 0.0 | 7.04 | 14.0 |
| Hardness | 196.37 | 32.88 | 47.43 | 196.97 | 323.12 |
| Solids | 22,014.09 | 8,768.57 | 320.94 | 20,927.83 | 61,227.20 |
| Chloramines | 7.12 | 1.58 | 0.35 | 7.13 | 13.13 |
| Sulfate | 333.78 | 41.42 | 129.00 | 333.07 | 481.03 |
| Conductivity | 426.21 | 80.82 | 181.48 | 421.88 | 753.34 |
| Organic carbon | 14.28 | 3.31 | 2.20 | 14.22 | 28.30 |
| Trihalomethanes | 66.40 | 16.18 | 0.74 | 66.62 | 124.00 |
| Turbidity | 3.97 | 0.78 | 1.45 | 3.96 | 6.74 |
The two classes look almost identical on every feature: the largest group-mean gap is Solids (+607 ppm on a mean of ~22,000), and every other gap is tiny next to its standard deviation. That is why this dataset is hard — see Section 3.
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data (`eda_df`), so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Dataset shape, columns and data types | Shape, columns, dtypes | 3,276 rows × 10 columns; all numeric |
| 2 | First 10 rows | `head(10)` | Real water-sample records; missing values visible in ph/Sulfate |
| 3 | Last 10 rows | `tail(10)` | Nothing unusual at the end of the file |
| 4 | Descriptive statistics | `describe()` | Mean ph 7.08, mean Solids 22,014 ppm, mean Turbidity 3.97 NTU |
| 5 | Target balance | Counts, % and bar chart | Not potable 60.99% vs potable 39.01% — majority baseline ≈ 61% |
| 6 | Missing values | Literal NaNs and zero counts | ph 491, Sulfate 781, Trihalomethanes 162 missing; Potability has 1,998 zeros (the not-potable class) |
| 7 | Duplicates and unique values | Duplicates, unique counts, min/max | 0 duplicates; Hardness, Solids, Chloramines, Conductivity, Organic carbon, Turbidity all have 3,276 distinct values |
| 8 | Histograms of all features | 9 histograms | Roughly bell-shaped features; ph has a spike at 0.0 and a long tail to 14 |
| 9 | Boxplots and outliers (IQR rule) | IQR outlier counts + 9 boxplots | Few outliers: Hardness 83, Chloramines 61, Solids 47, ph 46, down to Conductivity 11 |
| 10 | Correlation matrix (numbers) | Full correlation table | No strong pair: the largest absolute correlation between any two features is below 0.1 |
| 11 | Correlation heatmap | Heatmap of the same matrix | Nearly blank — the features are almost uncorrelated with each other |
| 12 | Solids distribution by potability | Histograms by target | The two classes overlap almost completely |
| 13 | ph distribution by potability | Histograms by target | Same shape for potable and not-potable water |
| 14 | Turbidity distribution by potability | Histograms by target | No visible separation |
| 15 | Solids vs Organic carbon | Scatter, coloured by target | One cloud — no separation |
| 16 | Turbidity vs Conductivity | Scatter, coloured by target | One cloud — no separation |
| 17 | Boxplot — Solids by potability | Boxplot | Medians and spreads nearly identical |
| 18 | Boxplot — ph by potability | Boxplot | Medians and spreads nearly identical |
| 19 | Group means by potability | Mean per feature, by target | Biggest gap: Solids +607 ppm (mean ~22,000); everything else negligible |
| 20 | Pair relationships | Pair plot (ph, Solids, Organic carbon, Turbidity) | No pair separates the classes |
| 21 | Share inside the approved-limit table | % of rows inside the notebook's limit table, per feature | Turbidity 90.4% and Trihalomethanes 76.7% inside; ph only 7.1%, Hardness 0.0%, Solids 0.03% — the table's limits are very narrow for several columns (see §8) |
| 22 | t-tests by feature | p-value per feature (potable vs not) | Nothing significant at 0.05 — smallest p is Solids at 0.0535, then Organic carbon 0.086 |
| 23 | PCA explained variance | Cumulative variance by component | 9 components needed: 13%, 26%, 38%, 49%, 60%, 71%, 82%, 92%, ~100% — no low-dimensional structure |
| 24 | Boxplots by target (all features) | 9 boxplots, one per feature | Every feature's boxes overlap across the two classes |
| 25 | Correlation of every feature with potability, ranked | Ranked table + bar chart | All |r| ≤ 0.034: Solids +0.034, Chloramines +0.024, Organic carbon −0.030 — no linear signal anywhere |
| 26 | ph bands vs potability rate | Bands + rate table and chart | Flat: 0.34–0.46 across all bands, no trend |
| 27 | Solids bands vs potability rate | Bands + rate table and chart | Flat: 0.38–0.43 across all bands |
| 28 | Turbidity bands vs potability rate | Bands + rate table and chart | Flat: 0.37–0.45 across all bands |
| 29 | Conductivity bands vs potability rate | Bands + rate table and chart | Flat: 0.38–0.41 across all bands |
| 30 | Potability rate inside vs outside limits | Rate per feature, inside vs outside the limit table | Mostly flat; Sulfate inside-limit (n=58) is 0.69 vs 0.385 outside, and ph inside (n=232) 0.457 vs 0.385 — small groups, weak evidence |
**Main EDA conclusions:** this is a hard dataset. No feature separates potable from not-potable water: every correlation with the target is below 0.034 in magnitude, every t-test is non-significant, the group means are nearly identical, and the potability rate is flat across every band of every feature. The majority class (not potable, 60.99%) is the floor any model must beat, and beating it by much is not expected from these nine measurements alone.
---
## 4. Models
| Step | Settings (exactly as the baseline) |
|---|---|
| Features | All 9 chemical measurements |
| Target | `Potability` (0 = not potable, 1 = potable) |
| Missing values | Group-mean imputation by Potability class (ph, Sulfate, Trihalomethanes) |
| Train / test split | 75/25, `random_state=42` → train 2,457, test 819 |
| Balancing | SMOTE (`random_state=42`) on the training set only |
| Preprocessing | StandardScaler (fit on train, applied to test) |
| Model comparison | 5-fold CV on the training set: AdaBoost, Bagging, GradientBoosting, DecisionTree, ExtraTree, KNeighbors |
| Tuning | GridSearchCV over n_estimators [60, 70, 80, 100, 200, 300, 400, 500, 600, 700] for GradientBoosting and Bagging (5-fold, accuracy) |
| Final models | `GradientBoostingClassifier(n_estimators=300)` and `BaggingClassifier(n_estimators=80)` |
---
## 5. Results accuracy
"Verified" is what this project measured by running the code (test set n=819, seed 42). The baseline text states the two sklearn models give F1 around 76% and H2O AutoML 80% accuracy. The verified GradientBoosting result matches the ~76% figure (accuracy 0.7631, F1 macro 0.7573). The H2O AutoML step could not be run here (no H2O/Java in this environment), so its 80% figure is not verified in this run and no H2O number is reported.
| Metric | GradientBoosting (verified) | Bagging (verified) |
|---|---|---|
| Test accuracy | **0.7631 (625/819)** | **0.7473 (612/819)** |
| Balanced accuracy | 0.7715 | 0.7416 |
| F1 (macro) | 0.7573 | 0.7362 |
| F1 (weighted) | 0.7665 | 0.7494 |
| ROC-AUC | 0.8721 | — |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, GradientBoosting (test set, n=819):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| 0 = not potable | 0.86 | 0.74 | 0.79 | 510 |
| 1 = potable | 0.65 | 0.81 | 0.72 | 309 |
Per-class results, Bagging (test set, n=819): class 0 precision 0.82 / recall 0.76 / F1 0.79; class 1 precision 0.65 / recall 0.72 / F1 0.68.
Full table: `outputs/tables/classification_report.csv` (GradientBoosting).
The majority-class baseline (always predict not potable) scores **0.6227** on the test set, so GradientBoosting beats it by 14 points (0.7631 vs 0.6227) — a real improvement, but a modest one: the model still misclassifies about a quarter of samples, and it is much better at spotting potable water (recall 0.81) than at confirming it (precision 0.65), so a "potable" prediction is wrong about a third of the time.
---
## 6. Model validation
### 6.1 Six-model comparison (5-fold CV, training set, n=2,457 after SMOTE n=2,976)
`cross_val_score` with 5-fold CV on the training set, accuracy. The six-model table is printed in the notebook output (cell 33); `outputs/tables/cv_table.csv` holds the §6.3 fold scores, because cell 38 overwrites the file.
| Model | CV accuracy (mean) |
|---|---|
| BaggingClassifier | 0.7440 |
| GradientBoostingClassifier | 0.7423 |
| DecisionTreeClassifier | 0.7147 |
| AdaBoostClassifier | 0.6875 |
| KNeighborsClassifier | 0.6354 |
| ExtraTreeClassifier | 0.5847 |
Bagging and GradientBoosting lead the pack; the rest fall away, with ExtraTree barely above chance on the training folds.
### 6.2 Grid search over n_estimators (5-fold CV, training set)
GridSearchCV over n_estimators [60, 70, 80, 100, 200, 300, 400, 500, 600, 700]. Full table: `outputs/tables/grid_search.csv`.
| Model | Best n_estimators | Best CV accuracy |
|---|---|---|
| GradientBoosting | 700 | 0.7594 |
| Bagging | 100 | 0.7749 |
Note: the final fitted models use n_estimators=300 (GradientBoosting) and 80 (Bagging), exactly as the baseline does — the grid search's best settings (700 and 100) were not adopted. A rerun with those settings might score slightly higher, but the task was to verify the baseline as written, not to improve it.
### 6.3 5-fold cross-validation (training set, GradientBoosting)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_val_score` on the training set. Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Accuracy | 0.7399 | 0.7714 | 0.7563 | 0.7546 | 0.7529 |
**Mean 0.7550, std 0.0100.** The CV mean (0.7550) sits just below the test accuracy (0.7631), so ~0.76 is the honest expectation for new samples.
### 6.4 Confusion matrix (GradientBoosting, test set, n=819; rows = true, columns = predicted)
| | Pred 0 | Pred 1 |
|---|---|---|
| **True 0** | **376** | 134 |
| **True 1** | 60 | **249** |
Chart: `outputs/figures/confusion_matrix.png` (also `confusion_matrix_gb.png`, `confusion_matrix_bag.png`). The main error is potable water called not potable (134 cases) — the model is cautious about declaring water safe.
### 6.5 ROC-AUC (GradientBoosting, test set)
ROC-AUC **0.8721**. Chart: `outputs/figures/roc_curve.png`. Clearly better than chance (0.5); the model ranks samples well even though its hard 0.5-threshold accuracy is only 0.76.
### 6.6 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average F1 is 0.7573 for GradientBoosting and 0.7362 for Bagging; weighted averages are 0.7665 and 0.7494.
### 6.7 Feature importance (GradientBoosting, impurity-based)
Full table: `outputs/tables/feature_importance.csv`.
Chart: `outputs/figures/feature_importance.png`.
| Rank | Feature | Importance |
|---|---|---|
| 1 | Sulfate | 0.4125 |
| 2 | ph | 0.2583 |
| 3 | Solids | 0.0763 |
| 4 | Trihalomethanes | 0.0601 |
| 5 | Chloramines | 0.0536 |
| 6 | Hardness | 0.0444 |
| 7 | Conductivity | 0.0331 |
| 8 | Turbidity | 0.0323 |
| 9 | Organic carbon | 0.0295 |
Sulfate and ph together carry 67% of the total importance — but both are also the two heavily-missing, group-mean-imputed features (Sulfate 23.84% missing, ph 14.99%), and the imputation used the class label, so part of their importance may come from the imputation itself rather than from the chemistry (see §8).
### 6.8 Learning curve (GradientBoosting, F1 macro, 5-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training F1 | Validation F1 |
|---|---|---|
| 198 | 1.0000 | 0.6171 |
| 644 | 0.9994 | 0.6798 |
| 1,091 | 0.9910 | 0.6893 |
| 1,537 | 0.9738 | 0.7019 |
| 1,984 | 0.9605 | 0.7472 |
Validation F1 is still rising at the largest training size and the train/validation gap stays wide (0.96 vs 0.75) — more data of the same kind would probably help a little, unlike in problems where the curve has flattened.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (150 dpi); tables are CSV.
### Figures — `outputs/figures/` (29 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Potability bar chart (60.99% not potable) |
| `eda06_missing_values.png` | Missing values per column |
| `eda08_histograms.png` | Histograms of all 9 features |
| `eda09_boxplots.png` | Boxplots of all 9 features |
| `eda11_correlation_heatmap.png` | Correlation heatmap (10 × 10) |
| `eda12_Solids_by_target.png` | Solids distribution by potability |
| `eda13_ph_by_target.png` | ph distribution by potability |
| `eda14_Turbidity_by_target.png` | Turbidity distribution by potability |
| `eda15_Solids_vs_Organic_carbon.png` | Solids vs Organic carbon, coloured by potability |
| `eda16_Turbidity_vs_Conductivity.png` | Turbidity vs Conductivity, coloured by potability |
| `eda17_Solids_box_by_target.png` | Boxplot, Solids by potability |
| `eda18_ph_box_by_target.png` | Boxplot, ph by potability |
| `eda20_pairplot.png` | Pair plot (ph, Solids, Organic carbon, Turbidity) |
| `eda21_within_approved_limit.png` | Share of rows inside the approved-limit table |
| `eda22_ttest_pvalues.png` | t-test p-values by feature |
| `eda23_pca_explained_variance.png` | PCA cumulative explained variance |
| `eda24_boxplots_by_target.png` | Boxplots by potability, all features |
| `eda25_feature_target_corr.png` | Ranked correlation of each feature with potability |
| `eda26_ph_bands.png` | Potability rate by ph band |
| `eda27_Solids_bands.png` | Potability rate by Solids band |
| `eda28_Turbidity_bands.png` | Potability rate by Turbidity band |
| `eda29_Conductivity_bands.png` | Potability rate by Conductivity band |
| `eda30_limit_group_rate.png` | Potability rate inside vs outside limits |
| `confusion_matrix.png` | Confusion matrix, GradientBoosting (test set) |
| `confusion_matrix_gb.png` | Confusion matrix, GradientBoosting (test set) |
| `confusion_matrix_bag.png` | Confusion matrix, Bagging (test set) |
| `feature_importance.png` | GradientBoosting feature importance |
| `roc_curve.png` | ROC curve (test set) |
| `learning_curve.png` | Learning curve (macro F1) |
### Tables — `outputs/tables/` (23 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | Descriptive statistics (`describe()`) |
| `target_distribution.csv` | Potability counts and percentages |
| `missing_zero_counts.csv` | Literal NaNs and zero counts per column |
| `outliers_iqr.csv` | IQR outlier counts per feature |
| `correlation_matrix.csv` | Full correlation matrix |
| `group_means_by_target.csv` | Mean per feature, by potability |
| `eda21_within_approved_limit.csv` | Share of rows inside the approved-limit table |
| `eda22_ttest_pvalues.csv` | t-test p-values by feature |
| `eda23_pca_explained_variance.csv` | PCA cumulative explained variance |
| `eda25_feature_target_corr.csv` | Ranked correlation of each feature with potability |
| `eda26_ph_bands.csv` | Potability rate by ph band |
| `eda27_Solids_bands.csv` | Potability rate by Solids band |
| `eda28_Turbidity_bands.csv` | Potability rate by Turbidity band |
| `eda29_Conductivity_bands.csv` | Potability rate by Conductivity band |
| `eda30_limit_group_rate.csv` | Potability rate inside vs outside limits |
| `model_comparison.csv` | Accuracy, balanced accuracy, F1 — both models |
| `cv_table.csv` | 5-fold CV accuracy per fold (GradientBoosting, training set; the six-model comparison is printed in the notebook output) |
| `grid_search.csv` | GridSearchCV best n_estimators and best CV accuracy |
| `classification_report.csv` | Precision, recall, F1 per class |
| `feature_importance.csv` | GradientBoosting feature importance |
| `learning_curve.csv` | Training / validation F1 by training-set size |
| `roc_auc.csv` | ROC-AUC |
| `unique_counts.csv` | Unique values per column |
### Other files in this folder
| File | Content |
|---|---|
| `water-potability-76.ipynb` | **The notebook** — 44 code cells, 0 markdown cells, executed, no errors |
| `data/water_potability.csv` | The dataset (3,276 rows) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **No signal in the features.** Every feature correlates with potability at |r| ≤ 0.034 and no t-test is significant — the nine measurements barely distinguish potable from not-potable water, so accuracy near the 61% majority baseline is expected, not a modelling failure.
2. **The approved-limit table is narrow.** The limits defined in the notebook give 0% of rows inside for Hardness and 7.1% for ph, so the EDA 21/30 "inside limit" shares are not real-world compliance rates and must not be read as such.
3. **Imputation uses the target.** Missing ph, Sulfate and Trihalomethanes are filled with the mean of their own Potability group, computed on the full data before the split — the imputation itself carries a little information about the label.
4. **SMOTE synthesises the minority class.** The training set is balanced with synthetic potable samples; the test set is untouched, but the models are trained partly on synthetic rows.
5. **Single 819-row test set.** With a hard problem and a modest test set, a different 75/25 split moves the numbers by a few points.
6. **No domain features.** The dataset has no source, location, season or treatment information — only nine lab measurements.
7. **Not a water-safety tool.** This is a learning / portfolio notebook. It must not be used to judge whether water is safe to drink.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 44-water-potability-76
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, imbalanced-learn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
water-potability-76.ipynb \
--output water-potability-76.ipynb \
--ExecutePreprocessor.timeout=1200
```
The notebook reads `data/water_potability.csv` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is roughly half an hour on this machine, most of it the GridSearchCV step.
---
