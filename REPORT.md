# Water Potability Prediction

## 1. Title

Water Potability Prediction from Nine Chemical Measurements: a Leakage-Free Rebuild with an Honest 0.6667 Ceiling

## 2. Abstract

This project predicts whether a water sample is potable from nine chemical measurements (ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity). The data are 3,276 samples, 1,998 not potable (60.99%) and 1,278 potable (39.01%), with 1,434 missing cells spread over ph (491), Sulfate (781) and Trihalomethanes (162). The split is 75/25, stratified, seed 42: 2,457 train, 819 test. Missing values are imputed with the median **inside the pipeline**, so the imputer is fit on training data only.

Random Forest is the best model at test accuracy **0.6667** (546/819 correct), macro F1 0.5932 and ROC-AUC 0.657, with 5-fold cross-validation accuracy **0.6797** (std 0.0138). The majority-class baseline scores 0.6093 — the model beats it by less than 6 points. The earlier report's 0.7631 does not verify: it came from group-mean imputation by Potability class computed on the full data before the split, which leaks the label into the features. With leakage-free median imputation the same model scores 0.6667. The deeper reason is in the data itself: every feature correlates with potability at |r| ≤ 0.034, so the nine measurements barely distinguish potable from not-potable water, and 0.67 is the honest ceiling for this feature set.

## 3. Gap

The earlier version of this notebook reported 0.7631 for a Gradient Boosting model, and that number was quoted as the result. It does not hold. The earlier pipeline filled missing ph, Sulfate and Trihalomethanes with the mean of each sample's own Potability group — computed on the full data, before the split. That imputation carries information about the label into the features: a sample's filled-in value tells the model which class it belongs to. It is target leakage, and it inflates the score by about 10 points.

What was missing was a rebuild that removes the leak and reports what the measurements can actually do: imputation fit on training data only, no class-group means anywhere, a stratified split, and the result reported against the majority baseline and cross-validation instead of against the leaked number.

## 4. Innovation

The fix is a **leakage-free pipeline with the leak named**:

- **Median imputation inside the pipeline.** `SimpleImputer(strategy="median")` sits inside each model's pipeline, so medians are computed from the training fold only and no information crosses from test to train — or from label to feature. The imputation check cell prints the medians used (ph 7.04, Sulfate 333.17, Trihalomethanes 66.40) and confirms no missing values reach the models.
- **No group means, no SMOTE.** The earlier version's class-group imputation and its SMOTE balancing of the training set are both gone. The training set is used as it is.
- **Four models, one split.** Logistic Regression, Random Forest (300 trees), Gradient Boosting and Bagging all run on the same 75/25 stratified split (seed 42), so the ranking is a fair comparison.
- **The old number is corrected in the open.** The report states plainly that the earlier 0.7631 came from the leaking imputation and does not verify, and gives the leakage-free number (0.6667) with its evidence: CV 0.6797, test 0.6667, and per-class recall showing the model finds only 99 of 320 potable test samples.

## 5. Methodology

1. **Load** the local file `data_water_potability.csv` (3,276 rows, 10 columns).
2. **Explore** the raw data: shape, columns, dtypes, missing values per column (ph 491, Sulfate 781, Trihalomethanes 162; total 1,434), exact-duplicate rows (0), descriptives, target balance, group means and standard deviations by Potability, correlations with the target.
3. **Clean**: drop exact-duplicate rows (0 found, 0 removed). Missing values remain by design and are imputed after the split, inside the pipelines.
4. **Split** 75/25, stratified, seed 42: train 2,457 (potable rate 0.3899), test 819 (potable rate 0.3907). Train has 1,082 missing cells, test 352 — all handled by the pipeline imputers.
5. **Baseline**: majority class (not potable), test accuracy 0.6093, macro F1 0.3786.
6. **Train** four models, each with median imputation inside the pipeline: Logistic Regression (with scaling), Random Forest (300 trees), Gradient Boosting, Bagging (with scaling).
7. **Validate** with 5-fold stratified cross-validation on the training set (Random Forest) and a learning curve (3-fold, macro F1).
8. **Evaluate** on the 819 held-out test samples: accuracy, macro precision/recall/F1, ROC-AUC, classification report, confusion matrix, ROC curves, feature importances, per-class results, imputation check. All metrics are saved to `results_summary.csv`.

## 6. Dataset

The data are 3,276 water samples with nine chemical measurements and a potability label, in the local file `data_water_potability.csv`. **The data file is not shipped in the repository** — place `data_water_potability.csv` in the same folder as the notebook to rerun it.

| Item | Value |
|---|---|
| File | `data_water_potability.csv` (not shipped in the repository) |
| Rows | 3,276 |
| Columns | 10 — 9 features + `Potability` |
| Features | ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity |
| Target | `Potability`: 0 = not potable 1,998 (60.99%), 1 = potable 1,278 (39.01%) |
| Missing values | ph 491 (14.99%), Sulfate 781 (23.84%), Trihalomethanes 162 (4.95%); total 1,434 cells |
| Exact-duplicate rows | 0 |
| Largest \|correlation\| with target | 0.0337 (Solids); every feature \|r\| ≤ 0.034 |
| ph within WHO range 6.5–8.5 | 40.54% of samples |
| Turbidity above 5 NTU | 9.58% of samples |
| Train / test split | 75/25, stratified, seed 42 → train 2,457, test 819 |

Group means by potability are nearly identical for every feature (ph 7.09 vs 7.07, Hardness 196.73 vs 195.80, Turbidity 3.97 vs 3.97); the largest group-mean gap is Solids at 606.50 against a standard deviation of about 8,700. That is why the ceiling is low: the measurements carry almost no signal about potability.

![Feature distributions](figures/feature-distributions.png)

![Feature distributions by class](figures/feature-distributions-by-class.png)

![Correlation matrix](figures/correlation-matrix.png)

## 7. Results

All numbers below come from the executed notebook outputs and `results_summary.csv`. Nothing is estimated or rounded beyond the four decimals shown.

### Model comparison (test set, n = 819)

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold, train only) |
|---|---|---|---|---|---|---|
| **RandomForest** | **0.6667** | 0.6624 | 0.6026 | 0.5932 | 0.6570 | **0.6797** |
| GradientBoosting | 0.6606 | 0.6800 | 0.5824 | 0.5563 | 0.5931 | — |
| Bagging | 0.6532 | 0.6333 | 0.5983 | 0.5939 | 0.6417 | — |
| LogisticRegression | 0.6093 | 0.3046 | 0.5000 | 0.3786 | 0.5319 | — |

Best model by test accuracy: **RandomForest**. The majority-class baseline scores **0.6093** — Logistic Regression does not beat it at all (0.6093), and the best model beats it by 0.0574. Bagging has the best macro F1 (0.5939) by a hair over Random Forest (0.5932).

### Cross-validation folds (Random Forest, 5-fold, accuracy)

| CV accuracy per fold | CV mean | CV std |
|---|---|---|
| 0.6687, 0.6667, 0.6945, 0.6986, 0.6701 | 0.6797 | 0.0138 |

### Classification report — RandomForest, test set (n = 819)

| Class | Precision | Recall | F1-score | Support |
|---|---|---|---|---|
| not potable | 0.6692 | 0.8958 | 0.7661 | 499 |
| potable | 0.6556 | 0.3094 | 0.4204 | 320 |
| **Accuracy** | | | **0.6667** | **819** |
| Macro avg | 0.6624 | 0.6026 | 0.5932 | 819 |
| Weighted avg | 0.6639 | 0.6667 | 0.6310 | 819 |

Confusion matrix (rows true, columns predicted): [[447, 52], [221, 99]] — the model finds 447 of 499 not-potable samples but only 99 of 320 potable ones. It is much better at ruling water out than ruling it in.

![ROC curves](figures/roc-curves.png)

### Feature importance (RandomForest)

| Feature | Importance |
|---|---|
| ph | 0.1310 |
| Sulfate | 0.1279 |
| Hardness | 0.1228 |
| Chloramines | 0.1169 |
| Solids | 0.1120 |
| Conductivity | 0.1011 |
| Turbidity | 0.0964 |
| Trihalomethanes | 0.0963 |
| Organic_carbon | 0.0956 |

Importances are nearly flat (0.0956–0.1310) — no feature dominates, which matches the near-zero correlations: the forest spreads its splits across all nine measurements because none of them separates the classes on its own.

![RandomForest feature importances](figures/feature-importance.png)

## 8. Validation

- **Cross-validation:** 5-fold stratified CV on the 2,457 training samples only. Random Forest scores 0.6687, 0.6667, 0.6945, 0.6986, 0.6701 (mean 0.6797, std 0.0138). Test accuracy 0.6667 sits 0.0130 below the CV mean — CV and test agree, so the test result is not a lucky split.
- **Train/test gap:** Random Forest train accuracy 1.0, test accuracy 0.6667, gap 0.3333. The learning curve shows train F1 macro at 1.0 at every training size while validation F1 climbs only from 0.5195 to 0.6016 — the forest memorises the training rows.
- **Overfit / underfit verdict:** overfitting on the training rows (train 1.0 vs test 0.6667), but generalisation is stable at ~0.67: CV 0.6797 and test 0.6667 agree within 0.013. The model is not underfitting either — with |r| ≤ 0.034 for every feature, there is no more signal for any model to fit. The ceiling is the data's, not the model's.
- **Honest reading of 0.6667:** the score is real under the leakage-free protocol, and its limits are the protocol's limits. A different 75/25 split would move the numbers by a few points (n = 819), and the dataset has no source, location, season or treatment information — only nine lab measurements. This notebook must not be used to judge whether water is safe to drink.
- **Data quality:** 0 duplicate rows; 1,434 missing cells handled by median imputation inside the pipelines, never by class-group means.

![Learning curve — RandomForest (F1 macro)](figures/learning-curve.png)

Note: the learning-curve figure's in-plot title reads "GradientBoosting", a labelling slip in the notebook — the curve was computed on the RandomForest pipeline (cell 26), so the values above are the Random Forest ones.

## 9. Final prediction demo

The last notebook cell runs the best model (RandomForest, test accuracy 0.6667) live on 3 randomly sampled held-out test samples (seed 42), with the true label next to each prediction:

| Sample | Predicted | True | Verdict |
|---|---|---|---|
| 1 | not potable | potable | WRONG |
| 2 | not potable | not potable | CORRECT |
| 3 | not potable | not potable | CORRECT |

**Correct: 2 / 3.** The miss is the characteristic error of this model: a potable sample called not potable, the same direction as the 221 missed potable samples in the confusion matrix.

## 10. Future plan

1. **More signal, not more models.** The nine measurements carry almost no signal (|r| ≤ 0.034); the next step is additional features — source, location, season, treatment, microbial counts — not another classifier on the same nine columns.
2. **Threshold tuning for the potable class.** Potable recall is 0.3094 at the default 0.5 threshold; a tuned threshold or cost-sensitive loss should be tested specifically on potable recall, since missing potable water is the costly error in the other direction.
3. **Regularisation.** Random Forest train accuracy is 1.0; shallower trees, fewer estimators or a minimum leaf size should be tested to close the 0.3333 train–test gap.
4. **Repeated splits.** Report the mean and spread over several 75/25 splits instead of a single split, since one split moves the numbers by a few points at n = 819.
5. **Calibration.** Report calibrated probabilities per sample rather than hard labels, so the output is a risk score with a measured reliability curve.
6. **External validation.** Test on water samples from a different source or region before any claim about generalisation.

## 11. References

- Water Quality Dataset — 3,276 water samples with nine chemical measurements and a potability label; file `data_water_potability.csv`. (Data provenance; the file is not shipped in this repository.)
- Scikit-learn — SimpleImputer, StandardScaler, Pipeline, LogisticRegression, RandomForestClassifier, GradientBoostingClassifier, BaggingClassifier, StratifiedKFold cross-validation, learning curves, classification metrics.
- NumPy / pandas / Matplotlib — numerical work, data handling and figures.

## 12. Reproducibility

- **Notebook:** `44-water-potability-76-github.ipynb` — 34 code cells, all executed with stored outputs (execution counts 1–34, 0 errors). Run top to bottom; it regenerates `results_summary.csv` from the data file.
- **File needed in the same folder:** `data_water_potability.csv` (3,276 rows, 10 columns). The notebook loads this local file only — no download step and no external data path. The file is not shipped in the repository.
- **Environment:** Python 3.12; NumPy, pandas, Matplotlib, scikit-learn. Random seeds are fixed (`random_state=42`) for the split, the models and the cross-validation folds, so a rerun gives the same numbers.
- **Split rule (exact):** 75/25 stratified split (seed 42) → train 2,457, test 819; median imputation inside each pipeline (fit on train only); no class-group means, no SMOTE.
- **Expected outputs:** Random Forest test accuracy 0.6667 with CV 0.6797; Gradient Boosting 0.6606; Bagging 0.6532; Logistic Regression 0.6093 (equal to the majority baseline); final demo 2/3 CORRECT.
- **Figures:** all figures in `figures/` are the notebook's own stored plot outputs, extracted unchanged.
