# Water Potability Prediction

Predict whether a water sample is potable from nine chemical measurements — with the target leakage removed and the honest ceiling reported.

## Results

| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC | CV accuracy (5-fold) |
|---|---|---|---|---|---|---|
| **RandomForest** | **0.6667** | 0.6624 | 0.6026 | 0.5932 | 0.6570 | **0.6797** |
| GradientBoosting | 0.6606 | 0.6800 | 0.5824 | 0.5563 | 0.5931 | — |
| Bagging | 0.6532 | 0.6333 | 0.5983 | 0.5939 | 0.6417 | — |
| LogisticRegression | 0.6093 | 0.3046 | 0.5000 | 0.3786 | 0.5319 | — |

- Test set: **819 held-out samples** (499 not potable, 320 potable), 546 correct for the best model.
- Majority-class baseline: **0.6093** — the best model beats it by less than 6 points; Logistic Regression does not beat it at all.
- The earlier report's 0.7631 does **not** verify: it came from group-mean imputation by Potability class before the split (target leakage). Leakage-free median imputation gives **0.6667**.
- Potable recall is only **0.3094** (99 of 320 potable samples found) — the model is much better at ruling water out than ruling it in.
- Final live demo in the notebook: **2/3 CORRECT** on three sampled test samples.
- Honest ceiling: every feature correlates with potability at |r| ≤ 0.034, so 0.67 is what these nine measurements can do. Full discussion in `REPORT.md`.

## Data

3,276 water samples with nine chemical measurements (ph, Hardness, Solids, Chloramines, Sulfate, Conductivity, Organic_carbon, Trihalomethanes, Turbidity) in `data_water_potability.csv`. Target: 1,998 not potable (60.99%), 1,278 potable (39.01%). Missing values: ph 491, Sulfate 781, Trihalomethanes 162 (1,434 cells), imputed with the median inside the pipelines. 0 duplicate rows. Split is 75/25, stratified, seed 42 (train 2,457 / test 819). **The data file is not shipped in the repository** — place `data_water_potability.csv` in the same folder as the notebook to rerun it.

Feature importances are nearly flat (ph 0.1310 down to Organic_carbon 0.0956) — no measurement dominates, matching the near-zero correlations.

![Feature distributions](figures/feature-distributions.png)

![Correlation matrix](figures/correlation-matrix.png)

![ROC curves](figures/roc-curves.png)

![RandomForest feature importances](figures/feature-importance.png)

![Learning curve — RandomForest (F1 macro)](figures/learning-curve.png)

## Files

- `44-water-potability-76-github.ipynb` — the full analysis, 34 code cells, executed with stored outputs (0 errors). Loads the local `data_water_potability.csv`, imputes medians inside the pipelines, trains four models, validates and evaluates.
- `REPORT.md` — the complete report: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, and rerun notes.
- `figures/` — the notebook's own plot outputs: feature distributions, distributions by class, correlation matrix, ROC curves, feature importance, learning curve.

## Rerunning

Python 3.12 with NumPy, pandas, Matplotlib and scikit-learn. Place `data_water_potability.csv` in the same folder as the notebook and run it top to bottom — it regenerates `results_summary.csv`. All random seeds are fixed (`random_state=42`), so a rerun gives the same numbers.
