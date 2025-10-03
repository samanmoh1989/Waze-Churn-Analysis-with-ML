# Waze User Churn Prediction (Portfolio Project)
![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Jupyter Notebook](https://img.shields.io/badge/Jupyter-Notebook-orange.svg)
![scikit--learn](https://img.shields.io/badge/scikit--learn-1.4+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Kaggle Dataset](https://img.shields.io/badge/Data-Kaggle-blue.svg)

Predicting whether a Waze user will **churn** (stop using the app) using classical ML models—**Random Forest** and **XGBoost**—with an emphasis on **recall** (catching churners).

---

## 🔍 Project at a Glance

* **Goal:** Build an interpretable churn model and surface actionable insights for retention.
* **Data:** Provided Waze usage dataset (~14,299 rows after cleaning).
* **Models:** Logistic Regression (baseline), Random Forest, XGBoost.
* **Primary Metric:** **Recall** (identify churned users; minimize false negatives).
* **Result (illustrative from this repo):**

  * Random Forest: Accuracy ≈ **0.82**, Recall ≈ **0.13**, Precision ≈ **0.46**, F1 ≈ **0.20**
  * Logistic Regression (previous course baseline): Recall ≈ **0.09**
    → **~30%+ relative improvement in recall** vs. baseline at similar accuracy.

> Note: Your exact scores may vary based on environment, random seeds, and parameter grids.

---

## 🧠 Methodology & Workflow

### 1) Data Understanding & EDA

* Shape and schema checks; missing values, distributions, correlations.
* Outliers noted in several columns (e.g., extreme speeds). Tree models are robust, so **no outlier imputation** was applied; instead, domain observations are documented.
* Business intuition added as Markdown cells inside the notebook (e.g., unrealistic `km_per_hour` suggests potential logging/definition issues).

### 2) Feature Engineering

Key engineered features (examples from the notebook):

* `km_per_driving_day`: average km per **driving day** in the last month.
* `km_per_drive`: average km per **drive** (handle division-by-zero).
* `km_per_hour` (proxy speed): capped/filtered to avoid near-zero duration artifacts.
* `percent_drives_to_favorite`: `(fav1 + fav2) / total_sessions` as a proxy for reliance on familiar places.
* `device2` (binary): Android → 0, iPhone → 1.
* `label2` (target): retained → 0, churned → 1.

Design choices:

* Preserve a raw copy (`df0 → df`) for reproducibility.
* Division-by-zero protection with `np.where` and NaN handling.
* Documented assumptions when dataset fields are proxies (e.g., sessions as a proxy for total drives).

### 3) Data Cleaning

* Dropped rows with missing target labels (~700 rows; < 5%).
* Kept outliers for tree-based models; documented anomalies and potential data collection clarifications.

### 4) Train/Validation/Test Split

* **60/20/20** split using **stratification** to preserve class balance (~18% churn) across partitions.
  → Ensures each split contains a reasonable number of churned users for fair evaluation.

### 5) Model Selection & Hyperparameter Search

* **Primary metric:** **Recall** (set via `refit='recall'`).
* Random Forest: tuned `n_estimators, max_depth, max_features, max_samples, min_samples_leaf, min_samples_split`.
* XGBoost: tuned `max_depth, min_child_weight, learning_rate, n_estimators` with `objective='binary:logistic'`.
* Practical note: if `GridSearchCV` + XGBoost raises a `__sklearn_tags__` AttributeError due to package mismatch, a **manual StratifiedKFold loop** is provided in the notebook as a drop-in alternative to `GridSearchCV`.

### 6) Final Evaluation

* Select a **champion** model on **validation** by recall; report full metrics on **test**.
* Optionally, **decision threshold tuning** (on validation) to trade precision vs. recall depending on business needs.

---

## ⚙️ Setup & Reproducibility

### Python Environment

* **Python:** 3.10–3.12 recommended
* **Core packages:** Pandas, NumPy, Scikit-learn, Matplotlib/Seaborn, XGBoost

Install with `pip`:

```bash
pip install -r requirements.txt
```

**requirements.txt** (sample):

```
pandas>=2.0
numpy>=1.24
scikit-learn>=1.4
xgboost>=2.1.0
matplotlib>=3.7
seaborn>=0.13
```

> **XGBoost × scikit-learn compatibility**
>
> * If you see `AttributeError: 'super' object has no attribute '__sklearn_tags__'` during `GridSearchCV.fit`, ensure compatible versions:
>
>   * `xgboost >= 2.1.0` **with** `scikit-learn >= 1.4`, **or**
>   * `xgboost 1.7.x` **with** `scikit-learn 1.3.x`
> * Alternatively, use the **manual CV** loop in the notebook (no GridSearch dependency).

---

## ▶️ How to Run

1. Place `waze_dataset.csv` into `./data/` (or update the path in the notebook).
2. Launch Jupyter and open `notebooks/Waze_Churn_Analysis.ipynb`:

   ```bash
   jupyter lab
   ```
3. Run cells from top to bottom:

   * Imports & data load
   * EDA (quick sanity checks)
   * Feature engineering (creates columns like `km_per_drive`, `percent_drives_to_favorite`)
   * Splits (60/20/20 with stratify)
   * Modeling (Random Forest → XGBoost)
   * Evaluation (validation-based selection → final test report)

> If hyper-parameter searches take too long, use the **RandomizedSearchCV** or **Successive Halving** variant from the notebook, or reduce the grid size (coarse → fine).

---

## 📊 Results (Illustrative)

* **Class balance:** ~18% churn (noticeable, not extreme). No rebalancing applied; priority on Recall.
* **Random Forest (champion in this run):**

  * Accuracy ≈ **0.82**, Recall ≈ **0.13**, Precision ≈ **0.46**, F1 ≈ **0.20**
  * **+30% relative recall** vs. logistic regression baseline (~0.09 recall).
* **Insights:**

  * Higher activity days → lower churn (consistent with EDA).
  * Behavior features like `km_per_driving_day` and favorite-place ratios show signal, but benefit from outlier guards.

> **Threshold tuning:** For churn use-cases, moving the prediction threshold below 0.5 often increases recall (catch more churners) at the cost of precision. A PR-curve-based threshold is recommended and included in the notebook.

---

## 🔧 Troubleshooting

* **XGBoost + GridSearchCV error** (`__sklearn_tags__`): see compatibility note above or switch to the provided **manual CV**.
* **Unrealistic speeds (`km_per_hour`)**: caused by near-zero durations; filter or cap extremes (e.g., keep within [0, 200] km/h) and document assumptions.
* **Division-by-zero** in engineered ratios: guard with `np.where` and decide whether to impute or leave as NaN.

---

## 📌 Limitations & Next Steps

**Limitations**

* Dataset does not include total lifetime drives; proxies (sessions) were used.
* Potential logging inconsistencies (e.g., unrealistic speeds) require clarification from the data provider.
* Current recall remains modest; heavy class imbalance strategies were not applied by design in this run.

**Next Steps**

* Add **class weighting** or **focal loss** (XGBoost: `scale_pos_weight`).
* Explore **calibrated probabilities** and **threshold tuning** systematically.
* Try gradient-boosted trees with richer grids (e.g., `subsample`, `colsample_bytree`, `gamma`).
* Add **feature interaction** terms and domain-driven aggregates.
* Conduct **SHAP** analyses for interpretability.

---

## 📝 Executive Summary (for stakeholders)

* **What we did:** Built and compared ML models to predict user churn from recent usage behavior.
* **Why it matters:** Catching churners early enables targeted retention campaigns.
* **Key finding:** Tree-based models outperform a logistic baseline on **recall** while maintaining similar accuracy.
* **Actionable ideas:**

  * Prioritize users with declining activity days and low diversity in destinations.
  * Re-engagement nudges to users with sustained non-favorite usage may be effective.
  * Improve event logging (duration/drive definitions) to reduce data artifacts.

---

## 📜 License

This repository is released under the **MIT License** (see `LICENSE`).

---

## 🙌 Acknowledgments

* Google/IBM coursework inspiration (EDA patterns and PACE framing).
* Scikit-learn, XGBoost, and the open-source Python ecosystem.
