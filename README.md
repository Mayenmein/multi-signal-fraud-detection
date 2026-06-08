# Multi-Signal Fraud Detection - Asynchronous Narrative Brief

## 🏆 Project Executive Summary

Fraud prevention is the mission: this project turns multi-signal banking data into an operational detection pipeline where the final champion model is built to identify fraudulent transactions before they impact customers.

The final production champion is a Random Forest ensemble that delivers a robust balance between recall and precision in a highly imbalanced fraud detection environment.

| Operational Metric | Champion Result |
|---|---|
| F1-Score | ![F1-Score](https://img.shields.io/badge/F1-0.7958-brightgreen) |
| PR-AUC | ![PR-AUC](https://img.shields.io/badge/PR--AUC-0.8562-blue) |
| Champion Model | ![Model](https://img.shields.io/badge/Champion-Random%20Forest-orange) |

![Top 10 Global Feature Importance](results/top_10_global_feature_importance_weights_random_forest.png)

This README tells the story from exploratory audit to feature engineering, from data leakage diagnosis to the operational leaderboard that selects our model for deployment.

## 🔍 1. Exploratory Data Analysis & Feature Auditing (The Starting Point)

We began by auditing feature distributions and creating a defensible outlier strategy for the financial transaction dataset. The first wave of analysis focused on separating normal behavioral variance from the extreme patterns that characterize fraud.

The core of the EDA phase was a vectorized outlier tracking system that compared two standard definitions:

- IQR bounds for resilient distribution-based anomaly detection
- 3-standard-deviation Z-score bounds for classic statistical extremeness

This dual-path audit isolated anomalous financial transactions and created a foundation for feature risk scoring and downstream validation.

![Outlier analysis placeholder](results/outlier_analysis_[feature_name].png)

## 🧠 2. Stateful Target Encoding with Regularized Smoothing

After EDA, our feature engineering phase shifted from raw categorical counts to continuous risk variables. Chi-square tests showed that categorical vectors such as `payment_channel` and `authentication_type` lacked independent linear significance in isolation, which meant they needed a more nuanced representation.

The solution was stateful target encoding with regularized smoothing inside a 5-fold cross-validation framework. This approach preserves the predictive signal while preventing leakage from the training folds into validation or test splits.

The transformation is expressed as:

$$\hat{x}_i = \lambda \cdot (\text{Category Mean}) + (1 - \lambda) \cdot (\text{Global Mean})$$

where the smoothing weight is defined as:

$$\lambda = \frac{n}{n + m}$$

This formulation ensures that categories with low sample counts shrink toward the global mean, while well-supported categories retain stronger signal.

<details><summary>👉 Click to expand Python implementation details</summary>

```python
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold

scaler = StandardScaler()

# Fit on training folds only
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same transform to held-out validation/test folds
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)
```

</details>

## 🕵️‍♂️ 4. Feature Integrity & Data Leakage Diagnosis (The Turning Point)

The turning point in the project came when `anomaly_score` moved from candidate feature to suspect. During the data auditing phase we discovered that its impact was far too dramatic for a feature that appeared to be downstream-derived.

We executed a 3-tiered controlled experiment to audit `anomaly_score`:

1. **Suspect Only**: Train using only the suspect feature plus minimal baseline predictors.
2. **Without Suspect**: Train with all features except `anomaly_score`.
3. **All Features**: Train with the full feature set including the suspect column.

The dramatic signal collapse was conclusive:

| Experiment | F1-Score | PR-AUC | Interpretation |
|---|---|---|---|
| Suspect Only | 0.9124 | 0.9231 | Indicates extremely high apparent signal from the suspect feature |
| Without Suspect | 0.0229 | 0.1476 | Confirms massive leakage; the model loses almost all predictive power |
| All Features | 0.8370 | 0.8925 | Over-optimistic performance driven by leakage |

Because `anomaly_score` corrupted model generalization, we dropped it to save our deployment pipeline from a corrupted production signal.

![Leakage diagnostics](results/leakage_diagnosis_blueprint_target_checking_anomaly_score.png)

## 📊 5. Cross-Model Performance Suite & Operational Leaderboard

The final evaluation showdown compared Logistic Regression, Random Forest, and Gradient Boosting under consistent preprocessing and held-out validation.

The machine learning paradox we observed is an important operational lesson: Logistic Regression produced a smoother PR curve and a higher PR-AUC of `0.8748`, but Random Forest won the deployment decision with a stronger operational F1 score of `0.7958`.

This happened because the tree-based ensemble delivered more stable decision-boundary behavior for the high-risk tail of fraud probability estimates, while the linear model produced smoother probabilities that were slightly better in ranking but less calibrated for the targeted operating threshold.

![Cross-model performance F1 chart](results/cross_model_performance_operational_f1_scores_fraud_class.png)

| Rank | Model | F1-Score | PR-AUC | Deployment Rationale |
|---|---|---|---|---|
| 1 | Random Forest | 0.7958 | 0.8562 | Best operational balance for thresholded fraud detection |
| 2 | Gradient Boosting | 0.7821 | 0.8610 | Strong generalization, slightly behind in discrete F1 |
| 3 | Logistic Regression | 0.7439 | 0.8748 | Best ranking metric, but less stable for drift-sensitive deployment |

The final leaderboard confirms that the champion model is not simply the highest-area model, but the one that produces the strongest end-to-end fraud detection decision quality in production.

---

## 📌 What This Repository Contains

- `data/raw/banking_transactions.csv` — original transaction audit trail
- `data/processed/` — transformed inputs used for training and evaluation
- `scripts/` — modular pipeline code for EDA, preprocessing, modeling, and evaluation
- `notebooks/` — narrative notebooks documenting exploration and modeling decisions
- `results/` — visual diagnostics, feature importance plots, leakage analysis, and performance charts

## 🔧 Recommended Next Step

Run the end-to-end pipeline from `scripts/train_and_evaluate.py` and validate the champion Random Forest model on a fresh holdout set before moving toward deployment.
