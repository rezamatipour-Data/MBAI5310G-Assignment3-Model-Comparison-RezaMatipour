# Customer Purchase Prediction — ML Classification Project

**Course:** MBAI 5310G-001 — AI Programming  
**Institution:** Ontario Tech University  
**Assignment:** Week 3 — Train and Compare Two Classification Models

---

## 1. Project Overview

A company wants to predict whether a customer will purchase a product based on their demographic and behavioural information. This helps the marketing team focus campaign efforts on customers who are most likely to convert, reducing wasted ad spend and increasing revenue.

This project builds two binary classification models — Logistic Regression and Support Vector Machine (SVM) — trains them on the same dataset, evaluates them using four standard metrics, and interprets the results in a business context.

**Prediction target:** `Purchased` — `Yes` (customer will buy) or `No` (customer will not buy)

---

## 2. Dataset

**File:** `customer_purchase_classification_dataset.csv`

| Property | Detail |
|---|---|
| Total rows | 203 (200 unique after removing 3 duplicates) |
| Columns | 12 |
| Target variable | `Purchased` (Yes / No) |
| Geographic scope | 6 cities in Ontario, Canada |

**Features used (10):**

| Feature | Type | Preprocessing |
|---|---|---|
| Age | Numerical | Median imputation + StandardScaler |
| Income | Numerical | Median imputation + StandardScaler |
| Website_Visits | Numerical | StandardScaler |
| Previous_Purchases | Numerical | StandardScaler |
| Time_on_Site_Minutes | Numerical | StandardScaler |
| Gender | Categorical | Mode imputation + OneHotEncoder |
| City | Categorical | Mode imputation + OneHotEncoder |
| Membership_Level | Categorical | Mode imputation + OneHotEncoder |
| Email_Opened | Categorical (Yes/No) | OneHotEncoder |
| Discount_Used | Categorical (Yes/No) | OneHotEncoder |

`Customer_ID` is excluded — it is a unique identifier with no predictive value.

---

## 3. Machine Learning Workflow

1. **Load and inspect** the dataset (shape, dtypes, missing values, duplicates)
2. **Clean the data** — remove 3 duplicate rows, impute 9 missing values (median for numericals, mode for categoricals)
3. **Define features (X) and target (y)**
4. **Split the data** — 80% training, 20% testing, stratified by target class
5. **Preprocess** — StandardScaler on numerical features, OneHotEncoder on categorical features, using `ColumnTransformer`; fitted on training data only to prevent data leakage
6. **Train Logistic Regression** — `LogisticRegression(max_iter=1000, random_state=42)`
7. **Train SVM** — `SVC(kernel='rbf', random_state=42)`
8. **Evaluate both models** — confusion matrix, accuracy, precision, recall, F1-score
9. **Compare models** — side-by-side results table
10. **Interpret results** — business meaning, error costs, limitations, responsible AI

---

## 4. Models Used

### Logistic Regression
- Finds a linear decision boundary between buyers and non-buyers
- High interpretability — coefficients show which features most influence the prediction
- Best choice when the business needs to explain predictions to non-technical stakeholders

### Support Vector Machine (SVM)
- Finds the maximum-margin hyperplane that separates the two classes
- RBF kernel (`kernel='rbf'`) handles non-linear relationships between features
- Often achieves higher accuracy than Logistic Regression on complex datasets
- Less interpretable — harder to explain individual predictions

---

## 5. Evaluation Metrics

| Metric | What it measures |
|---|---|
| **Accuracy** | Overall percentage of correct predictions |
| **Precision** | Of all customers predicted as buyers, how many actually bought |
| **Recall** | Of all actual buyers, how many were correctly identified |
| **F1-Score** | Harmonic mean of precision and recall — balances both |
| **Confusion Matrix** | Shows exact counts of TP, TN, FP, FN |

> **Most important metric for this problem: Recall**  
> Missing a real buyer (false negative) means lost revenue. Over-targeting a non-buyer (false positive) only wastes a small campaign cost. Therefore, the model that finds more actual buyers is preferred.

---

## 6. Results

See the notebook output cells for exact values after running. The comparison table in Step 11 shows all four metrics for both models side by side.

**Model selection logic:** The model with the higher F1-Score is selected as the primary model. If scores are similar, Logistic Regression is preferred for its interpretability in a business context.

---

## 7. Interpretation

### False Positives vs False Negatives

| Error | What happens | Business consequence |
|---|---|---|
| **False Positive** | Model says customer will buy — they do not | Company sends unnecessary campaign → small wasted cost |
| **False Negative** | Model says customer will not buy — they do | Company misses a real buyer → lost sale, lost revenue |

False negatives are more costly in this context. The model should be optimized for high recall.

### Why High Accuracy Alone Is Not Enough

If the dataset were heavily imbalanced (e.g., 90% non-buyers), a model that always predicted "No" would have 90% accuracy — but would be completely useless for identifying buyers. Precision, recall, and F1-score provide a fuller picture.

---

## 8. Limitations and Responsible AI

- **Small dataset:** Only 200 rows means evaluation metrics can vary significantly with a different random seed. Results should not be treated as definitive.
- **Geographic bias:** All customers are from 6 cities in Ontario. The model may not generalize to other regions or countries.
- **Demographic representation:** If certain groups (age ranges, cities, membership tiers) are underrepresented in the training data, predictions for those groups will be less reliable.
- **Static model:** Customer behaviour changes over time. A model trained on historical data may become less accurate as conditions change. The model should be monitored and retrained periodically.
- **Human judgment is required:** This model should be used as a decision-support tool, not an autonomous decision-maker. High-value or borderline predictions should be reviewed by a human before action is taken. Incorrect predictions that drive marketing decisions can affect customers unfairly and damage business reputation.

---

## 9. How to Run the Notebook

### Requirements

```
pandas
scikit-learn
```

Install with:

```bash
pip install pandas scikit-learn
```

### Steps

1. Place both files in the same folder:
   - `Week3_ML_Classification_Assignment.ipynb`
   - `customer_purchase_classification_dataset.csv`

2. Open the notebook in Jupyter Notebook, JupyterLab, or Google Colab

3. Run all cells from top to bottom:
   - **Jupyter:** `Kernel → Restart Kernel and Run All Cells`
   - **Google Colab:** `Runtime → Restart session and run all`

4. All outputs (confusion matrices, metrics, comparison table) will appear inline

> The notebook must be run from top to bottom without skipping cells. All variables depend on earlier cells running correctly.

---

## 10. Repository Structure

```
Week 3/
├── README.md                                  ← This file
├── Week3_ML_Classification_Assignment.ipynb   ← Main notebook
└── customer_purchase_classification_dataset.csv  ← Dataset
```

---

*This model is intended as a learning exercise. It should not be used for real business decisions without further validation on a larger and more representative dataset.*
