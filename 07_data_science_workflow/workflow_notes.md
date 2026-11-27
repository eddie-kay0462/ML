# The Essential Data Science Workflow: Theory Notes

This module connects everything. No prior ML knowledge is assumed: each ML term is defined before it's used. The full workflow runs end to end in [01_end_to_end_workflow.ipynb](01_end_to_end_workflow.ipynb).

---

## 1. What is machine learning? (just enough to make sense of the workflow)

**Machine learning** means building a program that **learns a pattern from examples** instead of being given explicit rules. In **supervised learning**, the most common type in introductory courses, each example has:

- **inputs**, called **features**: what we know (house size, city, age, ...);
- an **output**, called the **target** or **label**: what we want to predict (the price).

The model studies many (features → target) pairs during **training**, then predicts the target for new examples where it's unknown.

| Task | Target type | Example |
|------|-------------|---------|
| **Regression** | a number | predict house price |
| **Classification** | a category | predict churn: Yes/No |

## 2. The workflow at a glance

```
 ┌──────────────┐  ┌────────────┐  ┌──────────────┐  ┌──────────────────┐
 │ 1. Import    │→ │ 2. Load    │→ │ 3. Inspect   │→ │ 4. Understand     │
 │   libraries  │  │   dataset  │  │  shape, head │  │   columns & dtypes│
 └──────────────┘  └────────────┘  └──────────────┘  └──────────────────┘
                                                              ↓
 ┌──────────────┐  ┌────────────┐  ┌──────────────┐  ┌──────────────────┐
 │ 8. Stats     │← │ 7. Explore │← │ 6. Clean     │← │ 5. Identify       │
 │   analysis   │  │ num & cat  │  │ dups, errors,│  │   missing values  │
 └──────────────┘  └────────────┘  │ types, text  │  └──────────────────┘
        ↓                          └──────────────┘
 ┌──────────────┐  ┌────────────┐  ┌──────────────┐  ┌──────────────────┐
 │ 9. Visualise │→ │10. Explore │→ │11. Outliers  │→ │12. Features X &   │
 │ distributions│  │relationships│ │  identify &  │  │    target y       │
 └──────────────┘  └────────────┘  │  decide      │  └──────────────────┘
                                   └──────────────┘           ↓
 ┌──────────────┐  ┌────────────────────┐  ┌──────────────────────────────┐
 │15. Export /  │← │14. Scale & encode   │← │13. Train/test split           │
 │  final data  │  │ (fit on TRAIN only) │  │   (BEFORE learning anything)  │
 └──────────────┘  └────────────────────┘  └──────────────────────────────┘
```

Steps 1–11 are the EDA and cleaning you practised in Modules 3–5. This module adds steps 12–15 and the concepts behind them.

---

## 3. Features (X) and target (y) 🟥

By convention:
- $X$ (capital, because it's a 2-D matrix): the **feature matrix**, shape `(n_samples, n_features)`.
- $y$ (lowercase, because it's a 1-D vector): the **target vector**, shape `(n_samples,)`.

```python
y = df["price"]                      # 1-D Series
X = df.drop(columns=["price"])       # 2-D DataFrame of everything else
```

**What should NOT go into X:**
| Column type | Why exclude it |
|-------------|----------------|
| The target itself, or anything computed from it | trivial cheating (leakage) |
| Identifiers (`house_id`, `customer_id`) | no predictive meaning; the model would just memorise them |
| Information only available *after* the outcome | leakage (see §6) |
| Raw dates | convert into useful parts first (month, age in days, ...) |
| Free text | needs special processing (NLP) |

## 4. Numerical and categorical features 🟥

| Feature type | Examples | Typical preparation |
|--------------|----------|---------------------|
| **Numerical** (continuous/discrete) | size, age, distance | impute missing → (optionally transform skew) → **scale** |
| **Categorical, nominal** (no order) | city, property type, payment method | impute missing → **one-hot encode** |
| **Categorical, ordinal** (ordered) | energy rating A–E, education level | impute missing → **ordinal encode** (map to ordered integers) |
| **Binary** | Yes/No, True/False | map to 1/0 |

⚠️ A number isn't always numerical: a **postcode**, **product code** or **class ID 1/2/3** is categorical, because its arithmetic is meaningless.

## 5. Training and testing data 🟥🟥

**Why split?** A model's job is to work on **new, unseen data**. If we judged it on the same data it learned from, a model that simply *memorised* the training rows would look perfect but fail in practice. This is called **overfitting**.

So we **hold out** part of the data:

```
 full dataset (n rows)
 ┌──────────────────────────────────────────────┬────────────────┐
 │              TRAINING SET (~80%)              │ TEST SET (~20%)│
 │  model learns from this                       │ locked away    │
 │  all preprocessing parameters fitted here     │ used ONCE, at  │
 │                                               │ the very end   │
 └──────────────────────────────────────────────┴────────────────┘
```

Rules:
1. **Split randomly** (with a fixed `random_state`, for reproducibility), unless the data is ordered in time; then train on the past and test on the future.
2. For classification, use a **stratified** split so both sets keep the same class proportions (Module 5, §C1).
3. **Split early**, before any step that *learns* from the data (imputation values, scaling parameters, encoding categories).
4. **Never** tune decisions by looking at test-set performance. (Your ML course will introduce a third **validation** set and **cross-validation** for tuning.)

```python
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)               # add stratify=y for classification
```

## 6. Data leakage 🟥🟥

**Data leakage** occurs when information that wouldn't be available at prediction time, or information from the test set, sneaks into training. The model then looks better in evaluation than it will be in reality.

| Type | Example | Prevention |
|------|---------|------------|
| **Target leakage** | predicting loan default using `days_overdue`, which is only known *after* a default | ask, for every feature: *"would I know this at the moment of prediction?"* |
| **Train–test contamination** | computing the mean for scaling or imputation on the **whole** dataset, so test-set statistics influence training | **fit** preprocessing on the training set only, then **apply** it to the test set |
| **Duplicate leakage** | the same row in both train and test | remove duplicates *before* splitting |
| **Temporal leakage** | random split of time-series data, so the model "sees the future" | split by time |
| **Proxy leakage** | `price_per_sqm` used as a feature for predicting `price` | don't derive features from the target |

**The fit/transform rule:**

```
           training data ──▶ fit()  ──▶ learns parameters (mean, std, categories, medians)
                                              │
           training data ──▶ transform() ◀────┤
           test data     ──▶ transform() ◀────┘   (the SAME parameters; never refit on test)
```

## 7. Feature scaling: standardisation and normalisation 🟥

**Why scale?** Features measured in very different units (size in m² ≈ 100, distance in km ≈ 10, price-related figures ≈ 100,000) cause problems for:
- **distance-based** models (k-nearest neighbours, k-means, SVMs), where the largest-scale feature dominates every distance;
- **gradient-descent-trained** models (linear/logistic regression, neural networks), where convergence becomes slow or unstable (shown in Module 6);
- **regularised** models, where penalties assume comparable scales.

Tree-based models (decision trees, random forests) are largely **unaffected** by scaling.

### Standardisation (z-score scaling)
$$z = \frac{x - \mu_{\text{train}}}{\sigma_{\text{train}}}$$
Result: mean 0, standard deviation 1. It doesn't bound the range. It's the default choice for most models. scikit-learn: `StandardScaler`.

### Normalisation (min-max scaling)
$$x' = \frac{x - \min_{\text{train}}}{\max_{\text{train}} - \min_{\text{train}}}$$
Result: range [0, 1] on the training data (test values can fall slightly outside). It's **sensitive to outliers** (one extreme value squashes everything else). Common for image pixels and neural networks. scikit-learn: `MinMaxScaler`.

> ⚠️ **Terminology warning:** "normalisation" is used loosely. Some sources use it for any rescaling, and scikit-learn's `Normalizer` does something different (it scales each *row* to unit length). In this handbook, **normalisation = min-max scaling**.

| | Standardisation | Min-max normalisation |
|-|-----------------|-----------------------|
| Output range | unbounded, centred at 0 | [0, 1] |
| Outlier sensitivity | moderate | high |
| Typical use | linear models, SVM, PCA, kNN | neural networks, image data, bounded inputs |
| Robust alternative | `RobustScaler` (median & IQR) | |

Scale **numerical features only**, never the one-hot columns' meaning (they're already 0/1), and **never fit the scaler on test data**.

## 8. Encoding categorical variables 🟥

Models need numbers. Three standard approaches:

**One-hot encoding** (nominal categories): one new 0/1 column per category.

```
 city            city_Hillview  city_Lakeside  city_Northbridge  city_Riverton
 Lakeside   →         0              1               0                0
 Riverton             0              0               0                1
 Hillview             1              0               0                0
```

- pandas: `pd.get_dummies(df, columns=["city"], dtype=int)`; scikit-learn: `OneHotEncoder(handle_unknown="ignore")`.
- `drop_first=True` drops one redundant column (useful for unregularised linear regression).
- Problem: categories with hundreds of values create hundreds of columns. Group rare categories into "Other".

**Ordinal encoding** (ordered categories): map to integers that respect the order.
`{"E": 0, "D": 1, "C": 2, "B": 3, "A": 4}` for energy ratings.
⚠️ Never ordinal-encode **nominal** data (`{"Lakeside": 0, "Riverton": 1, ...}`), because the model would assume Riverton > Lakeside.

**Binary mapping:** `{"No": 0, "Yes": 1}`.

**Leakage-safe encoding:** learn the category list from the **training** set. A category seen only in the test set must be handled (scikit-learn's `handle_unknown="ignore"` encodes it as all zeros).

## 9. Preparing the final dataset

Checklist before handing data to a model:
- [ ] No missing values in `X_train` / `X_test` (`.isna().sum().sum() == 0`).
- [ ] All columns numeric (`X_train.dtypes`).
- [ ] Same columns, in the same order, in train and test.
- [ ] No identifiers, no target leakage.
- [ ] Preprocessing fitted on train only.
- [ ] Shapes: `X_train (n_train, d)`, `y_train (n_train,)`, and the same `d` for test.
- [ ] Saved (CSV/Parquet) or kept in memory, with the preprocessing steps **documented** or wrapped in a reusable function or pipeline, so new data can be prepared identically.

## 10. Looking ahead: pipelines 🟦

In your ML course you'll meet scikit-learn's `Pipeline` and `ColumnTransformer`. They bundle imputation, scaling, encoding and the model into **one object** whose `fit` only ever sees training data, which prevents leakage automatically. The notebook ends with a short preview.

---

## Glossary

| Term | Definition |
|------|------------|
| **Feature** | an input variable used for prediction (a column of X) |
| **Target / label** | the variable to predict (y) |
| **Sample / observation** | one row |
| **Training set** | rows the model learns from |
| **Test set** | held-out rows used once to estimate real-world performance |
| **Overfitting** | the model memorises training data and performs poorly on new data |
| **Data leakage** | information unavailable at prediction time, or from the test set, influencing training |
| **Imputation** | filling in missing values |
| **Standardisation** | scaling to mean 0, std 1 |
| **Normalisation** (here) | min-max scaling to [0, 1] |
| **One-hot encoding** | one binary column per category |
| **Ordinal encoding** | ordered categories → ordered integers |
| **fit / transform** | learn parameters from data / apply learned parameters |
| **Baseline** | a trivially simple model (e.g. always predict the mean) that real models must beat |
