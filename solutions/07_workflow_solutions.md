# Module 7 Solutions: Data Science Workflow

[Back to exercises](../exercises/07_workflow_exercises.md)

---

## A. Conceptual answers

**A1.**
- **Feature:** an input variable used to make a prediction (a column of X).
- **Target:** the variable we want to predict (y).
- **Training set:** the rows the model (and every preprocessing step) learns from.
- **Test set:** held-out rows, used once at the end to estimate performance on unseen data.

The test set must stay separate because a model evaluated on data it learned from can look perfect by memorising, which says nothing about how it will perform on new data.

**A2.**
| Column | Role | Preparation |
|--------|------|-------------|
| `house_id` | identifier | drop |
| `city` | nominal categorical | impute if needed → one-hot |
| `property_type` | nominal categorical | one-hot |
| `size_sqm`, `distance_to_center_km` | numerical | fix errors → median impute → scale |
| `bedrooms`, `bathrooms`, `age_years` | numerical (discrete) | scale |
| `has_garage` | binary | Yes/No → 1/0 |
| `energy_rating` | ordinal categorical | impute (mode or "Unknown") → map A–E to ordered integers |
| `listing_date` | date | derive features (e.g. month, year, days since a reference date), then drop the raw date |
| `price` | **target** | not in X; consider modelling `log(price)` because of the skew |

**A3.**
- **Target leakage:** predicting churn with a `cancellation_fee_paid` column, which only exists *after* a customer churns. Prevent it by asking for every feature, "would I know this at the moment of prediction?"
- **Train–test contamination:** fitting a `StandardScaler` (or computing an imputation median) on the full dataset before splitting, so test-set statistics influence training. Prevent it by splitting first, then `fit` on train and `transform` both.

**A4.**
| | Standardisation | Min-max normalisation |
|-|-----------------|-----------------------|
| Formula | $(x - \mu)/\sigma$ | $(x - \min)/(\max - \min)$ |
| Range | unbounded, mean 0, std 1 | [0, 1] on training data |
| Outliers | moderately sensitive | very sensitive (an extreme value squashes the rest) |

Needs scaling: k-nearest neighbours, SVMs, linear/logistic regression trained by gradient descent, neural networks. Largely unaffected: decision trees, random forests, gradient-boosted trees.

**A5.** `city` has no natural order. Encoding Northbridge = 0, Lakeside = 1, Hillview = 2 tells a model that Hillview is "twice" Lakeside and that Lakeside lies "between" the others, which is false structure. Energy ratings **do** have an order (A better than B better than … E), so mapping them to ordered integers preserves real information.

---

## B. Coding solutions

**B1.**
```python
import pandas as pd
df = pd.read_csv("../datasets/telecom_churn.csv")
id_cols = ["customer_id"]
numeric_features = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
binary_features = ["senior_citizen"]
nominal_features = ["contract_type", "internet_service", "payment_method"]
target = "churn"
roles = id_cols + numeric_features + binary_features + nominal_features + [target]
assert sorted(roles) == sorted(df.columns) and len(roles) == len(set(roles))
print("before:", df.shape)
df = df.drop_duplicates()
print("after removing duplicates:", df.shape)
```

**B2.**
```python
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
y = (df["churn"] == "Yes").astype(int)
X = df.drop(columns=["customer_id", "churn"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(X_train.shape, X_test.shape, y_train.shape, y_test.shape)
print(f"churn rate: train {y_train.mean():.3f} | test {y_test.mean():.3f} | all {y.mean():.3f}")
```
Stratification keeps the churn rate almost identical in both splits.

**B3.**
```python
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
y = (df["churn"] == "Yes").astype(int)
X = df.drop(columns=["customer_id", "churn"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train, X_test = X_train.copy(), X_test.copy()

median_tc = X_train["total_charges"].median()            # learned from TRAIN only
mode_is = X_train["internet_service"].mode()[0]
print("learned median total_charges:", median_tc, "| learned mode internet_service:", mode_is)
for part in (X_train, X_test):
    part["total_charges"] = part["total_charges"].fillna(median_tc)
    part["internet_service"] = part["internet_service"].fillna(mode_is)
print("missing left:", X_train.isna().sum().sum(), X_test.isna().sum().sum())
```

**B4.**
```python
import pandas as pd
from sklearn.model_selection import train_test_split
df = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
y = (df["churn"] == "Yes").astype(int)
X = df.drop(columns=["customer_id", "churn"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train = X_train.fillna({"total_charges": X_train["total_charges"].median(),
                          "internet_service": X_train["internet_service"].mode()[0]})
X_test = X_test.fillna({"total_charges": X_train["total_charges"].median(),
                        "internet_service": X_train["internet_service"].mode()[0]})

nominal = ["contract_type", "internet_service", "payment_method"]
X_train = pd.get_dummies(X_train, columns=nominal, dtype=int)
X_test = pd.get_dummies(X_test, columns=nominal, dtype=int).reindex(columns=X_train.columns, fill_value=0)
print(X_train.shape, X_test.shape)
print("identical columns:", list(X_train.columns) == list(X_test.columns))
print(list(X_train.columns))
```
Note that `X_test` is filled with the **training** median (after `X_train` was filled, its median is unchanged, since filling NaNs with the median doesn't change the median). In production code, compute and store the values once, as in B3.

**B5.**
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
df = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
y = (df["churn"] == "Yes").astype(int)
X = df.drop(columns=["customer_id", "churn"])
X_train, X_test, _, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
num = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
med = X_train["total_charges"].median()
X_train, X_test = X_train.copy(), X_test.copy()
X_train["total_charges"] = X_train["total_charges"].fillna(med)
X_test["total_charges"] = X_test["total_charges"].fillna(med)

scaler = StandardScaler().fit(X_train[num])
X_train[num] = scaler.transform(X_train[num])
X_test[num] = scaler.transform(X_test[num])
print("train means:", X_train[num].mean().round(3).tolist())
print("train stds: ", X_train[num].std(ddof=0).round(3).tolist())
print("test means: ", X_test[num].mean().round(3).tolist())
```
**Why correct:** the test set is transformed with the **training** mean and std, exactly as future unseen data would be, so its statistics are only approximately 0 and 1. Making them exactly 0/1 would require using test-set information (leakage).

---

## C. Challenge solutions

**C1. Problems in the colleague's code**
1. **No duplicate removal**, so duplicated customers can land in both splits.
2. **Imputation before the split**: the mean is computed using test rows (contamination). The **mean** is also a poor choice for skewed `total_charges` (use the median).
3. **`internet_service` missing values not handled.**
4. **Scaler fitted on all data before splitting** (contamination).
5. **`customer_id` left in X**: an identifier, and `get_dummies` isn't applied to it, so X contains a text column the model can't use.
6. **`churn_flag` left in X**: X drops `churn` but keeps `churn_flag`, which **is the target**. This is blatant target leakage, giving a perfect but useless model.
7. **No `random_state`**, so results aren't reproducible; **no `stratify`** for a classification target.
8. The relative path omits `../datasets/` (minor).
9. Impossible negative charges are not checked.

**Corrected version**
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
for col in ["monthly_charges", "total_charges"]:                 # rule-based fix, safe before split
    df.loc[df[col] < 0, col] = np.nan
y = (df["churn"] == "Yes").astype(int)
X = df.drop(columns=["customer_id", "churn"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

num = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
nominal = ["contract_type", "internet_service", "payment_method"]
fill = {c: X_train[c].median() for c in num}
fill.update({c: X_train[c].mode()[0] for c in nominal})
X_train, X_test = X_train.fillna(fill), X_test.fillna(fill)

X_train = pd.get_dummies(X_train, columns=nominal, dtype=int)
X_test = pd.get_dummies(X_test, columns=nominal, dtype=int).reindex(columns=X_train.columns, fill_value=0)

scaler = StandardScaler().fit(X_train[num])
X_train[num] = scaler.transform(X_train[num])
X_test[num] = scaler.transform(X_test[num])
print(X_train.shape, X_test.shape, "| NaNs:", X_train.isna().sum().sum() + X_test.isna().sum().sum())
print("leaky/id columns present:", {"churn_flag", "customer_id"} & set(X_train.columns))
```

**C2.**
```python
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

NUM = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
NOMINAL = ["contract_type", "internet_service", "payment_method"]

def prepare(train_df, test_df):
    """Prepare raw churn data. Every learned parameter comes from train_df only."""
    train, test = train_df.copy(), test_df.copy()
    for part in (train, test):                                    # fixed rule, not learned
        for col in ["monthly_charges", "total_charges"]:
            part.loc[part[col] < 0, col] = np.nan
    y_train = (train.pop("churn") == "Yes").astype(int)
    y_test = (test.pop("churn") == "Yes").astype(int)
    train = train.drop(columns=["customer_id"])
    test = test.drop(columns=["customer_id"])

    fill = {c: train[c].median() for c in NUM}                    # learned from train
    fill.update({c: train[c].mode()[0] for c in NOMINAL})
    train, test = train.fillna(fill), test.fillna(fill)

    train = pd.get_dummies(train, columns=NOMINAL, dtype=int)
    test = pd.get_dummies(test, columns=NOMINAL, dtype=int).reindex(columns=train.columns, fill_value=0)

    mu, sd = train[NUM].mean(), train[NUM].std(ddof=0)            # learned from train
    train[NUM] = (train[NUM] - mu) / sd
    test[NUM] = (test[NUM] - mu) / sd
    return train, test, y_train, y_test

raw = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
train_raw, test_raw = train_test_split(raw, test_size=0.2, random_state=42, stratify=raw["churn"])
X_train, X_test, y_train, y_test = prepare(train_raw, test_raw)

checks = {
    "no NaN": bool(X_train.isna().sum().sum() == 0 and X_test.isna().sum().sum() == 0),
    "all numeric": all(pd.api.types.is_numeric_dtype(t) for t in X_train.dtypes),
    "same columns": list(X_train.columns) == list(X_test.columns),
    "lengths match": len(X_train) == len(y_train) and len(X_test) == len(y_test),
}
print(X_train.shape, X_test.shape, checks)
```
Because `prepare` takes the **raw** splits, it can be reused on any new batch of data, which is exactly the role a scikit-learn `Pipeline` plays professionally.

---

## D. Mini-quiz answers

1. **(c)** removing exact duplicates (a fixed rule, nothing learned).
2. **(c)** 4 columns.
3. **(b)** expected.
4. **(b)** largely unaffected.
5. **(b)** 1-D.
