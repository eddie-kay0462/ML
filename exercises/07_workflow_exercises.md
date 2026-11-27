# Module 7 Exercises: Data Science Workflow

[Solutions](../solutions/07_workflow_solutions.md) · Covers [Module 7](../07_data_science_workflow/README.md)

---

## A. Conceptual questions

**A1.** Define *feature*, *target*, *training set* and *test set* in one sentence each. Why must the test set be kept separate?

**A2.** For each column of `house_prices.csv`, decide whether it's a numerical feature, a nominal categorical feature, an ordinal categorical feature, a binary feature, an identifier, a date, or the target, and how you'd prepare it.

**A3.** Give a concrete example of **target leakage** and one of **train–test contamination**. How do you prevent each?

**A4.** Compare standardisation and min-max normalisation: formula, output range, sensitivity to outliers. Name one model family that needs scaling and one that doesn't.

**A5.** Why is ordinal encoding wrong for a column like `city`, but reasonable for `energy_rating`?

---

## B. Practical coding exercises

Use `telecom_churn.csv` (target: `churn`).

**B1. (Beginner) Roles.** Load the data and build Python lists `id_cols`, `numeric_features`, `binary_features`, `nominal_features` and `target`, covering every column exactly once (use `assert` to check). Remove duplicates.

**B2. (Beginner) X, y and split.** Map `churn` to 1/0 to create `y`; create `X` without the id and target. Split 80/20 with `random_state=42` and `stratify=y`. Print the shapes and the churn rate in each split.

**B3. (Beginner → intermediate) Leakage-safe imputation.** Using the training set only, compute the median of `total_charges` and the mode of `internet_service`; fill missing values in **both** splits with these values. Print the learned values and confirm there are no missing values left.

**B4. (Intermediate) Encoding.** Map `senior_citizen` (already 0/1) as is; one-hot encode `contract_type`, `internet_service` and `payment_method` with `pd.get_dummies`, and make sure train and test end up with **identical columns** in the same order.

**B5. (Intermediate) Scaling.** Standardise the numeric features with `StandardScaler` fitted on train only. Then show that the training means are ≈ 0 and stds ≈ 1, while the test means are not exactly 0. Explain in one sentence why that's correct.

---

## C. Challenge exercises

**C1. Spot the leakage.** A colleague wrote this code. List every methodological problem you can find and rewrite it correctly.
```python
df = pd.read_csv("telecom_churn.csv")
df["total_charges"] = df["total_charges"].fillna(df["total_charges"].mean())
df = pd.get_dummies(df, columns=["contract_type", "internet_service", "payment_method"])
scaler = StandardScaler()
num = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
df[num] = scaler.fit_transform(df[num])
df["churn_flag"] = (df["churn"] == "Yes").astype(int)
X = df.drop(columns=["churn"])
y = df["churn_flag"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
```

**C2. Build a reusable preparation function.** Write `prepare(train_df, test_df)` that takes **raw** training and test DataFrames of the churn data and returns `X_train, X_test, y_train, y_test`, fully prepared (imputed, encoded, scaled), with every learned parameter coming from `train_df` only. Include a guard against impossible negative charges (treat them as missing). Test it, then run the final checklist from the module (no NaNs, all numeric, same columns, shapes match).

---

## D. Mini-quiz

1. Which step is safe **before** the train/test split? (a) fitting a scaler (b) median imputation (c) removing exact duplicate rows (d) choosing one-hot categories from all data
2. One-hot encoding a column with 4 categories (without dropping one) creates: (a) 1 column (b) 3 columns (c) 4 columns (d) 16 columns
3. A test-set value transformed with a min-max scaler fitted on train comes out as 1.07. This is: (a) a bug (b) expected when the value exceeds the training max (c) leakage (d) impossible
4. Tree-based models generally: (a) require scaling (b) are largely unaffected by scaling (c) require min-max specifically (d) can't handle numeric features
5. `y` for a classification task should usually be: (a) 2-D (b) 1-D (c) one-hot encoded for scikit-learn (d) scaled
