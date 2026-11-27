# Final Readiness Assessment: Answer Key

[Back to the assessment](assessment.md) · [Grading rubric](README.md#grading-rubric)

All code below was executed from this folder; the numbers quoted come from those runs.

---

## Part A: Multiple choice (1 point each)

| Q | Answer | Explanation |
|---|--------|-------------|
| A1 | **(a)** `[2, 6, 10]` | odd n = 1, 3, 5, each doubled |
| A2 | **(b)** | `b` is an alias for the same dict |
| A3 | **(c)** `None` | |
| A4 | **(b)** 7 | `int()` truncates |
| A5 | **(b)** `(3,)` | axis 0 (rows) is collapsed |
| A6 | **(c)** | `(4,3)` vs `(4,)`: trailing dims 3 ≠ 4 |
| A7 | **(a)** `(2, 5)` | |
| A8 | **(a)** `(5, 4)` | |
| A9 | **(b)** 4 | `loc` includes the end: labels 2, 3, 4, 5 |
| A10 | **(b)** | `&` with parentheses |
| A11 | **(b)** | returns a new object; assign it back |
| A12 | **(b)** | |
| A13 | **(c)** histogram | |
| A14 | **(b)** `axes[1, 0]` | row 1, column 0 |
| A15 | **(c)** right-skewed | mean > median |
| A16 | **(d)** IQR | based on quartiles |
| A17 | **(b)** | the definition of a p-value |
| A18 | **(a)** −1 | 2 + 0 − 3 |
| A19 | **(a)** $12x^2 - 2$ | |
| A20 | **(b)** decrease | $w \leftarrow w - \alpha \cdot (\text{positive})$ |

---

## Part B: Conceptual (2 points each; 1 for the core idea, 1 for precision or example)

**B1.** The standard deviation measures the typical distance of values from the **mean** and uses every value, so extreme values inflate it. The IQR is the width of the middle 50% (Q3 − Q1) and ignores the tails. Prefer the IQR for **skewed data or data with outliers** (e.g. incomes, house prices), and for outlier detection.

**B2.** Smoking is a **confounder**: smokers are more likely to carry lighters *and* more likely to develop lung disease. The association between lighters and disease runs through this third variable; removing lighters wouldn't change disease risk. Only controlling for smoking (or a randomised experiment) could separate the effects.

**B3.** Customers who missed a payment are 4 times more likely to default than average (0.32 vs 0.08). The feature **strongly changes the probability of the target**, so it's likely to be very predictive. (Check that it's known at prediction time, so it isn't leakage.)

**B4.** $X$: (500, 12); $\mathbf w$: (12,); $b$: scalar; $\hat{\mathbf y}$: (500,). One row of $X$ is **one sample** (e.g. one customer or house): its 12 feature values.

**B5.** The gradient is the vector of partial derivatives of the loss with respect to each parameter. It points in the direction in which the loss **increases** fastest, and its size shows how steep the slope is. Gradient descent repeatedly steps in the **opposite** direction to reduce the loss: $\mathbf w \leftarrow \mathbf w - \alpha\nabla J(\mathbf w)$, where α is the learning rate.

**B6.** Data leakage is when information that won't be available at prediction time, or information from the test set, influences training, which makes evaluation over-optimistic. Examples: (1) **target leakage**, using `refund_issued` to predict churn, when refunds happen *because* customers left; (2) **train–test contamination**, imputing with a mean computed on the full dataset before splitting. Also: duplicates spread across train and test; random splits of time-ordered data.

**B7.** The test set simulates future, unseen data. A scaler fitted on all data would use the test set's mean and std (leakage), making results optimistic. Fitting on train and applying the **same** parameters to test mirrors deployment, where new data must be transformed with parameters learned earlier.

**B8.** (a) **One-hot**: nominal, no order, few categories. (b) **Ordinal** encoding, Low = 0, Medium = 1, High = 2: the categories have a natural order. (c) **Binary** 1/0: two values.

---

## Part C: Python coding (4 points each)

**C1.**
```python
def clean_scores(raw):
    out = []
    for item in raw:
        try:
            value = float(item)
        except (ValueError, TypeError):
            continue
        if 0 <= value <= 100:
            out.append(value)
    return out

print(clean_scores(["78", " 91", "abc", "", "65.5", "-5", "104"]))   # [78.0, 91.0, 65.5]
```
*(`float(" 91")` handles the surrounding space automatically.)* Marking: 2 points for a working try/except, 1 for the range check, 1 for the correct output.

**C2.**
```python
def confusion_counts(y_true, y_pred):
    counts = {"TP": 0, "FP": 0, "TN": 0, "FN": 0}
    for t, p in zip(y_true, y_pred):
        if t == 1 and p == 1:
            counts["TP"] += 1
        elif t == 0 and p == 1:
            counts["FP"] += 1
        elif t == 0 and p == 0:
            counts["TN"] += 1
        else:
            counts["FN"] += 1
    return counts

c = confusion_counts([1, 0, 1, 1, 0, 0, 1, 0], [1, 0, 0, 1, 0, 1, 1, 0])
print(c)                                                     # TP 3, FP 1, TN 3, FN 1
print("accuracy:", (c["TP"] + c["TN"]) / sum(c.values()))   # 0.75
```

**C3.**
```python
records = [{"name": "Ama", "dept": "Data", "salary": 5200}, {"name": "Kofi", "dept": "Eng", "salary": 6100},
           {"name": "Esi", "dept": "Data", "salary": 4800}, {"name": "Yaw", "dept": "Eng", "salary": 7000},
           {"name": "Akua", "dept": "HR", "salary": 3900}]
totals, counts = {}, {}
for r in records:
    totals[r["dept"]] = totals.get(r["dept"], 0) + r["salary"]
    counts[r["dept"]] = counts.get(r["dept"], 0) + 1
averages = {d: totals[d] / counts[d] for d in totals}
for dept, avg in sorted(averages.items(), key=lambda kv: kv[1], reverse=True):
    print(f"{dept}: {avg:,.0f}")                             # Eng 6,550; Data 5,000; HR 3,900
```

---

## Part D: NumPy and pandas (4 points each)

**D1.**
```python
import numpy as np
rng = np.random.default_rng(7)
M = rng.integers(0, 100, size=(6, 4))
print(M)
print("(a) column means:", M.mean(axis=0).round(2))
print("(b) row maxima:  ", M.max(axis=1))
Z = (M - M.mean(axis=0)) / M.std(axis=0)
print("(c) standardised column means:", Z.mean(axis=0).round(6), "| stds:", Z.std(axis=0).round(6))
print("(d) entries > 50 per row:", (M > 50).sum(axis=1))
```

**D2.**
```python
import numpy as np
X = np.array([[1, 2], [3, 4], [5, 6]])     # (3, 2)
w = np.array([0.5, -1.0])                  # (2,)
b = 2.0                                    # scalar
y = np.array([0.0, -1.0, -2.0])            # (3,)
y_hat = X @ w + b                          # (3,)
mse = np.mean((y_hat - y) ** 2)            # scalar
grad = (2 / len(y)) * X.T @ (y_hat - y)    # (2,3) @ (3,) -> (2,)
print("predictions:", y_hat)               # [0.5, -0.5, -1.5]
print("MSE:", mse)                         # 0.25
print("gradient:", grad, grad.shape)       # [3. 4.] (2,)
```
By hand: $\hat y_1 = 0.5 - 2 + 2 = 0.5$; all three errors are +0.5, so MSE = 0.25; gradient = (2/3)·[1+3+5, 2+4+6]·0.5 = [3, 4].

**D3.**
```python
import pandas as pd
churn = pd.read_csv("../datasets/telecom_churn.csv")
print("shape:", churn.shape)
print(churn.isna().sum()[churn.isna().sum() > 0])
print("duplicate rows:", churn.duplicated().sum())
print(churn.dtypes)
numeric = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
categorical = ["contract_type", "internet_service", "payment_method", "senior_citizen", "churn"]
print("numeric:", numeric, "\ncategorical:", categorical)
```
608 rows × 10 columns; missing values in `internet_service` (12) and `total_charges` (18); **8** duplicate rows. `senior_citizen` is stored as an integer but is a **binary categorical** flag (0/1): averaging or scaling it as a measurement makes little sense, though as a 0/1 column it can enter a model directly. `customer_id` is an identifier.

**D4.**
```python
import pandas as pd
churn = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
churn["churned"] = (churn["churn"] == "Yes").astype(int)
for col in ["contract_type", "internet_service", "senior_citizen"]:
    print((churn.groupby(col)["churned"].mean() * 100).sort_values(ascending=False).round(1), "\n")
```
`contract_type` separates churners best: about **49%** of month-to-month customers churn versus about 24% (one year) and 17% (two year). Internet service and senior status show smaller differences.

**D5.**
```python
import pandas as pd
churn = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
churn["churned"] = (churn["churn"] == "Yes").astype(int)
churn["tenure_group"] = pd.cut(churn["tenure_months"], bins=[0, 12, 24, 48, 72],
                               labels=["0-12", "13-24", "25-48", "49-72"])
pivot = pd.pivot_table(churn, values="churned", index="tenure_group", columns="contract_type",
                       aggfunc="mean", observed=True)
print((pivot * 100).round(1))
```
**Pattern:** churn falls as tenure increases within every contract type, and month-to-month customers churn most in every tenure group. Short-tenure month-to-month customers are the highest-risk segment.

---

## Part E: Visualisation (5 points each: 3 for correct, labelled charts; 2 for interpretation)

**E1.**
```python
import pandas as pd
import matplotlib.pyplot as plt
churn = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
rate = (churn.assign(c=churn["churn"] == "Yes").groupby("contract_type")["c"].mean() * 100)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
axes[0].boxplot([churn.loc[churn["churn"] == k, "monthly_charges"] for k in ["No", "Yes"]],
                tick_labels=["Stayed", "Churned"])
axes[0].set(title="Monthly charges by churn status", ylabel="monthly charges")
bars = axes[1].bar(rate.index, rate.values, color="#257de0")
axes[1].bar_label(bars, fmt="%.0f%%", padding=3)
axes[1].set(title="Churn rate by contract type", ylabel="% churned", ylim=(0, 100))
fig.suptitle("What distinguishes customers who churn?")
fig.tight_layout()
plt.show()
print(churn.groupby("churn")["monthly_charges"].median())
```
**Interpretation:** churned customers have somewhat higher monthly charges (higher median), partly because more of them have fibre internet. Churn is dramatically higher on month-to-month contracts (≈ 49%) than on one-year (≈ 24%) or two-year (≈ 17%) contracts, so contract type is the clearest single signal.

**E2.**
```python
import pandas as pd
import matplotlib.pyplot as plt
churn = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
fig, ax = plt.subplots(figsize=(8, 5))
for svc, colour in [("Fiber", "#257de0"), ("DSL", "#f47230"), ("No internet", "#00b894")]:
    sub = churn[churn["internet_service"] == svc]
    ax.scatter(sub["tenure_months"], sub["total_charges"], s=12, alpha=0.6, color=colour, label=svc)
ax.set(title="Tenure vs total charges", xlabel="tenure (months)", ylabel="total charges")
ax.legend(title="internet service")
plt.show()
print(churn.loc[churn["total_charges"] < 0, ["customer_id", "tenure_months", "monthly_charges", "total_charges"]])
```
**Interpretation:** total charges ≈ monthly charge × tenure, so each internet-service group forms a band whose slope is its typical monthly charge (Fiber steepest, "No internet" flattest). The bands widen with tenure, giving the fan shape. One customer has **negative** monthly and total charges, which is impossible for a bill and is a data error to treat as missing.

---

## Part F: Mini EDA project (22 points): model solution

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Inspection and audit
raw = pd.read_csv("../datasets/telecom_churn.csv")
print("shape:", raw.shape, "| duplicates:", raw.duplicated().sum())
print(raw.isna().sum()[raw.isna().sum() > 0])
print(raw.describe().round(2))

# 2. Cleaning (rule-based steps only, before the split)
df = raw.drop_duplicates().copy()
neg = (df["monthly_charges"] < 0) | (df["total_charges"] < 0)
print("impossible negative charges:", neg.sum())
df.loc[neg, ["monthly_charges", "total_charges"]] = np.nan
print("extreme support calls:", sorted(df.loc[df["support_calls"] > 10, "support_calls"].tolist()))
df["churned"] = (df["churn"] == "Yes").astype(int)

# 3. Exploration
print("churn rate:", round(df["churned"].mean(), 3))
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
df["churn"].value_counts().plot(kind="bar", ax=axes[0, 0], rot=0, color="#257de0",
                                title="Target balance", ylabel="customers")
axes[0, 1].hist(df["tenure_months"], bins=24, color="#257de0", edgecolor="white")
axes[0, 1].set(title="Tenure distribution", xlabel="months", ylabel="customers")
axes[1, 0].boxplot([df.loc[df["churn"] == k, "tenure_months"] for k in ["No", "Yes"]], tick_labels=["Stayed", "Churned"])
axes[1, 0].set(title="Tenure by churn status", ylabel="months")
(df.groupby("contract_type")["churned"].mean() * 100).plot(kind="bar", ax=axes[1, 1], rot=0, color="#257de0",
                                                          title="Churn rate by contract", ylabel="% churned")
fig.tight_layout()
plt.show()
num = ["tenure_months", "monthly_charges", "total_charges", "support_calls"]
print(df[num + ["churned"]].corr().round(2))

# 4. Statistics: is the tenure difference real?
stay = df.loc[df["churned"] == 0, "tenure_months"].to_numpy()
left = df.loc[df["churned"] == 1, "tenure_months"].to_numpy()
obs = stay.mean() - left.mean()
rng = np.random.default_rng(42)
pooled = np.concatenate([stay, left])
perm = np.array([(lambda p: p[:len(stay)].mean() - p[len(stay):].mean())(rng.permutation(pooled)) for _ in range(5000)])
print(f"mean tenure stayed {stay.mean():.1f} vs churned {left.mean():.1f}; diff {obs:.1f}; "
      f"permutation p = {np.mean(np.abs(perm) >= abs(obs)):.4f}")

# 5. ML preparation (no leakage)
y = df["churned"]
X = df.drop(columns=["customer_id", "churn", "churned"])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
nominal = ["contract_type", "internet_service", "payment_method"]
fill = {c: X_train[c].median() for c in num}
fill.update({c: X_train[c].mode()[0] for c in nominal})
X_train, X_test = X_train.fillna(fill), X_test.fillna(fill)
X_train = pd.get_dummies(X_train, columns=nominal, dtype=int)
X_test = pd.get_dummies(X_test, columns=nominal, dtype=int).reindex(columns=X_train.columns, fill_value=0)
scaler = StandardScaler().fit(X_train[num])
X_train[num] = scaler.transform(X_train[num])
X_test[num] = scaler.transform(X_test[num])

checks = {"no NaN": bool(X_train.isna().sum().sum() + X_test.isna().sum().sum() == 0),
          "numeric": all(pd.api.types.is_numeric_dtype(t) for t in X_train.dtypes),
          "same columns": list(X_train.columns) == list(X_test.columns),
          "churn rate train/test": (round(float(y_train.mean()), 3), round(float(y_test.mean()), 3))}
print(checks)
Path("output").mkdir(exist_ok=True)
X_train.assign(churned=y_train).to_csv("output/churn_train.csv", index=False)
X_test.assign(churned=y_test).to_csv("output/churn_test.csv", index=False)
print("train", X_train.shape, "| test", X_test.shape)
```

**Model summary (step 6):**
- 8 duplicates removed (600 customers); 1 customer with impossible negative charges set to missing; 12 missing internet-service values and about 18 missing total charges imputed with training-set modes and medians.
- About **36.5%** of customers churned: the classes are imbalanced but not extremely so.
- **Contract type** is the strongest signal: ≈ 49% churn on month-to-month versus ≈ 17% on two-year contracts.
- **Tenure** is much shorter for churners (≈ 28 vs ≈ 41 months on average); a permutation test gives p < 0.001 (none of 5,000 shuffles produced a difference that large), so the difference is very unlikely to be chance.
- More **support calls** are associated with churn (positive correlation with the churn flag); two customers with 25+ calls are extreme and need checking.
- **ML task:** binary **classification**. Accuracy alone can mislead because a model that predicts "No churn" for everyone already scores ≈ 63%. Precision and recall for the churn class (finding churners) matter more to the business.

**Part F marking guide**

| Step | Full marks require |
|------|--------------------|
| 1 (3) | duplicates, missing values, negative charges **and** extreme support calls identified |
| 2 (4) | every decision justified; rule-based fixes before the split, learned ones after |
| 3 (5) | ≥ 4 labelled charts covering the four required views + correlations, each interpreted |
| 4 (2) | correct test and a correct conclusion in words |
| 5 (6) | stratified split; train-only imputation/encoding/scaling; aligned columns; checklist; export |
| 6 (2) | 5 findings with numbers; correct task type and accuracy caveat |
