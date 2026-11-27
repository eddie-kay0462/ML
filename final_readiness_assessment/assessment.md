# Final Readiness Assessment: Am I Ready for Machine Learning?

**Rules:** closed-book for Parts A and B (no notes, no searching). Parts C–F: you may use Python and the official library documentation, but **not** this handbook's notebooks or solutions. Suggested time: **4 hours** in total (A+B: 60 min; C+D+E: 90 min; F: 90 min). Record your answers in a notebook created inside this folder.

Marking: see [README.md](README.md). Answers: [answer_key.md](answer_key.md). **Don't open it until you've finished.**

| Part | Topic coverage | Points |
|------|----------------|--------|
| A | Multiple choice: all areas | 20 |
| B | Conceptual: statistics, linear algebra, calculus, data preparation | 16 |
| C | Python coding | 12 |
| D | NumPy and pandas exercises | 20 |
| E | Data visualisation tasks | 10 |
| F | Mini EDA project | 22 |
| | **Total** | **100** |

---

## Part A: Multiple choice (20 × 1 point)

**Python**

A1. What does `[n * 2 for n in range(1, 6) if n % 2 == 1]` produce?
(a) `[2, 6, 10]` (b) `[2, 4, 6, 8, 10]` (c) `[1, 3, 5]` (d) `[4, 8]`

A2. After `a = {"x": 1}; b = a; b["y"] = 2`, what is `a`?
(a) `{"x": 1}` (b) `{"x": 1, "y": 2}` (c) `{"y": 2}` (d) error

A3. A function ends without a `return` statement. Calling it returns:
(a) `0` (b) `False` (c) `None` (d) the last computed value

A4. `int(7.8)` evaluates to:
(a) 8 (b) 7 (c) 7.8 (d) error

**NumPy**

A5. `X` has shape `(100, 3)`. The shape of `X.mean(axis=0)` is:
(a) `(100,)` (b) `(3,)` (c) `(100, 3)` (d) `()`

A6. Which operation raises an error?
(a) `np.ones((4, 3)) + np.ones(3)` (b) `np.ones((4, 3)) + np.ones((4, 1))` (c) `np.ones((4, 3)) + np.ones(4)` (d) `np.ones((4, 3)) * 2`

A7. `np.arange(10).reshape(2, -1)` has shape:
(a) `(2, 5)` (b) `(5, 2)` (c) `(2, 10)` (d) error

A8. `(5, 2) @ (2, 4)` produces shape:
(a) `(5, 4)` (b) `(2, 2)` (c) `(5, 2)` (d) error

**Pandas**

A9. With a default integer index, `df.loc[2:5]` returns how many rows?
(a) 3 (b) 4 (c) 5 (d) 6

A10. Which correctly keeps rows where `age > 30` **and** `city == "Accra"`?
(a) `df[df.age > 30 and df.city == "Accra"]` (b) `df[(df.age > 30) & (df.city == "Accra")]` (c) `df[(df.age > 30) | (df.city == "Accra")]` (d) `df.loc[df.age > 30, df.city == "Accra"]`

A11. `df["col"].fillna(0)` on its own line (not assigned) will:
(a) fill the column in `df` (b) return a new Series and leave `df` unchanged (c) raise an error (d) drop the missing rows

A12. `df.groupby("region")["sales"].sum()` returns:
(a) a single number (b) a Series indexed by region (c) a list (d) a DataFrame with one row per sale

**Matplotlib**

A13. The best chart to show how one numeric variable is distributed is a:
(a) pie chart (b) line chart (c) histogram (d) scatter plot

A14. In `fig, axes = plt.subplots(2, 2)`, the bottom-left plot is:
(a) `axes[0, 1]` (b) `axes[1, 0]` (c) `axes[2, 1]` (d) `axes[1, 1]`

**Statistics**

A15. Incomes have mean 6,000 and median 4,000. The distribution is most likely:
(a) symmetric (b) left-skewed (c) right-skewed (d) uniform

A16. Which is **not** affected by a single extreme outlier?
(a) mean (b) range (c) standard deviation (d) interquartile range

A17. A p-value of 0.003 means:
(a) a 0.3% probability that the null hypothesis is true (b) if the null hypothesis were true, data this extreme would occur about 0.3% of the time (c) the effect is large (d) the result is caused by chance

**Linear algebra and calculus**

A18. $[1, 2, 3] \cdot [2, 0, -1] =$
(a) −1 (b) 1 (c) 5 (d) `[2, 0, -3]`

A19. The derivative of $f(x) = 4x^3 - 2x$ is:
(a) $12x^2 - 2$ (b) $4x^2 - 2$ (c) $12x^3 - 2$ (d) $x^4 - x^2$

A20. In gradient descent, if $\frac{\partial J}{\partial w} > 0$ at the current $w$, the update will:
(a) increase $w$ (b) decrease $w$ (c) leave $w$ unchanged (d) reset $w$ to zero

---

## Part B: Conceptual questions (8 × 2 points)

Answer each in 2–5 sentences.

**B1. (Statistics)** Explain the difference between standard deviation and interquartile range. When would you prefer the IQR?

**B2. (Statistics)** A dataset shows that people who carry lighters are more likely to develop lung disease. Explain why this doesn't show that lighters cause lung disease, using the word "confounder".

**B3. (Statistics)** From a crosstab you find P(default | missed a payment last year) = 0.32 and P(default) = 0.08. What does this tell you about "missed a payment" as a feature for a default-prediction model?

**B4. (Linear algebra)** For a linear model $\hat{\mathbf y} = X\mathbf w + b$ with 500 samples and 12 features, give the shapes of $X$, $\mathbf w$, $b$ and $\hat{\mathbf y}$, and explain what one row of $X$ represents.

**B5. (Calculus)** Explain in plain language what the gradient of a loss function is and how gradient descent uses it. Include the update rule.

**B6. (Data preparation)** Explain **data leakage** and give two different examples.

**B7. (Data preparation)** Why do we fit a `StandardScaler` on the training data only, and then use it to transform both training and test data?

**B8. (Data preparation)** Which encoding would you use for (a) `payment_method` with 4 values, (b) `satisfaction` = Low/Medium/High, (c) `is_member` = Yes/No? Justify each briefly.

---

## Part C: Python coding (3 × 4 points)

**C1.** Write a function `clean_scores(raw)` that takes a list of strings like `["78", " 91", "abc", "", "65.5", "-5", "104"]` and returns a list of floats, keeping only values that convert successfully **and** lie in [0, 100]. Use `try/except`. Show the result for the example.

**C2.** Write a function `confusion_counts(y_true, y_pred)` that returns a dictionary `{"TP": ..., "FP": ..., "TN": ..., "FN": ...}` for 0/1 labels, and use it to compute accuracy for `y_true = [1, 0, 1, 1, 0, 0, 1, 0]`, `y_pred = [1, 0, 0, 1, 0, 1, 1, 0]`.

**C3.** Given `records = [{"name": "Ama", "dept": "Data", "salary": 5200}, {"name": "Kofi", "dept": "Eng", "salary": 6100}, {"name": "Esi", "dept": "Data", "salary": 4800}, {"name": "Yaw", "dept": "Eng", "salary": 7000}, {"name": "Akua", "dept": "HR", "salary": 3900}]`, use plain Python (no pandas) to build a dictionary with the **average salary per department**, then print the departments sorted by average salary, highest first.

---

## Part D: NumPy and pandas (5 × 4 points)

**D1. (NumPy)** Create `rng = np.random.default_rng(7)` and `M = rng.integers(0, 100, size=(6, 4))`. Compute: (a) the column means; (b) the row maxima; (c) `M` standardised column-wise using broadcasting; (d) the number of entries greater than 50 in each row.

**D2. (NumPy)** Given `X = np.array([[1, 2], [3, 4], [5, 6]])`, `w = np.array([0.5, -1.0])`, `b = 2.0`, `y = np.array([0.0, -1.0, -2.0])`: compute the predictions `X @ w + b`, the MSE, and the gradient $\frac{2}{n}X^T(\hat y - y)$. State every shape.

**D3. (pandas)** Load `../datasets/telecom_churn.csv`. Report: the number of rows and columns; the missing values per column; the number of duplicate rows; the dtypes; and which columns are numerical vs categorical (treat `senior_citizen` correctly and explain your choice).

**D4. (pandas)** On the churn data (duplicates removed), compute the **churn rate** (% of "Yes") by `contract_type`, by `internet_service`, and by `senior_citizen`, each sorted from highest to lowest. Which single feature separates churners best?

**D5. (pandas)** Create `tenure_group` with `pd.cut` using bins 0–12, 13–24, 25–48, 49–72 months, and produce a pivot table of churn rate with tenure groups as rows and contract types as columns. Describe the pattern in one sentence.

---

## Part E: Data visualisation (2 × 5 points)

**E1.** Using the churn data, create a single figure with two subplots: (a) box plots of `monthly_charges` for churned vs non-churned customers; (b) a bar chart of churn rate by `contract_type`, with percentage labels on the bars. Title, label and interpret the figure (2–3 sentences).

**E2.** Make a scatter plot of `tenure_months` vs `total_charges`, coloured by `internet_service`, with a legend. Explain in 2–3 sentences why the points form fan-shaped bands, and identify any point that looks impossible.

---

## Part F: Mini EDA project (22 points)

**Scenario:** a telecom company wants to predict which customers will **churn** (cancel their contract). You're given `telecom_churn.csv`. Produce a short, complete EDA and an ML-ready dataset.

Your notebook must contain:

1. **(3 pts) Inspection and audit:** size, dtypes, missing values, duplicates, unusual or impossible values, each with a written conclusion.
2. **(4 pts) Cleaning, with justification:** duplicates, impossible values, and a missing-value strategy (which may happen after the split; see step 5). Explain every decision.
3. **(5 pts) Exploration:** at least **four** well-labelled charts covering the target balance, a numeric feature's distribution, a numeric-feature-vs-churn comparison and a categorical-feature-vs-churn comparison, plus correlations among the numeric features. Interpret each chart.
4. **(2 pts) Statistics:** compare the mean tenure of churners and non-churners and state (with a permutation test **or** t-test) whether the difference is likely to be real.
5. **(6 pts) ML preparation:** define X and y; stratified 80/20 split (`random_state=42`); impute, encode and scale **without leakage**; run the final checklist; export `output/churn_train.csv` and `output/churn_test.csv`.
6. **(2 pts) Summary:** 5 bullet-point findings, plus one sentence on what kind of ML task this is and why accuracy alone might be a misleading metric here.
