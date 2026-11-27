# Prerequisite Checklist: Before You Start Machine Learning

Tick each item only when you can do it **without notes**. The "Where" column points to the material to revisit.

- 🟥 **ESSENTIAL:** be comfortable with this before your ML course starts.
- 🟧 **IMPORTANT:** understand it; mastery can come later.
- 🟦 **OPTIONAL:** revisit during your ML course.

**Rule of thumb:** you're ready when **every 🟥 item** and **most 🟧 items** are ticked.

---

## 1. Python

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | create variables and use int, float, str, bool; convert between types | M1 nb 01 §2–4 |
| ☐ | 🟥 | use arithmetic, comparison, logical and assignment operators correctly (`/` vs `//`, `=` vs `==`) | M1 nb 01 §5 |
| ☐ | 🟥 | manipulate strings and format output with f-strings | M1 nb 01 §6 |
| ☐ | 🟥 | choose between list, tuple, set and dict, and use their main methods | M1 nb 01 §7 |
| ☐ | 🟥 | index and slice sequences, including negative indices and steps | M1 nb 01 §8 |
| ☐ | 🟥 | write `if/elif/else`, `for` and `while` loops; use `range`, `enumerate`, `zip`, `break`, `continue` | M1 nb 02 §1–2 |
| ☐ | 🟥 | write list and dict comprehensions | M1 nb 02 §3 |
| ☐ | 🟥 | write functions with parameters, defaults and return values | M1 nb 02 §4 |
| ☐ | 🟧 | write and use lambda functions | M1 nb 02 §5 |
| ☐ | 🟧 | explain local vs global scope | M1 nb 02 §6 |
| ☐ | 🟥 | read a traceback from the bottom up and fix common errors | M1 nb 03 §1 |
| ☐ | 🟧 | handle exceptions with `try/except` | M1 nb 03 §1 |
| ☐ | 🟥 | import libraries with the standard aliases | M1 nb 03 §2 |
| ☐ | 🟧 | read and write files with `with open(...)` and `pathlib` | M1 nb 03 §3 |
| ☐ | 🟥 | distinguish attributes from methods and recognise the `fit/predict` object pattern | M1 nb 03 §4 |
| ☐ | 🟦 | write my own classes with `__init__` and methods; use inheritance | M1 nb 03 §4 |
| ☐ | 🟧 | write clean, readable code (names, docstrings, small functions) | M1 nb 03 §5 |

## 2. NumPy

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | explain why arrays beat lists for numerical work | M2 nb 01 §2 |
| ☐ | 🟥 | create arrays (`array, zeros, ones, arange, linspace, eye`) | M2 nb 01 §3 |
| ☐ | 🟥 | state `shape`, `ndim`, `size`, `dtype` and read `(n_samples, n_features)` | M2 nb 01 §4 |
| ☐ | 🟥 | index and slice 2-D arrays (`X[:, j]`, `X[:, :-1]`) | M2 nb 01 §5 |
| ☐ | 🟥 | reshape, including `reshape(-1, 1)`, and explain why scikit-learn needs it | M2 nb 01 §6 |
| ☐ | 🟧 | flatten, join (`vstack`/`hstack`) and split arrays | M2 nb 01 §7–8 |
| ☐ | 🟥 | filter with boolean masks using `&`, `|`, `~` | M2 nb 01 §9 |
| ☐ | 🟧 | use fancy indexing to reorder and shuffle consistently | M2 nb 01 §10 |
| ☐ | 🟥 | predict broadcasting results and fix "could not be broadcast" errors | M2 nb 02 §2 |
| ☐ | 🟥 | replace loops with vectorised expressions | M2 nb 02 §3 |
| ☐ | 🟥 | aggregate with `axis=0` / `axis=1` and use `keepdims` | M2 nb 02 §4–5 |
| ☐ | 🟥 | detect and handle NaN/inf (`isnan`, `nanmean`, imputation) | M2 nb 02 §6 |
| ☐ | 🟥 | generate reproducible random numbers with `default_rng(seed)` | M2 nb 02 §7 |
| ☐ | 🟥 | compute dot products, matrix products (`@`) and transposes, and predict output shapes | M2 nb 03 |
| ☐ | 🟥 | implement `X @ w + b` | M2 nb 03 §6 |
| ☐ | 🟦 | solve linear systems / the normal equation | M2 nb 03 §6 |

## 3. Pandas

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | create Series/DataFrames and load CSV files | M3 nb 01 §2–4 |
| ☐ | 🟧 | load Excel files | M3 nb 01 §4 |
| ☐ | 🟥 | inspect with `shape, head, info, describe, dtypes, value_counts` | M3 nb 01 §5–6 |
| ☐ | 🟥 | select with `[]`, `[[...]]`, `loc`, `iloc` and explain the slicing difference | M3 nb 01 §7–8 |
| ☐ | 🟥 | filter with conditions, `isin`, `between`; sort | M3 nb 01 §9–10 |
| ☐ | 🟥 | add, drop and rename columns, assigning results back | M3 nb 02 §1–2 |
| ☐ | 🟥 | detect and handle missing values with a justified strategy | M3 nb 02 §3 |
| ☐ | 🟥 | detect and remove duplicates | M3 nb 02 §4 |
| ☐ | 🟥 | find impossible values and fix them | M3 nb 02 §5 |
| ☐ | 🟥 | change dtypes (`astype`, `to_numeric(errors="coerce")`) | M3 nb 02 §6 |
| ☐ | 🟧 | clean text with `.str` | M3 nb 02 §7 |
| ☐ | 🟥 | use `map`, `replace`, `apply` appropriately | M3 nb 02 §8 |
| ☐ | 🟥 | summarise with `groupby` + `agg` | M3 nb 03 §1 |
| ☐ | 🟧 | use pivot tables, crosstabs and `transform` | M3 nb 03 §1 |
| ☐ | 🟥 | merge and concatenate tables, and verify row counts | M3 nb 03 §2 |
| ☐ | 🟧 | parse dates and derive date features | M3 nb 03 §3 |
| ☐ | 🟥 | export data correctly | M3 nb 03 §4 |
| ☐ | 🟥 | answer the 7 EDA questions for any new dataset | M3 nb 03 §5 |

## 4. Matplotlib

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | use `fig, ax = plt.subplots()` and the Axes methods | M4 nb 01 §2 |
| ☐ | 🟥 | make and interpret line, bar, histogram, scatter and box plots | M4 nb 01 §3–7 |
| ☐ | 🟥 | choose the right chart for a question | M4 nb 01 §9 |
| ☐ | 🟥 | build subplot grids and add titles, labels, legends | M4 nb 02 §1–2 |
| ☐ | 🟧 | annotate, control colours/styles, set figure size, save figures | M4 nb 02 §2–4 |
| ☐ | 🟥 | describe distribution shapes (skew, modality) and use a log transform | M4 nb 02 §6 |
| ☐ | 🟥 | identify outliers visually | M4 nb 02 §7 |
| ☐ | 🟥 | draw and read a correlation heatmap | M4 nb 02 §9 |
| ☐ | 🟧 | use a scatter matrix and pandas `.plot()` | M4 nb 02 §8, §10 |

## 5. Statistics

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | distinguish population vs sample and variable types | stats notes A1–A2 |
| ☐ | 🟥 | compute and interpret mean, median, mode | A3 |
| ☐ | 🟥 | compute and interpret variance and std, including `ddof` | A5 |
| ☐ | 🟥 | compute percentiles, quartiles, IQR; apply the IQR and z-score outlier rules | A6–A8 |
| ☐ | 🟥 | compute probabilities and conditional probabilities from data | B1–B2 |
| ☐ | 🟧 | apply Bayes' theorem | B2 |
| ☐ | 🟥 | recognise the normal distribution and the 68–95–99.7 rule | B5 |
| ☐ | 🟥 / 🟧 | describe Bernoulli (🟥) and binomial (🟧) variables | B6 |
| ☐ | 🟧 | describe the uniform distribution and the Central Limit Theorem | B4–B5 |
| ☐ | 🟥 | explain sampling, standard error, stratification and sampling bias | C1–C2 |
| ☐ | 🟥 | compute and interpret correlation; explain correlation ≠ causation | D2–D3 |
| ☐ | 🟧 | compute covariance | D1 |
| ☐ | 🟧 | explain hypothesis tests, p-values and confidence intervals conceptually | E1–E3 |

## 6. Mathematics

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | rearrange simple equations | notation C1 |
| ☐ | 🟥 | use exponent and logarithm rules, and explain why ML uses logs | C2–C3 |
| ☐ | 🟥 | read Σ notation and translate it into NumPy | C4 |
| ☐ | 🟥 | read standard ML notation ($X$, $\mathbf w$, $\hat y$, $\nabla$, α, $\arg\min$) | C5–C6 |
| ☐ | 🟥 | work with vectors and matrices: dimensions, addition, scalar multiplication | linear algebra A1–A5 |
| ☐ | 🟥 | compute dot products and matrix products by hand for small cases | A7–A8 |
| ☐ | 🟥 | transpose matrices and track shapes through formulas | A9, A11 |
| ☐ | 🟧 | use norms/distances and the identity matrix | A6, A10 |
| ☐ | 🟦 | explain eigenvectors intuitively (for PCA) | A12 |
| ☐ | 🟥 | explain derivatives as slopes / rates of change and apply the basic rules | calculus B4–B6 |
| ☐ | 🟥 | compute partial derivatives and gradients for simple functions | B7–B8 |
| ☐ | 🟧 | apply the chain rule | B9 |
| ☐ | 🟥 | explain and implement gradient descent, and the effect of the learning rate | B10–B11, M6 nb |

## 7. Data science workflow

| ✔ | Priority | I can… | Where |
|---|----------|--------|-------|
| ☐ | 🟥 | list and carry out the 15 workflow steps | M7 notes §2, nb |
| ☐ | 🟥 | separate features (X) from the target (y) and exclude IDs and leaky columns | §3 |
| ☐ | 🟥 | classify features as numerical, nominal, ordinal or binary | §4 |
| ☐ | 🟥 | split into train/test with `random_state` (and `stratify` for classification) | §5 |
| ☐ | 🟥 | explain and prevent data leakage | §6 |
| ☐ | 🟥 | fit preprocessing on train only and apply it to both sets | §6, nb step 14 |
| ☐ | 🟥 | standardise and min-max normalise, by hand and with scikit-learn | §7 |
| ☐ | 🟥 | one-hot, ordinal and binary encode categorical variables | §8 |
| ☐ | 🟧 | compare a model with a simple baseline | nb |
| ☐ | 🟦 | build a scikit-learn Pipeline / ColumnTransformer | §10, nb preview |

## 8. Integrated evidence

| ✔ | Evidence |
|---|----------|
| ☐ | Projects 1–4 completed, each scoring ≥ 10/15 on the project rubric |
| ☐ | Module exercises ≥ 70% for all 7 modules |
| ☐ | Final Readiness Assessment ≥ 70 with every area ≥ 60% |
