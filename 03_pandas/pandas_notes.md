# Pandas: Theory Notes and Reference

---

## 1. Core concepts

| Concept | Definition |
|---------|------------|
| **Series** | 1-D labelled array: values + index + name + one dtype |
| **DataFrame** | 2-D table: a collection of Series (columns) sharing one index |
| **Index** | Row labels. Default `RangeIndex` 0…n-1; can be IDs, dates, etc. |
| **dtype** | Type of a column: `int64`, `float64`, `bool`, `datetime64`, `category`, text (`object` in pandas 2, `str` in pandas 3) |
| **NaN / NA** | Missing value marker |
| **Vectorised operation** | Operates on a whole column at once (fast), e.g. `df["a"] * 2` |

**Relationship to NumPy:** each column is stored as a NumPy array (or a similar array type). `df.to_numpy()` and `series.to_numpy()` give you the raw arrays.

**Observation / variable vocabulary:**
- A **row** = an **observation** = a **sample** = a **record** = an **instance**.
- A **column** = a **variable** = a **feature** (or the **target**, if it's what we predict).

## 2. The golden rule: most methods return a new object

```python
df.dropna()            # ❌ result thrown away
df = df.dropna()       # ✅
df["c"] = df["c"].fillna(0)   # ✅ (works in pandas 2 and 3)
df["c"].fillna(0, inplace=True)   # ❌ does nothing under pandas 3 copy-on-write
```

## 3. Selection reference

| Goal | Code |
|------|------|
| One column (Series) | `df["col"]` |
| Several columns (DataFrame) | `df[["a", "b"]]` |
| Rows by label | `df.loc[label]`, `df.loc[start:end]` (end **included**) |
| Rows by position | `df.iloc[i]`, `df.iloc[i:j]` (j excluded) |
| Cell | `df.loc[row_label, "col"]`, `df.iloc[i, j]` |
| Filter rows | `df[df["a"] > 5]` |
| Filter + columns | `df.loc[df["a"] > 5, ["a", "b"]]` |
| Multiple conditions | `df[(cond1) & (cond2)]`, `|` or, `~` not. **Parentheses required** |
| In a list | `df[df["c"].isin(["x", "y"])]` |
| Range | `df[df["a"].between(1, 10)]` (inclusive) |
| Readable alternative | `df.query("a > 5 and b == 'x'")` |
| Change values matching a condition | `df.loc[df["a"] < 0, "a"] = np.nan` |

⚠️ Avoid **chained assignment** like `df[df.a > 0]["b"] = 1`. Use `df.loc[df.a > 0, "b"] = 1`.

## 4. Inspection reference

| Method | Tells you |
|--------|-----------|
| `df.shape` | (rows, columns) |
| `df.head(n)`, `df.tail(n)`, `df.sample(n)` | example rows |
| `df.columns`, `df.dtypes` | names and types |
| `df.info()` | types + non-null counts + memory |
| `df.describe()` | numeric summary (count, mean, std, min, quartiles, max) |
| `df.describe(exclude="number")` | text summary (count, unique, top, freq) |
| `s.value_counts(normalize=True, dropna=False)` | frequency of each category |
| `s.nunique()`, `s.unique()` | distinct values |
| `df.isna().sum()` | missing per column |
| `df.duplicated().sum()` | duplicate rows |
| `df.corr(numeric_only=True)` | pairwise correlations |

## 5. Cleaning reference

| Problem | Detect | Fix |
|---------|--------|-----|
| Missing values | `isna().sum()` | `dropna(subset=...)`, `fillna(median/mode/"Unknown")` |
| Duplicates | `duplicated().sum()` | `drop_duplicates(subset=...)` |
| Wrong dtype | `dtypes` | `astype()`, `pd.to_numeric(errors="coerce")`, `pd.to_datetime()` |
| Inconsistent text | `value_counts()` | `.str.strip().str.lower()/.title()`, `replace()` |
| Impossible values | `describe()` min/max, domain knowledge | set to NaN then impute, or drop |
| Outliers | IQR rule, box plots | keep, cap (`clip`), transform (log), or remove, with justification |
| Bad column names | `columns` | `rename(columns={...})` |

## 6. Missing-value strategy guide

```
Is the column mostly (>50–60%) missing?  ──yes──▶ consider dropping the column
            │ no
Is only a tiny % of rows affected and missingness random? ──yes──▶ drop those rows
            │ no
Numeric? ──▶ median (robust) or mean (symmetric data)
Categorical? ──▶ mode, or an explicit "Unknown" category
Might missingness itself be informative? ──▶ add a was_missing indicator column
```

## 7. Transformation reference

| Need | Use |
|------|-----|
| Lookup/translate values | `s.map(dict)` (unmapped → NaN) |
| Swap specific values | `s.replace(dict)` (unmapped unchanged) |
| Custom per-element logic | `s.apply(func)` |
| Custom per-row logic | `df.apply(func, axis=1)` (slow; vectorise where possible) |
| Vectorised if/else | `np.where(cond, a, b)` |
| Numeric → bins | `pd.cut(s, bins, labels)`; equal-frequency bins: `pd.qcut(s, q)` |
| One-hot encode | `pd.get_dummies(df, columns=[...], dtype=int)` |

## 8. GroupBy mental model: split → apply → combine

```python
df.groupby("key")["value"].mean()                      # one stat
df.groupby("key")["value"].agg(["mean", "count"])      # several stats
df.groupby("key").agg(avg=("value", "mean"), n=("id", "count"))   # named
df.groupby(["k1", "k2"])["value"].sum().unstack()      # two keys -> table
df["grp_mean"] = df.groupby("key")["value"].transform("mean")   # back to rows
```

Aggregation functions: `count, size, sum, mean, median, min, max, std, var, nunique, first, last`.

## 9. Combining data

| Function | Analogy | Key parameters |
|----------|---------|----------------|
| `pd.merge(a, b, on, how)` | SQL JOIN | `how="inner"/"left"/"right"/"outer"`, `validate="many_to_one"` |
| `a.join(b)` | merge on index | `how` |
| `pd.concat([a, b])` | stacking | `axis=0` rows / `axis=1` columns, `ignore_index=True` |

**Always check the row count after a merge.**

## 10. Dates

```python
df["date"] = pd.to_datetime(df["date"])          # or read_csv(..., parse_dates=["date"])
df["date"].dt.year / .month / .day / .dayofweek / .day_name() / .quarter
df["date2"] - df["date1"]                         # Timedelta -> .dt.days
df[df["date"] >= "2024-06-01"]                    # filter by date string
df.set_index("date")["x"].resample("MS").sum()    # monthly totals
```

## 11. The EDA question list (memorise this) 🟥

1. **Size:** how many rows and columns? `df.shape`
2. **Missing:** which columns contain missing values, and how many? `df.isna().sum()`
3. **Types:** which columns are numerical, which categorical, which are IDs or dates? `df.dtypes`, `select_dtypes`, `nunique()`
4. **Duplicates:** are there duplicate records? `df.duplicated().sum()`
5. **Distributions:** what does each numeric column look like (centre, spread, skew)? What are the category frequencies? `describe()`, `value_counts()`, histograms
6. **Extremes:** are there unusual or impossible values? min/max, IQR rule, box plots
7. **Relationships:** how do the variables relate to each other and to the target? `corr()`, `groupby(...).mean()`, `crosstab`, scatter plots

Then write down your **findings** and the **cleaning decisions** they imply.

## 12. Error catalogue

| Error / symptom | Cause | Fix |
|-----------------|-------|-----|
| `KeyError: 'Price'` | column name typo or wrong case | check `df.columns`; watch for spaces: `df.columns.str.strip()` |
| `SettingWithCopyWarning` (pandas 2) | chained assignment on a filtered frame | use `.loc[...]` or `.copy()` the filtered frame |
| Change "didn't work" | forgot to assign the result | `df = df.method(...)` |
| `ValueError: cannot convert float NaN to integer` | `astype(int)` with NaN | fill/drop NaN first |
| Merge produced extra rows | duplicate keys | `validate=`, check `key.is_unique` |
| `Unnamed: 0` column appears | saved with the index | `to_csv(index=False)` |
| `TypeError` comparing a date to a string | column still text | `pd.to_datetime` |
| Filter error "truth value of a Series is ambiguous" | used `and`/`or` | use `&`/`|` with parentheses |

> **🔗 Why This Matters for ML:** in your ML course you'll typically write `X = df.drop(columns=["target"])`, `y = df["target"]`, encode categories with `get_dummies` or scikit-learn encoders, and pass the result to a model. Everything on this page goes into getting `df` into a state where those lines work and the model's results can be trusted.
