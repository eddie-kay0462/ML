# Module 3 Solutions: Pandas

[Back to exercises](../exercises/03_pandas_exercises.md)

---

## A. Conceptual answers

**A1.** A **Series** is a 1-D labelled array (one column); a **DataFrame** is a 2-D table of Series sharing an index. `df["a"]` returns a Series (1-D, shape `(n,)`); `df[["a"]]` returns a DataFrame (2-D, shape `(n, 1)`). scikit-learn expects features `X` to be 2-D and the target `y` to be 1-D, so you'd use `df[["a"]]` for a single feature and `df["target"]` for y.

**A2.** `loc` selects by **label** and **includes** the end of a slice; `iloc` selects by integer **position** and **excludes** the end. With a default index, `df.loc[0:4]` returns **5** rows (labels 0–4) and `df.iloc[0:4]` returns **4** rows (positions 0–3).

**A3.**
- **Drop rows** (`dropna`): very few rows affected and the missingness looks random, e.g. 0.5% of rows missing the target.
- **Impute with median/mean/mode** (`fillna`): moderate missingness in a useful feature, e.g. median for a skewed numeric column like income; mode for a category.
- **Explicit "Unknown" category / missing indicator**: when missingness itself may carry information, e.g. an "energy rating not provided" flag.
- (Also: **drop the column** when most values are missing.)

**A4.** A duplicated row can land in both the training and the test set. The model is then tested on an example it has already seen, which inflates the test score (a form of **data leakage**). Duplicates also over-weight some observations during training.

**A5.** The right table has **duplicate keys** (some customers appear more than once), so each matching order was repeated once per duplicate, adding 150 extra rows. Catch it by checking `customers["customer_id"].is_unique`, by passing `validate="many_to_one"` to `merge` (which raises an error), and by always comparing row counts before and after merging.

---

## B. Coding solutions

**B1.**
```python
import pandas as pd
df = pd.read_csv("../datasets/house_prices.csv")
print("rows, cols:", df.shape)
print(list(df.columns))
print(df.dtypes)
print(df.isna().sum())
print("duplicates:", df.duplicated().sum())
```
Expected: `(810, 12)`; missing values in `size_sqm` (31), `distance_to_center_km` (16) and `energy_rating` (20); **10** duplicate rows.

**B2.**
```python
import pandas as pd
df = pd.read_csv("../datasets/house_prices.csv")

print(df.loc[:4, ["house_id", "city", "price"]])                            # (a) labels 0..4 -> 5 rows
n = ((df["property_type"] == "Detached") & (df["city"] == "Northbridge")).sum()
print("(b) detached in Northbridge:", n)
apts = df[df["property_type"] == "Apartment"]
print(apts.nlargest(5, "price")[["house_id", "size_sqm", "price"]])         # (c)
cond = df["city"].isin(["Lakeside", "Hillview"]) & (df["bedrooms"] >= 3)
print("(d)", cond.sum())
```

**B3.**
```python
import pandas as pd
df = pd.read_csv("../datasets/house_prices.csv")

df = df.drop_duplicates()                                                   # (a)
for col in ["size_sqm", "distance_to_center_km"]:                           # (b)
    df[col] = df[col].fillna(df[col].median())
df["energy_rating"] = df["energy_rating"].fillna("Unknown")                 # (c)
df["listing_date"] = pd.to_datetime(df["listing_date"])                     # (d)
df["listing_month"] = df["listing_date"].dt.month
print(df.shape)
print("missing values left:", df.isna().sum().sum())                        # (e) 0
```

**B4.**
```python
import pandas as pd
df = pd.read_csv("../datasets/house_prices.csv").drop_duplicates()
for col in ["size_sqm", "distance_to_center_km"]:
    df[col] = df[col].fillna(df[col].median())
df["energy_rating"] = df["energy_rating"].fillna("Unknown")

print(df.groupby("city")["price"].median().sort_values(ascending=False))             # (a)
print(df.groupby("property_type").agg(count=("house_id", "count"),
                                      mean_size=("size_sqm", "mean"),
                                      mean_price=("price", "mean")).round(0))        # (b)
pivot = pd.pivot_table(df, values="price", index="city", columns="property_type", aggfunc="mean")
print(pivot.round(-3))                                                               # (c)
print(df.groupby("city")["has_garage"].apply(lambda s: (s == "Yes").mean()).round(3))  # (d)
```
Northbridge is the most expensive city and Riverton the cheapest (consistent with how the data was simulated). For (d), an equivalent approach is `pd.crosstab(df["city"], df["has_garage"], normalize="index")`.

**B5.**
```python
import numpy as np
import pandas as pd
df = pd.read_csv("../datasets/house_prices.csv").drop_duplicates()
df["size_sqm"] = df["size_sqm"].fillna(df["size_sqm"].median())
df["energy_rating"] = df["energy_rating"].fillna("Unknown")

df["price_per_sqm"] = df["price"] / df["size_sqm"]                                        # (a)
df["energy_score"] = df["energy_rating"].map({"A": 5, "B": 4, "C": 3, "D": 2, "E": 1})    # (b) Unknown -> NaN
df["size_band"] = pd.cut(df["size_sqm"], bins=[0, 80, 120, 180, np.inf],
                         labels=["<80", "80-120", "120-180", "180+"], right=False)        # (c)
print(df[["size_sqm", "price_per_sqm", "energy_rating", "energy_score", "size_band"]].head())
print(df["size_band"].value_counts().sort_index())                                       # (d)
print("energy_score NaN (the Unknowns):", df["energy_score"].isna().sum())
```
Using `np.inf` as the last edge guarantees that even the 4,500 m² data-entry error falls into a band instead of becoming NaN.

---

## C. Challenge solutions

**C1.**
```python
import pandas as pd
sales = pd.read_csv("../datasets/retail_sales.csv")
customers = pd.read_csv("../datasets/customers.csv")

# 1. clean
sales = sales.drop_duplicates()
sales["region"] = sales["region"].str.strip().str.title()
sales["quantity"] = sales["quantity"].fillna(sales["quantity"].median())
sales["payment_method"] = sales["payment_method"].fillna("Unknown")
# 2. revenue
sales["revenue"] = sales["unit_price"] * sales["quantity"] * (1 - sales["discount_pct"] / 100)
# 3. merge with validation
n_before = len(sales)
sales = sales.merge(customers[["customer_id", "segment"]], on="customer_id", how="left", validate="many_to_one")
assert len(sales) == n_before

# 4a
print(sales.groupby("region")["revenue"].sum().sort_values(ascending=False).round(0))
# 4b
print(sales.groupby("segment")["revenue"].mean().sort_values(ascending=False).round(2))
# 4c
sales["order_date"] = pd.to_datetime(sales["order_date"])
monthly = sales.groupby(sales["order_date"].dt.month)["revenue"].sum()
print("best month:", monthly.idxmax(), "revenue:", round(monthly.max(), 0))
# 4d
top = (sales.groupby(["customer_id", "segment"])["revenue"].sum()
            .sort_values(ascending=False).head(5).round(2))
print(top)
```
Note that the four bulk orders (quantity 50–100) strongly affect totals, so a careful analyst would mention them, and might report results with and without them.

**C2.**
```python
import numpy as np
import pandas as pd

def quick_eda(df):
    rows = []
    for col in df.columns:
        s = df[col]
        info = {
            "column": col,
            "dtype": str(s.dtype),
            "n_missing": int(s.isna().sum()),
            "pct_missing": round(s.isna().mean() * 100, 1),
            "n_unique": s.nunique(),
            "example_value": s.dropna().iloc[0] if s.notna().any() else None,
            "mean": np.nan, "min": np.nan, "max": np.nan, "n_iqr_outliers": np.nan,
        }
        if pd.api.types.is_numeric_dtype(s):
            q1, q3 = s.quantile([0.25, 0.75])
            iqr = q3 - q1
            info.update(mean=round(s.mean(), 2), min=s.min(), max=s.max(),
                        n_iqr_outliers=int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()))
        rows.append(info)
    return pd.DataFrame(rows).set_index("column")

churn = pd.read_csv("../datasets/telecom_churn.csv")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 20)
print(quick_eda(churn))
print("duplicate rows:", churn.duplicated().sum())
```
**What it reveals:** `total_charges` (18) and `internet_service` (12) have missing values, and `customer_id` has 600 unique values in 608 rows, which points to 8 duplicate records. `support_calls` has two genuinely extreme values (25 and 31, against a typical 0–6), but the IQR rule flags 42 values, because its quartiles are 1 and 2 and so even 4–6 calls get flagged. `senior_citizen` shows 93 "outliers", which is meaningless: it's a 0/1 flag (really a categorical variable). Finally, look at the **min** column: `monthly_charges` and `total_charges` have **negative** minimums, which is impossible for a bill. The IQR rule didn't flag them, but the min/max summary did. **Lessons:** the IQR rule is designed for continuous data, and automated outlier flags must always be sanity-checked with domain knowledge.

---

## D. Mini-quiz answers

1. **(b)** `info()`
2. **(b)**: `&` with parentheses around each condition.
3. **(b)** a Series indexed by city.
4. **(c)** NaN. Use `replace` to leave unmapped values unchanged.
5. **(b)** stacks rows (`axis=0`).
