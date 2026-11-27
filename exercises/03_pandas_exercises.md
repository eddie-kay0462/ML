# Module 3 Exercises: Pandas

[Solutions](../solutions/03_pandas_solutions.md) · Covers [Module 3](../03_pandas/README.md)

Start every coding answer with `import pandas as pd` and `import numpy as np`. Work in a notebook inside `exercises/`, so `../datasets/...` paths work.

---

## A. Conceptual questions

**A1.** What is the difference between a Series and a DataFrame? What does `df["a"]` return compared with `df[["a"]]`, and why does this matter for scikit-learn?

**A2.** Explain the difference between `loc` and `iloc`. With a default integer index, how many rows do `df.loc[0:4]` and `df.iloc[0:4]` return?

**A3.** Describe three strategies for handling missing values and give a situation where each is appropriate.

**A4.** Why is it dangerous to have duplicate rows in a dataset that you'll split into training and test sets?

**A5.** You merge 2,000 orders (left) with a customers table (right) using `how="left"` and get 2,150 rows. What happened, and how could you have caught it?

---

## B. Practical coding exercises

All exercises use `../datasets/house_prices.csv` unless stated otherwise.

**B1. (Beginner) Inspect.** Load the dataset and answer in code: number of rows and columns; the column names; the dtypes; how many missing values each column has; how many exact duplicate rows exist.

**B2. (Beginner) Select and filter.** (a) Show `house_id`, `city` and `price` for the first 5 rows using `loc`. (b) How many detached houses in Northbridge are there? (c) List the 5 most expensive apartments (show `house_id`, `size_sqm`, `price`). (d) How many houses are in Lakeside **or** Hillview with at least 3 bedrooms?

**B3. (Beginner → intermediate) Clean.** Starting from the raw data: (a) drop duplicates; (b) fill missing `size_sqm` and `distance_to_center_km` with their medians; (c) fill missing `energy_rating` with `"Unknown"`; (d) convert `listing_date` to datetime and create a `listing_month` column; (e) confirm no missing values remain.

**B4. (Intermediate) Group and aggregate.** On the cleaned data from B3: (a) median price by city, sorted highest first; (b) for each property type, the count, mean size and mean price; (c) a pivot table of mean price with cities as rows and property types as columns (rounded to the nearest 1,000); (d) the proportion of houses with a garage in each city.

**B5. (Intermediate) Transform.** On the cleaned data: (a) create `price_per_sqm`; (b) map `energy_rating` to numbers with A=5, B=4, C=3, D=2, E=1 and `Unknown` → NaN; (c) use `pd.cut` to create `size_band` with bands `<80`, `80-120`, `120-180`, `180+`; (d) count houses per `size_band`.

---

## C. Challenge exercises

**C1. Retail sales investigation.** Using `retail_sales.csv` and `customers.csv`:
1. Clean the sales data: drop duplicates, normalise `region` text, fill missing `quantity` with the median, fill missing `payment_method` with "Unknown".
2. Create `revenue = unit_price * quantity * (1 - discount_pct/100)`.
3. Merge customer `segment` onto the sales, validating the relationship.
4. Answer: (a) Which region has the highest total revenue? (b) Which segment has the highest **average order** revenue? (c) Which month of 2024 had the highest revenue? (d) Who are the top 5 customers by total revenue, and what segment is each in?

**C2. Write a reusable EDA function.** Write `quick_eda(df)` that returns a DataFrame with one row per column and these columns: `dtype`, `n_missing`, `pct_missing`, `n_unique`, `example_value`, and for numeric columns `mean`, `min`, `max` and `n_iqr_outliers` (NaN for non-numeric). Run it on `telecom_churn.csv` and write two sentences about what it reveals.

---

## D. Mini-quiz

1. Which shows non-null counts and dtypes? (a) `describe()` (b) `info()` (c) `head()` (d) `shape`
2. To keep rows where `a > 5` **and** `b == "x"`: (a) `df[df.a > 5 and df.b == "x"]` (b) `df[(df.a > 5) & (df.b == "x")]` (c) `df[df.a > 5 & df.b == "x"]` (d) `df.loc[df.a > 5, df.b == "x"]`
3. `df.groupby("city")["price"].mean()` returns: (a) a scalar (b) a Series indexed by city (c) a list (d) a DataFrame with one row
4. `s.map({"Yes": 1})` on a value "No" gives: (a) "No" (b) 0 (c) NaN (d) error
5. `pd.concat([df1, df2])` by default: (a) joins on keys (b) stacks rows (c) stacks columns (d) removes duplicates
