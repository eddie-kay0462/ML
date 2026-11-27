# Project 2: Pandas Dataset Exploration

⏱ 3 hours · After [Module 3](../../03_pandas/README.md) · Starter: [starter.ipynb](starter.ipynb) · Solution: [../../solutions/project_2_solution.ipynb](../../solutions/project_2_solution.ipynb) *(open only after attempting)*

## Problem statement

You're a junior analyst at an online retailer. Management has sent a raw export of all 2024 orders plus the customer table and asked: **"Clean this up and tell us what's going on in our sales."** The export has the usual real-world problems: duplicated orders, inconsistently typed region names, missing quantities and payment methods, and a handful of suspiciously large orders.

## Learning objectives

- Inspect an unfamiliar dataset and audit its quality systematically.
- Clean text, missing values, duplicates and types, and make *documented* decisions about unusual values.
- Engineer new columns (revenue, date parts).
- Answer business questions with filtering, `groupby`/`agg` and `value_counts`.
- Merge two tables safely and analyse the combined data.
- Export a clean dataset and communicate insights with numbers.

## Dataset

`datasets/retail_sales.csv` (1,520 rows) and `datasets/customers.csv` (300 rows). See the [data dictionary](../../datasets/README.md).

## Tasks

| # | Task | Key tools |
|---|------|-----------|
| 1 | Load, inspect, list 3 suspicious things | `shape`, `head`, `info`, `describe` |
| 2 | Data-quality audit (missing, duplicates, region spellings, extreme quantities, unknown customers) | `isna`, `duplicated`, `value_counts`, `nlargest`, `isin` |
| 3 | Clean: duplicates, region text, imputation, dates, flag bulk orders | `drop_duplicates`, `.str`, `fillna`, `to_datetime` |
| 4 | Create revenue, month, weekday, quarter, weekend flag | arithmetic, `.dt` |
| 5 | Four filtering questions | boolean masks, `&` |
| 6 | Seven grouping questions | `groupby`, `agg`, `value_counts(normalize=True)` |
| 7 | Merge customers; segment, age group, frequency, top customers | `merge(validate=...)`, `pd.cut` |
| 8 | Export and reload | `to_csv(index=False)`, `parse_dates` |
| 9 | Five insights + one data-quality recommendation | communication |

## Hints

- After cleaning `region`, use `assert df["region"].nunique() == 4` to *prove* it worked.
- Flagging (`is_bulk`) keeps information that deleting would throw away. You can analyse with and without the flag.
- Use named aggregation for readable summaries: `.agg(revenue=("revenue", "sum"), orders=("order_id", "count"))`.
- Always compare row counts before and after a merge.

## Expected outcomes

- **20** duplicate rows removed → **1,500** orders.
- 16 raw region spellings → exactly **4** regions after cleaning.
- **4** bulk orders (quantities 50, 60, 75, 100) carrying about **8%** of total revenue.
- Electronics is the top category by revenue (roughly half of non-bulk revenue).
- Card is the most common payment method (≈ 45%), then Mobile Money (≈ 30%).
- Every sales `customer_id` exists in `customers`; the merge keeps 1,500 rows.
- Customers place about 5 orders each on average.

## Common mistakes

| Mistake | Consequence |
|---------|-------------|
| Not normalising `region` before grouping | 16 "regions" in your summary |
| Filling `quantity` with the **mean** | bulk orders inflate the fill value |
| Deleting the bulk orders silently | revenue under-reported, with no audit trail |
| `df.dropna()` on the whole table | hundreds of rows lost unnecessarily |
| Forgetting `pd.to_datetime` | `.dt` raises an error; month sorting is alphabetical |
| Merge without checking row counts | silent row duplication if keys aren't unique |
| Insights without numbers | not actionable |

## Deliverable

Your completed `starter.ipynb`, the exported `output/retail_sales_clean.csv`, and five written insights.
