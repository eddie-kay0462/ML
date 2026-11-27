# Module 3: Pandas for Data Manipulation and Analysis

⏱ **Estimated time:** 2 weeks (19 hours) · **Prerequisites:** Modules 1–2 · **Next:** [Module 4: Matplotlib](../04_matplotlib/README.md)

## Why this module matters

Real ML data arrives as **tables**: CSV exports, spreadsheets, database queries. Before a model can learn anything, someone has to load the table, understand it, fix its problems and shape it into features `X` and a target `y`. That work is done in pandas, and it usually takes more time than the modelling itself.

## Learning objectives

- Create Series and DataFrames; load CSV and Excel files.
- Inspect any dataset with `shape`, `head`, `info`, `describe`, `dtypes`, `value_counts`.
- Select data with `[]`, `loc` and `iloc`; filter with boolean conditions; sort.
- Add, drop, rename and retype columns.
- Detect and handle missing values, duplicates and impossible values.
- Clean text with `.str`; transform with `map`, `replace`, `apply`.
- Summarise with `groupby`/`agg`, pivot tables and crosstabs.
- Combine tables with `merge` and `concat`; work with dates.
- Export cleaned data.
- Run a systematic EDA on an unfamiliar dataset and prepare `X`, `y` for ML.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [pandas_notes.md](pandas_notes.md) | Concepts, method reference, EDA question list, error catalogue | 1 h |
| 2 | [01_series_dataframes_loading_selecting.ipynb](01_series_dataframes_loading_selecting.ipynb) | Series · DataFrames · CSV/Excel · inspecting · `loc`/`iloc` · filtering · sorting | 3.5 h |
| 3 | [02_cleaning_and_transforming.ipynb](02_cleaning_and_transforming.ipynb) | add/remove/rename · missing values · duplicates · impossible values · dtypes · `.str` · `map`/`apply` | 4 h |
| 4 | [03_groupby_merge_dates_eda.ipynb](03_groupby_merge_dates_eda.ipynb) | groupby · pivot/crosstab · merge/join/concat · dates · export · **EDA questions** · preparing X/y | 4.5 h |
| 5 | [Exercises](../exercises/03_pandas_exercises.md) | 5 + 5 + 2 | 2.5 h |
| 6 | [Project 2: Pandas Dataset Exploration](../08_practical_projects/project_2_pandas/README.md) | retail sales | 3 h |

> Notebook 03 writes example exports to `03_pandas/output/`. You can delete that folder at any time.

## Priority map

| Topic | Priority |
|-------|----------|
| Series vs DataFrame, creating DataFrames | 🟥 ESSENTIAL |
| `read_csv` | 🟥 ESSENTIAL |
| `read_excel` | 🟧 IMPORTANT |
| `head/tail/info/describe/shape/columns/dtypes` | 🟥 ESSENTIAL |
| Column selection, `loc` / `iloc` | 🟥 ESSENTIAL |
| Filtering (`&`, `|`, `isin`, `between`) | 🟥 ESSENTIAL |
| Sorting | 🟥 ESSENTIAL |
| Add / drop / rename columns | 🟥 ESSENTIAL |
| Missing values (detect, drop, fill) | 🟥 ESSENTIAL |
| Duplicates | 🟥 ESSENTIAL |
| Changing dtypes | 🟥 ESSENTIAL |
| `.str` methods | 🟧 IMPORTANT |
| `map`, `replace`, `apply` | 🟥 ESSENTIAL |
| `groupby` + aggregation | 🟥 ESSENTIAL |
| `transform`, pivot tables, crosstab | 🟧 IMPORTANT |
| `merge`, `concat` | 🟥 ESSENTIAL |
| `join` on index | 🟦 OPTIONAL |
| Dates (`to_datetime`, `.dt`) | 🟧 IMPORTANT |
| `resample` time series | 🟦 OPTIONAL |
| Exporting | 🟥 ESSENTIAL |
| EDA question list | 🟥 ESSENTIAL |

## ✔ Checkpoint

- [ ] Given a new CSV, answer the 7 EDA questions in under 15 minutes.
- [ ] Explain the difference between `df.loc[0:5]` and `df.iloc[0:5]`.
- [ ] Explain why `df.dropna()` on its own line doesn't change `df`.
- [ ] Compute "mean of column A for each value of column B" from memory.
- [ ] Merge two tables and verify that the row count is what you expected.
