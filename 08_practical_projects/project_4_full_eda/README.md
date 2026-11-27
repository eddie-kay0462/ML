# Project 4: Complete Exploratory Data Analysis and ML Preparation

⏱ 4–5 hours · After [Module 7](../../07_data_science_workflow/README.md) · Starter: [starter.ipynb](starter.ipynb) · Solution: [../../solutions/project_4_solution.ipynb](../../solutions/project_4_solution.ipynb) *(open only after attempting)*

## Problem statement

A property-listings company wants a model that **predicts house sale prices**. Before any modelling, they need someone to (1) understand and clean the data, (2) explain what drives prices, and (3) deliver an **ML-ready training and test set** prepared without data leakage. This capstone project combines everything in the handbook: Python, NumPy, pandas, Matplotlib, statistics and the data science workflow.

## Learning objectives

- Run the complete 15-step workflow on an unfamiliar dataset.
- Make and **justify** cleaning decisions (errors vs genuine extremes).
- Use statistics and visualisations to identify the drivers of a target variable.
- Assign feature roles; split; impute, encode and scale using training data only.
- Verify the final dataset with a checklist and export it.
- Communicate findings in a short written report.

## Dataset

`datasets/house_prices.csv`: 810 rows × 12 columns. Target: `price`. See the [data dictionary](../../datasets/README.md).

## Phases and tasks

| Phase | Task | What you do |
|-------|------|-------------|
| **1. Understand** | 1 | Load, inspect (`shape`, `info`, `describe`) |
| | 2 | Assign every column a role (ID, date, numeric, binary, nominal, ordinal, target) |
| | 3 | Data-quality audit |
| **2. Clean** | 4 | Remove duplicates; fix the size typo; investigate and decide on luxury prices; derive date parts |
| **3. Explore** | 5 | Numeric summaries, histograms, skew, log transform |
| | 6 | Categorical counts, median price by category, price per m² by city |
| | 7 | Correlations, heatmap, scatter, box plots, garage effect |
| | 8 | IQR outlier check and decision |
| **4. Prepare** | 9 | Build X and y; 80/20 split |
| | 10 | Leakage-safe imputation, encoding, scaling |
| | 11 | Final checklist, export, optional baseline comparison |
| **5. Communicate** | 12 | ~250-word findings report |

## Hints

- Keep `raw` untouched; work on `df`, then create `model_df` once you decide which rows are in scope.
- Rule-based fixes (duplicates, impossible values) are safe **before** the split; anything that *learns* a value (medians, modes, scaler parameters, category lists) happens **after** it, on train only.
- `energy_rating` is ordinal: map E → 0 … A → 4 (keep the order).
- Use `reindex(columns=X_train.columns, fill_value=0)` to align the one-hot columns of the test set.
- Write your decisions in markdown cells as you go; they become your report.

## Expected outcomes

- 10 duplicates removed; the **4,500 m²** typo handled; **4** listings ≥ 1M investigated and (with justification) excluded from the modelling set → **796** rows.
- `size_sqm` is the strongest driver (r ≈ 0.9); Northbridge is the most expensive city per m², Riverton the cheapest.
- Price skew ≈ 0.9 (after removing the luxury listings); log-price is nearly symmetric.
- Train/test shapes about (636, 15) / (160, 15) after encoding; checklist all ✔.
- (Optional) a linear model's MAE far below the "predict the median" baseline.

## Common mistakes

| Mistake | Why it's a problem |
|---------|--------------------|
| Imputing or scaling before the split | train–test contamination (leakage) |
| Including `house_id` or `listing_date` in X | meaningless or unusable features |
| One-hot encoding `energy_rating` and also mapping it | duplicated information; pick one (ordinal preferred) |
| Silently deleting the luxury houses | undocumented decisions make results irreproducible |
| Forgetting to align test columns after `get_dummies` | the model receives columns in the wrong order or a missing column |
| Treating correlation as causation in the report | misleading business conclusions |

## Deliverables

1. Completed `starter.ipynb`.
2. `output/houses_train.csv` and `output/houses_test.csv`.
3. The findings report (final cell).
