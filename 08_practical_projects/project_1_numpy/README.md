# Project 1: NumPy Numerical Analysis

⏱ 2–3 hours · After [Module 2](../../02_numpy/README.md) · Starter: [starter.ipynb](starter.ipynb) · Solution: [../../solutions/project_1_solution.ipynb](../../solutions/project_1_solution.ipynb) *(open only after attempting)*

## Problem statement

A meteorological service runs four weather stations (A–D). You've received one year of daily temperature readings as a CSV file. Some readings are **missing** (sensor outages) and some are **physically impossible** (sensor faults). The service wants a clean dataset and a short numerical summary: which station is warmest, how temperatures vary through the year, how often it gets very hot, and how similar the stations are.

You must do the analysis with **NumPy arrays only** (no pandas). That's deliberate: it forces you to practise indexing, reshaping, broadcasting and axis-based aggregation.

## Learning objectives

- Load numeric data into arrays and reason about shapes.
- Detect and handle `NaN` and invalid values.
- Aggregate correctly with `axis=0` / `axis=1`.
- Reshape data into a new structure (days → weeks).
- Use broadcasting for anomalies and standardisation.
- Filter with boolean masks.
- Compute a correlation matrix with a matrix product.
- Use random sampling (bootstrap) to estimate uncertainty.

## Dataset

`datasets/weather_stations.csv`: 365 rows × 5 columns: `day`, `station_A`, `station_B`, `station_C`, `station_D` (°C). See the [data dictionary](../../datasets/README.md).

## Tasks (details and hints are in the starter notebook)

| # | Task | Concepts |
|---|------|----------|
| 1 | Load with `np.genfromtxt`; split into `days` and `temps`; inspect | loading, slicing, shape |
| 2 | Count missing values; NaN-safe means | `isnan`, `nanmean`, axis |
| 3 | Find faulty readings (< 0 or > 45 °C); set them to NaN; impute station medians | boolean masks, `where`, fancy indexing |
| 4 | Per-station stats; daily average; warmest station; hottest reading and day | aggregation, `argmax`, `unravel_index` |
| 5 | Reshape 364 days into `(52, 7, 4)`; weekly means | reshape, 3-D axis |
| 6 | Anomalies; z-scores; days where all stations were above average; explain a broadcasting error | broadcasting, `keepdims` |
| 7 | Hot days > 30 °C per station; any-station hot days; longest hot spell (challenge) | boolean aggregation |
| 8 | Correlation matrix via $Z^TZ/n$; compare with `np.corrcoef` | matrix multiplication, transpose |
| 9 | 95% bootstrap interval for station A's mean | random generator, sampling with replacement |
| 10 | Line plot + 4–6 sentence report | communication |

## Hints

- Print `.shape` after every step. Most bugs are shape bugs.
- `temps < 0` is `False` for `NaN` entries, so NaNs and faulty values are separate problems.
- `np.unravel_index(flat_index, array.shape)` converts an `argmax` over the whole array into `(row, column)`.
- `(365, 4) - (4,)` broadcasts; `(365, 4) - (365,)` does not. Think "right-aligned shapes".
- Vectorise the bootstrap: `rng.choice(a, size=(5000, 365))` draws all samples in one call.

## Expected outcomes (check your numbers)

- 15 missing readings in total, 8 of them at station A; **2** faulty readings (58.3 °C at C on day 101; −12.0 °C at A on day 251).
- After cleaning: no NaNs; all values within roughly 14–34 °C.
- Warmest station on average: **C** (≈ 27.5 °C); coolest: **D** (≈ 21.0 °C).
- Weekly means array shape `(52, 4)`.
- Station C has the most days above 30 °C (≈ 90+); station D has none.
- All pairwise station correlations are strongly positive (≈ 0.8–0.85).
- Station A's 95% bootstrap interval is roughly ±0.3 °C around its mean.

## Common mistakes

| Mistake | Consequence |
|---------|-------------|
| Using `temps.mean()` with NaNs present | every mean is `nan` |
| Imputing **before** removing faulty values | the 58.3 °C spike distorts the fill value (less so with the median, a lot with the mean) |
| Modifying `temps` instead of a copy | the original data is lost; reruns give different results |
| Confusing `axis=0` and `axis=1` | 365 values where you expected 4 (or vice versa) |
| `reshape(52, 7, 4)` on all 365 rows | `ValueError`: 365 × 4 elements can't be reshaped into 52 × 7 × 4 |
| Bootstrap **without** replacement | every sample is just a reordering, so the interval collapses to a single value |

## Deliverable

Your completed `starter.ipynb` with all cells run and the written report in the last cell.
