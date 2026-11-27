# Project 3: Matplotlib Data Visualisation

⏱ 2.5–3 hours · After [Module 4](../../04_matplotlib/README.md) · Starter: [starter.ipynb](starter.ipynb) · Solution: [../../solutions/project_3_solution.ipynb](../../solutions/project_3_solution.ipynb) *(open only after attempting)*

## Problem statement

A health-tech start-up has collected one day of fitness-tracker data from 400 participants. Before building any prediction model, they want to know: **How does physical activity relate to health indicators such as resting heart rate and calories burned? And can the tracker data be trusted?** Your job is to answer visually, with clear charts and a short written report.

## Learning objectives

- Choose the right chart for each question.
- Produce clean, labelled, consistent figures with the object-oriented Matplotlib interface.
- Use visuals to understand distributions, find outliers, and explore relationships and group differences.
- Build a correlation heatmap.
- Combine charts into a summary figure and save it.
- Write interpretations and a report that state findings and limitations.

## Dataset

`datasets/fitness_tracker.csv`: 400 rows × 9 columns (`participant_id`, `age`, `gender`, `activity_level`, `daily_steps`, `sleep_hours`, `resting_heart_rate`, `bmi`, `calories_burned`).

## Tasks

| # | Task | Charts |
|---|------|--------|
| 1 | Load; flag step glitches (> 30,000); make a `clean` copy | – |
| 2 | Distribution of every numeric variable | 2×3 histogram grid |
| 3 | Category balance | bar charts |
| 4 | Outliers: steps by activity level; IQR fences for sleep and BMI; decisions | box plots |
| 5 | Relationships with trend lines | 3 scatter plots |
| 6 | Group comparisons | box plot + grouped bar chart |
| 7 | Correlation heatmap | `imshow` heatmap |
| 8 | One-page summary figure, saved as PNG | 2×2 dashboard |
| 9 | 150–250-word report | – |

## Hints

- Fix one colour per activity level at the start (a dict) and reuse it everywhere.
- Use `reindex(["Low", "Moderate", "High"])` so categories always appear in logical order.
- `np.polyfit(x, y, 1)` returns `(slope, intercept)` for a trend line.
- Heatmap: `cmap="RdBu_r", vmin=-1, vmax=1`, and annotate the cells with `ax.text`.
- Interpret *every* chart in 1–2 sentences, with numbers where possible.

## Expected outcomes

- 3 step-count glitches (38,000–45,000 steps, all in the Moderate group) with ordinary calories and heart rates → treated as errors.
- Steps ↔ calories r ≈ **0.67**; steps ↔ resting heart rate r ≈ **−0.62**; age ↔ resting heart rate r ≈ **0.26**; sleep correlates with nothing.
- Median resting heart rate ≈ 74 (Low) → 67 (Moderate) → 64 (High) bpm.
- Males burn ≈ 200–270 kcal more than females at each activity level.
- A saved `output/fitness_summary.png`.

## Common mistakes

| Mistake | Fix |
|---------|-----|
| Plotting before handling glitches, so the axes are squashed | compare views with and without them, and say which you show |
| Different colours for the same category in different charts | a fixed colour dict |
| Bars in alphabetical order (High, Low, Moderate) | reindex in logical order |
| Missing units ("bpm", "kcal") | label everything |
| Heatmap without a fixed scale | `vmin=-1, vmax=1` |
| Claiming "walking more lowers heart rate" | write "is associated with"; this is observational data |
| `savefig` after `plt.show()` | save first |

## Deliverable

Completed `starter.ipynb` (all charts with interpretations), `output/fitness_summary.png`, and the written report.
