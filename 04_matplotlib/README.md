# Module 4: Matplotlib for Data Visualisation

⏱ **Estimated time:** 1 week (9 hours) · **Prerequisites:** Modules 1–3 · **Next:** [Module 5: Statistics](../05_statistics/README.md)

## Why this module matters

Numbers summarise data; pictures *reveal* it. Plots catch the errors, skew, outliers, clusters and non-linear patterns that summary statistics hide (see Anscombe's quartet in notebook 01). In ML you'll plot data before modelling (EDA) and after modelling (training curves, predicted vs actual, residuals).

## Learning objectives

- Use Matplotlib's object-oriented interface (`fig, ax = plt.subplots()`).
- Create and **interpret** line plots, bar charts, histograms, scatter plots, box plots and pie charts.
- Choose the right chart for a question.
- Build multi-panel figures with subplots; add titles, labels, legends and annotations.
- Use colour, markers and line styles deliberately and accessibly.
- Control size and layout; save figures.
- Use plots to understand distributions, identify outliers, explore relationships and visualise correlations.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [matplotlib_notes.md](matplotlib_notes.md) | Anatomy, chart-choice guide, interpretation guide, code templates, mistakes | 45 min |
| 2 | [01_matplotlib_fundamentals.ipynb](01_matplotlib_fundamentals.ipynb) | why visualise · Figure/Axes · line · bar · histogram · scatter · box · pie | 3 h |
| 3 | [02_subplots_customisation_and_eda_visuals.ipynb](02_subplots_customisation_and_eda_visuals.ipynb) | subplots · labels/legends/annotations · styles · saving · distributions · outliers · relationships · correlation heatmap · pandas `.plot` | 3 h |
| 4 | [Exercises](../exercises/04_matplotlib_exercises.md) | 5 + 5 + 2 | 1.5 h |
| 5 | [Project 3: Data Visualisation](../08_practical_projects/project_3_visualization/README.md) | fitness tracker report | 2.5 h |

> Notebook 02 saves example figures into `04_matplotlib/figures/`.

## Priority map

| Topic | Priority |
|-------|----------|
| Why visualise; choosing a chart | 🟥 ESSENTIAL |
| Figure & Axes, `plt.subplots` | 🟥 ESSENTIAL |
| Line, bar, histogram, scatter, box plots | 🟥 ESSENTIAL |
| Pie charts | 🟦 OPTIONAL |
| Subplots | 🟥 ESSENTIAL |
| Titles, labels, legends | 🟥 ESSENTIAL |
| Annotations, reference lines | 🟧 IMPORTANT |
| Colours, markers, line styles | 🟧 IMPORTANT |
| Figure size, layout, saving | 🟧 IMPORTANT |
| rcParams / styles | 🟦 OPTIONAL |
| Reading distributions & skew | 🟥 ESSENTIAL |
| Visual outlier detection | 🟥 ESSENTIAL |
| Scatter matrix | 🟧 IMPORTANT |
| Correlation heatmap | 🟥 ESSENTIAL |
| pandas `.plot()` | 🟧 IMPORTANT |

## ✔ Checkpoint

- [ ] For a given question ("Is the target skewed?", "Does X relate to Y?", "Which group is largest?"), pick the right chart and say why.
- [ ] Produce a 2×3 grid of histograms for a DataFrame's numeric columns from memory.
- [ ] Read a box plot aloud: median, IQR, whiskers, outliers.
- [ ] Write a one-sentence interpretation under every chart you make.
