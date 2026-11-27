# Matplotlib: Theory Notes and Reference

---

## 1. Anatomy and the two interfaces

- **Figure** = the whole canvas. **Axes** = a single plot (with an x-axis and a y-axis). One Figure can hold many Axes.
- Use the **object-oriented** interface:

```python
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(8, 4))        # one plot
ax.plot(x, y, label="series")                  # draw
ax.set(title="Title", xlabel="x (units)", ylabel="y (units)")
ax.legend()
fig.tight_layout()
fig.savefig("plot.png", dpi=150, bbox_inches="tight")
plt.show()

fig, axes = plt.subplots(2, 3, figsize=(12, 6))   # grid; axes is a 2-D array
for ax, col in zip(axes.flat, columns):
    ax.hist(df[col].dropna(), bins=30)
```

## 2. Choosing a chart 🟥

| Your question | Data | Chart |
|---------------|------|-------|
| What does this variable's distribution look like? | 1 numeric | histogram (+ box plot) |
| How often does each category occur? Is the target balanced? | 1 categorical | bar chart of counts |
| How does a value compare across categories? | categorical + numeric | bar chart (mean) or box plots (distribution) |
| How do two numeric variables relate? | 2 numeric | scatter plot |
| How does something change over time or epochs? | ordered x + numeric | line plot |
| How do many numeric variables correlate? | many numeric | correlation heatmap, scatter matrix |
| What share of the whole is each part? (2–4 parts) | 1 categorical | bar chart (pie only if really needed) |

## 3. Reading charts: interpretation guide

**Histogram**
- *Centre*: where is the peak?
- *Spread*: narrow or wide?
- *Shape*: symmetric, right-skewed (tail to the right, mean > median), left-skewed, bimodal (two peaks: perhaps two groups mixed)?
- *Oddities*: gaps, isolated bars far away (outliers), spikes at round numbers or at a limit (capped or default values).

**Scatter plot**
- *Direction*: positive (up-right), negative (down-right), none.
- *Form*: linear or curved?
- *Strength*: tight band (strong) or diffuse cloud (weak)?
- *Outliers / clusters*: points far from the rest; separate groups.

**Box plot**
- Line = median; box = Q1 to Q3 (middle 50%); whiskers reach the furthest points within 1.5 × IQR; dots = flagged outliers.
- Compare groups: do the boxes overlap? Is one much wider?

**Line plot (training curves)**
- Training and validation loss both falling → still learning.
- Training falling, validation rising → **overfitting**.
- Both high and flat → **underfitting**.

**Correlation heatmap**
- Values from −1 to +1; colour intensity = strength; the diagonal is always 1.
- Look for features strongly correlated with the target (useful) and pairs of features strongly correlated with each other (redundant).

## 4. Method reference

| Plot | Axes method | Key parameters |
|------|-------------|----------------|
| Line | `ax.plot(x, y)` | `color, linestyle, linewidth, marker, label` |
| Scatter | `ax.scatter(x, y)` | `s` (size), `c`/`color`, `alpha`, `marker`, `label` |
| Bar | `ax.bar(cats, vals)`, `ax.barh(...)` | `width, color, yerr`; `ax.bar_label(bars)` |
| Histogram | `ax.hist(values)` | `bins, density, edgecolor, alpha` |
| Box | `ax.boxplot([arr1, arr2])` | `tick_labels` (`labels` before 3.9), `orientation="horizontal"` (3.10+; older: `vert=False`), `showfliers, patch_artist` |
| Pie | `ax.pie(vals)` | `labels, autopct, startangle` |
| Heatmap | `ax.imshow(matrix)` | `cmap, vmin, vmax`; `fig.colorbar(im)` |
| Text | `ax.text, ax.annotate` | `xy, xytext, arrowprops` |
| Reference lines | `ax.axhline, ax.axvline` | `color, linestyle` |
| Axis | `ax.set_xlim, set_ylim, set_xscale("log")` | |
| Ticks | `ax.set_xticks(positions, labels, rotation=45)` | |

## 5. Colour guidance

- One series → one colour. Same category → same colour on every chart.
- **Sequential** colormap (`"Blues"`, `"viridis"`) for magnitudes; **diverging** (`"RdBu_r"`) when there is a meaningful midpoint such as 0 for correlations; never `"jet"`/rainbow.
- Don't rely on colour alone: add markers, line styles or direct labels.
- The notebooks use a fixed, colour-blind-friendly categorical order: blue `#257de0`, orange `#f47230`, aqua `#00b894`, yellow `#f2a600`, magenta `#ee7fac`, green `#008a17`.

## 6. Common mistakes

| Mistake | Why it's a problem | Fix |
|---------|--------------------|-----|
| No labels/units | reader can't interpret it | `ax.set(xlabel=..., ylabel=...)` |
| Bar axis not starting at 0 | exaggerates differences | `ax.set_ylim(0, ...)` |
| Dual y-axes | invites false comparisons | two subplots |
| Too many series/slices | unreadable | top-N, small multiples |
| Overplotting | hides density | `alpha`, smaller `s` |
| Line plot for unordered categories | implies false continuity | bar chart |
| Histograms with one bin setting only | shape may be an artefact | try several `bins` |
| `plt.show()` before `savefig` | saves a blank image | save first |
| Using pyplot and OO style mixed up | edits the wrong plot | stick to `ax.` methods |
| No interpretation | the chart's point gets lost | one-sentence takeaway |

> **🔗 Why This Matters for ML:** good plots guide preprocessing decisions (log-transform a skewed target, remove impossible values, choose features), reveal class imbalance, and diagnose models (overfitting curves, residual plots). Being able to *explain* a plot is as important as producing it.
