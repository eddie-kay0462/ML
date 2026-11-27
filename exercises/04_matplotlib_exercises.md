# Module 4 Exercises: Matplotlib

[Solutions](../solutions/04_matplotlib_solutions.md) · Covers [Module 4](../04_matplotlib/README.md)

Start with `import numpy as np, pandas as pd, matplotlib.pyplot as plt`. Use the object-oriented style (`fig, ax = plt.subplots()`). **Every chart needs a title, axis labels and a one-sentence interpretation.**

---

## A. Conceptual questions

**A1.** What is the difference between a Figure and an Axes in Matplotlib? Why is the object-oriented interface recommended?

**A2.** For each question, name the most suitable chart and explain why:
(a) Is the house-price distribution skewed? (b) Does distance to the city centre relate to price? (c) Which city has the most listings? (d) How did monthly revenue change during 2024? (e) Do prices differ in spread between property types?

**A3.** What is the difference between a histogram and a bar chart?

**A4.** Explain what each part of a box plot represents, and how outliers are defined.

**A5.** List four common visualisation mistakes and how to avoid them.

---

## B. Practical coding exercises

Use `../datasets/fitness_tracker.csv` unless stated otherwise.

**B1. (Beginner) Histogram.** Plot a histogram of `sleep_hours` with 20 bins, white bar edges, and vertical lines for the mean and the median (with a legend). Describe the shape.

**B2. (Beginner) Bar chart.** Plot the number of participants in each `activity_level`, in the logical order Low → Moderate → High, with the count shown on top of each bar.

**B3. (Beginner → intermediate) Scatter plot.** Plot `bmi` (x) against `resting_heart_rate` (y), coloured by `gender` with a legend, using `alpha` to reduce overplotting. Print the correlation and interpret the plot.

**B4. (Intermediate) Subplots.** Make a 2×2 figure: (top-left) histogram of `age`; (top-right) box plots of `calories_burned` by `activity_level`; (bottom-left) a line plot of mean `daily_steps` by age group (`pd.cut` age into 18–29, 30–39, 40–49, 50–59, 60–69); (bottom-right) a bar chart of mean `sleep_hours` by gender. Use `fig.suptitle` and `tight_layout`, and save the figure as `fitness_overview.png` at 150 dpi.

**B5. (Intermediate) Correlation heatmap.** Using `../datasets/house_prices.csv`, compute the correlation matrix of the numeric columns (excluding obvious outliers: `price < 1,000,000` and `size_sqm < 1,000`) and draw it as an annotated heatmap with a diverging colormap fixed to [−1, 1]. Which feature correlates most strongly with price?

---

## C. Challenge exercises

**C1. Outlier detective.** On `house_prices.csv` (raw), create a 1×3 figure: (1) a histogram of price, (2) a box plot of price, (3) a scatter of `size_sqm` vs `price`. Annotate the most extreme point(s) on the scatter with `ax.annotate`. Then write 3–4 sentences: which values look like **errors** and which look like **genuine extremes**? What would you do with each before modelling?

**C2. Visual comparison report.** Using `students_performance.csv`, build a single figure that answers: *"Is internet access associated with better final scores?"* Include at least (a) overlapping histograms (or side-by-side box plots) of `final_score` by `internet_access`, and (b) a bar chart of pass rate by `internet_access`. Add an annotation stating the difference in means. Then write a short paragraph interpreting the figure, including a caution about causation.

---

## D. Mini-quiz

1. `fig, axes = plt.subplots(2, 3)`: how do you reach the bottom-middle plot? (a) `axes[1][2]` (b) `axes[1, 1]` (c) `axes[2, 1]` (d) `axes[4]`
2. Best chart for the relationship between two numeric variables: (a) pie (b) histogram (c) scatter (d) bar
3. In a right-skewed distribution: (a) mean < median (b) mean = median (c) mean > median (d) no relation
4. To make overlapping scatter points visible, adjust: (a) `bins` (b) `alpha` (c) `dpi` (d) `figsize`
5. Correlation heatmaps should use: (a) a rainbow colormap (b) a sequential colormap (c) a diverging colormap centred at 0 (d) a single colour
