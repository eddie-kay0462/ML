# Module 4 Solutions: Matplotlib

[Back to exercises](../exercises/04_matplotlib_exercises.md)

> Plots are produced when you run the code. The interpretations below describe what you should see. Small styling differences from your version are fine.

---

## A. Conceptual answers

**A1.** The **Figure** is the whole canvas (it can hold several plots); an **Axes** is one individual plot with its own axes, labels and data. The object-oriented interface (`fig, ax = plt.subplots()`, then `ax.plot(...)`) makes it explicit which plot you're drawing on, which is essential with subplots and avoids accidentally modifying the wrong figure.

**A2.**
- (a) **Histogram** (+ box plot): shows the shape of one numeric distribution.
- (b) **Scatter plot**: relationship between two numeric variables.
- (c) **Bar chart** of counts: compares categories.
- (d) **Line plot**: change along an ordered (time) axis.
- (e) **Box plots side by side**: compare distributions and spreads across groups.

**A3.** A **histogram** shows the distribution of a *continuous numeric* variable: the x-axis is a number line divided into bins, and the bars touch. A **bar chart** shows a value per *category*: the x-axis is a set of separate categories, and the bars are separated. The order of histogram bins is fixed; the order of bars can be chosen.

**A4.** The line inside the box is the **median**; the box spans **Q1 to Q3** (the middle 50%, whose height is the IQR); the **whiskers** extend to the most extreme points within **1.5 × IQR** of the box; points beyond the whiskers are drawn individually as **outliers** (below Q1 − 1.5·IQR or above Q3 + 1.5·IQR).

**A5.** (1) Missing titles/labels/units → always label. (2) Bar-chart axis not starting at 0 → start at 0. (3) Rainbow colormaps or too many colours → sequential/diverging maps, consistent colours. (4) Overplotting → `alpha`, smaller markers. (5) Pie charts with many slices → bar charts. (6) Dual y-axes → separate subplots.

---

## B. Coding solutions

**B1.**
```python
import pandas as pd
import matplotlib.pyplot as plt
fit = pd.read_csv("../datasets/fitness_tracker.csv")
s = fit["sleep_hours"].dropna()

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(s, bins=20, edgecolor="white", color="#257de0")
ax.axvline(s.mean(), color="#f47230", lw=2, label=f"mean {s.mean():.2f}")
ax.axvline(s.median(), color="#00b894", lw=2, ls="--", label=f"median {s.median():.2f}")
ax.set(title="Distribution of sleep hours", xlabel="sleep (hours per night)", ylabel="participants")
ax.legend()
plt.show()
print(f"mean {s.mean():.2f}, median {s.median():.2f}, skew {s.skew():.2f}")
```
**Interpretation:** roughly symmetric and bell-shaped, centred near 7 hours, with mean ≈ median and skew close to 0. Most participants sleep between about 5 and 9 hours.

**B2.**
```python
import pandas as pd
import matplotlib.pyplot as plt
fit = pd.read_csv("../datasets/fitness_tracker.csv")
counts = fit["activity_level"].value_counts().reindex(["Low", "Moderate", "High"])

fig, ax = plt.subplots(figsize=(6, 4))
bars = ax.bar(counts.index, counts.values, color="#257de0")
ax.bar_label(bars, padding=3)
ax.set(title="Participants by activity level", xlabel="activity level", ylabel="participants",
       ylim=(0, counts.max() * 1.15))
plt.show()
print(counts)
```
**Interpretation:** Moderate is the largest group and High the smallest, so the groups are moderately imbalanced.

**B3.**
```python
import pandas as pd
import matplotlib.pyplot as plt
fit = pd.read_csv("../datasets/fitness_tracker.csv")

fig, ax = plt.subplots(figsize=(7, 4.5))
for gender, colour in [("Female", "#257de0"), ("Male", "#f47230")]:
    sub = fit[fit["gender"] == gender]
    ax.scatter(sub["bmi"], sub["resting_heart_rate"], s=15, alpha=0.5, color=colour, label=gender)
ax.set(title="BMI vs resting heart rate", xlabel="BMI (kg/m²)", ylabel="resting heart rate (bpm)")
ax.legend(title="gender")
plt.show()
print("correlation:", round(fit["bmi"].corr(fit["resting_heart_rate"]), 3))
```
**Interpretation:** a shapeless cloud with r close to 0 (about 0.1). BMI alone tells us almost nothing about resting heart rate here, and the two genders overlap completely. A "no relationship" result is a valid, useful finding.

**B4.**
```python
import pandas as pd
import matplotlib.pyplot as plt
fit = pd.read_csv("../datasets/fitness_tracker.csv")
order = ["Low", "Moderate", "High"]
fit["age_group"] = pd.cut(fit["age"], bins=[18, 30, 40, 50, 60, 70], right=False,
                          labels=["18-29", "30-39", "40-49", "50-59", "60-69"])

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].hist(fit["age"], bins=20, edgecolor="white", color="#257de0")
axes[0, 0].set(title="Age distribution", xlabel="age (years)", ylabel="participants")

axes[0, 1].boxplot([fit.loc[fit["activity_level"] == g, "calories_burned"] for g in order], tick_labels=order)
axes[0, 1].set(title="Calories by activity level", xlabel="activity level", ylabel="calories burned (kcal)")

steps_by_age = fit[fit["daily_steps"] < 30000].groupby("age_group", observed=True)["daily_steps"].mean()
axes[1, 0].plot(steps_by_age.index.astype(str), steps_by_age.values, marker="o", color="#257de0")
axes[1, 0].set(title="Mean daily steps by age group", xlabel="age group", ylabel="mean daily steps")

sleep = fit.groupby("gender")["sleep_hours"].mean()
axes[1, 1].bar(sleep.index, sleep.values, color="#257de0")
axes[1, 1].set(title="Mean sleep by gender", ylabel="hours", ylim=(0, 9))

fig.suptitle("Fitness tracker overview", fontsize=15)
fig.tight_layout()
fig.savefig("fitness_overview.png", dpi=150)
plt.show()
print(steps_by_age.round(0))
```
**Interpretation:** age is spread fairly evenly from 18 to 69; calories rise clearly with activity level; mean steps are similar across age groups (no age trend, consistent with the r ≈ 0 between age and steps); mean sleep is almost identical for both genders. Note `bins=[18, 30, ...]` with `right=False` gives the half-open groups [18, 30), [30, 40), …, and that the step outliers were excluded from the means.

**B5.**
```python
import pandas as pd
import matplotlib.pyplot as plt
houses = pd.read_csv("../datasets/house_prices.csv").drop_duplicates()
clean = houses[(houses["price"] < 1_000_000) & (houses["size_sqm"] < 1000)]
corr = clean.select_dtypes("number").corr()

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
labels = corr.columns
ax.set_xticks(range(len(labels)), labels, rotation=40, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if abs(v) > 0.6 else "black", fontsize=9)
fig.colorbar(im, ax=ax, label="r")
ax.set_title("Correlation matrix: house prices")
fig.tight_layout()
plt.show()
print(corr["price"].drop("price").sort_values(ascending=False).round(2))
```
**Interpretation:** `size_sqm` has the strongest correlation with price (about 0.91), followed by bedrooms (≈ 0.78) and bathrooms (≈ 0.61), which are themselves strongly correlated with size (largely redundant information). `age_years` and `distance_to_center_km` are only weakly negatively correlated with price (≈ −0.14 and −0.13). Their effects exist but are small next to size. Note that `.drop_duplicates()` and `.dropna()` aren't strictly needed for `.corr()` (it ignores NaNs pairwise), but removing the outliers matters a lot.

---

## C. Challenge solutions

**C1.**
```python
import pandas as pd
import matplotlib.pyplot as plt
houses = pd.read_csv("../datasets/house_prices.csv").drop_duplicates()

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(houses["price"], bins=50, edgecolor="white", color="#257de0")
axes[0].set(title="Price distribution", xlabel="price", ylabel="count")
axes[1].boxplot(houses["price"])
axes[1].set(title="Price box plot", ylabel="price")
axes[1].set_xticks([])
axes[2].scatter(houses["size_sqm"], houses["price"], s=10, alpha=0.5, color="#257de0")
axes[2].set(title="Size vs price", xlabel="size (m²)", ylabel="price")

big = houses.loc[houses["size_sqm"].idxmax()]
axes[2].annotate(f"{big['size_sqm']:.0f} m²: typo?", xy=(big["size_sqm"], big["price"]),
                 xytext=(2500, 1_200_000), arrowprops=dict(arrowstyle="->"))
rich = houses.loc[houses["price"].idxmax()]
axes[2].annotate(f"{rich['price']:,.0f}: luxury", xy=(rich["size_sqm"], rich["price"]),
                 xytext=(1200, 1_900_000), arrowprops=dict(arrowstyle="->"))
fig.tight_layout()
plt.show()

print(houses.nlargest(5, "price")[["house_id", "size_sqm", "bedrooms", "price"]])
print(houses.nlargest(3, "size_sqm")[["house_id", "size_sqm", "bedrooms", "price"]])
```
**Interpretation:** one house claims **4,500 m²** with an ordinary price and bedroom count. That's almost certainly a data-entry **error** (likely 450), so set it to missing (then impute) or drop it. Four houses priced at **1.45–2.1 million** have ordinary sizes; they look like genuine luxury sales or errors in the price. Their sizes don't justify the price, so they'd distort a price model either way. Reasonable choices: investigate the source, exclude them from a "typical homes" model (and say so), or keep them and model `log(price)`. Either way, **document the decision**.

**C2.**
```python
import pandas as pd
import matplotlib.pyplot as plt
df = pd.read_csv("../datasets/students_performance.csv").drop_duplicates()
yes = df.loc[df["internet_access"] == "Yes", "final_score"]
no = df.loc[df["internet_access"] == "No", "final_score"]
pass_rate = df.groupby("internet_access")["passed"].apply(lambda s: (s == "Yes").mean()).reindex(["No", "Yes"])

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].boxplot([no, yes], tick_labels=["No internet", "Internet"])
axes[0].set(title="Final score by internet access", ylabel="final score")
axes[0].annotate(f"difference in means: {yes.mean() - no.mean():+.1f} points",
                 xy=(0.5, 0.95), xycoords="axes fraction", ha="center")
bars = axes[1].bar(["No internet", "Internet"], pass_rate.values * 100, color=["#8a8a8a", "#257de0"])
axes[1].bar_label(bars, fmt="%.0f%%", padding=3)
axes[1].set(title="Pass rate (score ≥ 70)", ylabel="% passed", ylim=(0, 100))
fig.suptitle("Is internet access associated with better results?")
fig.tight_layout()
plt.show()
print(f"means: no {no.mean():.1f}, yes {yes.mean():.1f}; n = {len(no)} vs {len(yes)}")
print(pass_rate.round(3))
```
**Interpretation:** students with internet access score about 3 points higher on average (73.6 vs 70.4), and their pass rate is roughly 11 percentage points higher. The distributions overlap heavily, though: plenty of students without internet score well. Only 72 students lack access, so the estimate is uncertain (Module 5's test gave p ≈ 0.01–0.02). **Caution:** this is an *association*. Internet access may stand in for household income or study resources, and the data can't show that providing internet would raise scores.

---

## D. Mini-quiz answers

1. **(b)** `axes[1, 1]` (row 1, column 1)
2. **(c)** scatter
3. **(c)** mean > median
4. **(b)** `alpha`
5. **(c)** diverging, centred at 0
