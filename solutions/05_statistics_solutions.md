# Module 5 Solutions: Statistics

[Back to exercises](../exercises/05_statistics_exercises.md)

---

## A. Conceptual answers

**A1.** The **population** is every case we care about (all future customers); a **sample** is the subset we observed. A model is trained on a sample but must work on the population. The test set acts as a fresh sample the model hasn't seen, so its score **estimates** performance on the population. Evaluating on the training sample would be like checking an exam with the answer sheet the student memorised.

**A2.** Mean > median by a lot, so the distribution is **right-skewed**: a minority of very high incomes pull the mean up. Report the **median** as "typical", and impute with the **median**, which isn't distorted by the extreme incomes.

**A3.** The deviations are measured from the sample mean $\bar x$, which is computed from the same data and sits closer to the points than the true $\mu$ would. Dividing by $n$ would therefore **underestimate** the population variance on average; dividing by $n-1$ corrects this (Bessel's correction). NumPy defaults to $n$ (`ddof=0`); pandas defaults to $n-1$ (`ddof=1`).

**A4.** The p-value is the probability of getting a result **at least as extreme as the one observed, assuming the null hypothesis is true**. It is often mistaken for "the probability that the null hypothesis is true" or "the probability the result is due to chance"; it is neither. It also says nothing about how *large* the effect is.

**A5.** (1) **Confounding:** wealthier or more educated parents tend to own more books *and* give their children advantages (tutoring, schools, time), and that third factor drives both. (2) **Reverse causation / shared interest:** academically engaged families buy more books, so interest in learning causes both book ownership and scores. (Also possible: selection effects or chance.)

---

## B. Coding solutions

**B1.**
By hand: sorted `[3, 4, 5, 6, 6, 8, 10]`, n = 7.
- mean = 42/7 = **6**; median = **6** (4th value); mode = **6**; range = 10 − 3 = **7**.
- deviations from 6: −2, 2, 0, −1, −3, 4, 0 → squares 4, 4, 0, 1, 9, 16, 0 → sum **34**.
- population variance = 34/7 ≈ **4.857**; sample variance = 34/6 ≈ 5.667 → sample std ≈ **2.380**.

```python
import numpy as np
import pandas as pd
x = np.array([4, 8, 6, 5, 3, 10, 6])
s = pd.Series(x)
print("mean", x.mean(), "| median", np.median(x), "| mode", s.mode().tolist())
print("range", x.max() - x.min())
print("population variance", round(np.var(x), 3))
print("sample std", round(np.std(x, ddof=1), 3), "| pandas", round(s.std(), 3))
```

**B2.**
```python
import pandas as pd
d = pd.read_csv("../datasets/house_prices.csv").drop_duplicates()["distance_to_center_km"].dropna()
q1, q3 = d.quantile([0.25, 0.75])
iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
print(f"Q1={q1:.2f} Q3={q3:.2f} IQR={iqr:.2f} fences=[{lo:.2f}, {hi:.2f}]")
print("outside fences:", ((d < lo) | (d > hi)).sum(), "| values:", sorted(d[d > hi].tolist()))
z = (d - d.mean()) / d.std()
print("|z| > 3:", (z.abs() > 3).sum())
```
Distance is right-skewed (it can't go below 0 but has a long tail), so all flagged values lie above the upper fence. These houses are simply far from the centre, so they're plausible and should be **kept**. The lower fence is negative, which is meaningless for a distance; that's a sign the symmetric IQR rule is a rough tool for skewed data.

**B3.**
```python
import pandas as pd
c = pd.read_csv("../datasets/telecom_churn.csv").drop_duplicates()
churned = c["churn"] == "Yes"
senior = c["senior_citizen"] == 1

print(f"(a) P(churn)               = {churned.mean():.3f}")
print(f"(b) P(churn | senior)      = {churned[senior].mean():.3f}")
print(f"    P(churn | not senior)  = {churned[~senior].mean():.3f}")
print(f"(c) P(churn | Fiber)       = {churned[c['internet_service'] == 'Fiber'].mean():.3f}")
print(f"(d) P(senior | churned)    = {senior[churned].mean():.3f}")
```
Seniors churn noticeably more often than non-seniors, so `senior_citizen` **is informative**. Note that (b) and (d) are different questions: P(churn | senior) ≠ P(senior | churn). Confusing them is a classic error.

**B4.**
```python
import numpy as np
from math import comb
rng = np.random.default_rng(0)

# (a) two dice
rolls = rng.integers(1, 7, size=(100_000, 2)).sum(axis=1)
print(f"(a) P(sum=7) simulated {np.mean(rolls == 7):.4f} | theory {6/36:.4f}")

# (b) at least 18 of 20 correct with p = 0.8
p_formula = sum(comb(20, k) * 0.8**k * 0.2**(20 - k) for k in range(18, 21))
p_sim = np.mean(rng.binomial(20, 0.8, 200_000) >= 18)
print(f"(b) P(X >= 18) formula {p_formula:.4f} | simulated {p_sim:.4f}")
```
About **0.206**: even a genuinely 80%-accurate model scores 90%+ on a 20-example test set about one time in five. **Small test sets give noisy accuracy estimates.**

**B5.**
```python
import pandas as pd
fit = pd.read_csv("../datasets/fitness_tracker.csv")
clean = fit[fit["daily_steps"] < 30000]
num = clean.select_dtypes("number")
result = pd.DataFrame({
    "pearson": num.corr()["daily_steps"],
    "spearman": num.corr(method="spearman")["daily_steps"],
}).drop("daily_steps").round(3)
print(result)

r_clean = clean["daily_steps"].corr(clean["calories_burned"])
r_all = fit["daily_steps"].corr(fit["calories_burned"])
print(f"steps-calories Pearson: without outliers {r_clean:.3f} | with outliers {r_all:.3f}")
```
**What changed:** including the three ~40,000-step glitches (which have *ordinary* calorie values) **reduces** the correlation substantially. Points far along the x-axis that don't follow the trend have a huge influence on Pearson's r. Spearman (rank-based) is far less affected. Lesson: clean impossible values before computing correlations, and always plot.

---

## C. Challenge solutions

**C1.**
```python
import numpy as np
import pandas as pd
df = pd.read_csv("../datasets/students_performance.csv").drop_duplicates()
yes = df.loc[df["extracurricular"] == "Yes", "final_score"].to_numpy()
no = df.loc[df["extracurricular"] == "No", "final_score"].to_numpy()

obs = yes.mean() - no.mean()                                  # (a)
print(f"(a) difference (Yes - No) = {obs:.2f} points  (n = {len(yes)} vs {len(no)})")

rng = np.random.default_rng(42)                               # (b)
pooled = np.concatenate([yes, no])
diffs = np.empty(10_000)
for i in range(10_000):
    perm = rng.permutation(pooled)
    diffs[i] = perm[:len(yes)].mean() - perm[len(yes):].mean()
p = np.mean(np.abs(diffs) >= abs(obs))
print(f"(b) permutation p-value = {p:.3f}")

se = np.sqrt(yes.var(ddof=1) / len(yes) + no.var(ddof=1) / len(no))   # (c)
print(f"(c) 95% CI: ({obs - 1.96 * se:.2f}, {obs + 1.96 * se:.2f})")
```
**(d) Conclusion:** students with extracurricular activities scored on average about 0.7 points *lower*, but a difference this small is entirely consistent with chance (p well above 0.05), and the confidence interval comfortably includes 0. We **fail to reject** the null hypothesis: there's no evidence in this data that extracurricular activities are associated with final scores either way.

**C2.**
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
pop = pd.read_csv("../datasets/house_prices.csv").drop_duplicates()
pop = pop[pop["price"] < 1_000_000]
true_mean = pop["price"].mean()
print(f"(a) true mean price: {true_mean:,.0f}")

means = np.array([pop["price"].sample(50, random_state=i).mean() for i in range(1000)])
print(f"(b) mean of sample means {means.mean():,.0f} | std {means.std():,.0f} | s/sqrt(50) {pop['price'].std() / np.sqrt(50):,.0f}")

near = pop[pop["distance_to_center_km"] <= 5]
biased = np.array([near["price"].sample(50, random_state=i).mean() for i in range(1000)])
print(f"(c) biased estimate {biased.mean():,.0f} | error {biased.mean() - true_mean:+,.0f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(means, bins=40, alpha=0.7, label="random samples")
ax.hist(biased, bins=40, alpha=0.7, label="central houses only")
ax.axvline(true_mean, color="black", lw=2, label="true mean")
ax.set(title="Sampling distribution of the mean (n = 50)", xlabel="sample mean price", ylabel="count")
ax.legend()
plt.show()
```
**Interpretation:** random samples are centred on the true mean (unbiased), with a spread close to $s/\sqrt{50}$, as theory predicts. The central-only survey is centred on a **higher** value, because houses near the centre are more expensive, so it systematically overestimates. Larger samples would make the biased estimate *more precise* (narrower), but around the **wrong** value: more data doesn't fix bias, only better sampling does. (Missing distances are excluded by the `<= 5` filter, a small additional bias.)

---

## D. Mini-quiz answers

1. **(d)** median
2. **(b)** 95%
3. **(c)** 0.2 × 0.8 = 0.16
4. **(b)** strong negative linear relationship (not causation)
5. **(b)** keeps class proportions equal in both sets
