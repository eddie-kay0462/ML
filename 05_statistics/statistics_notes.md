# Statistics Refresher for Machine Learning: Theory Notes

Each concept follows the same pattern: **intuition → real-world example → formula → where it appears in ML**. Every calculation is demonstrated in [01_statistics_in_python.ipynb](01_statistics_in_python.ipynb).

**Notation used throughout:** $x_1, x_2, \dots, x_n$ are $n$ observed values. $\sum_{i=1}^{n} x_i$ means "add up $x_i$ for $i = 1$ to $n$" (see [Module 6](../06_mathematics/basic_math_and_notation.md) for summation notation).

---

## Part A: Describing data

### A1. Population versus sample 🟥

- **Population:** *every* member of the group you care about (all customers, all possible houses).
- **Sample:** the subset you actually observed (the 800 houses in your CSV).

We almost never see the population, so we compute **statistics** on a sample to estimate **parameters** of the population. Conventional symbols: population mean $\mu$, standard deviation $\sigma$; sample mean $\bar x$, standard deviation $s$.

*Example:* a survey of 1,000 Ghanaian voters (sample) is used to estimate the opinion of all voters (population).

> **🔗 ML:** your training data is a **sample**. The model must perform on the **population** of future data, which is exactly why we hold out a test set to estimate real-world performance.

### A2. Variables and observations 🟥

- **Observation** (row, sample, record): one unit measured, e.g. one house.
- **Variable** (column, feature): one characteristic measured, e.g. size.

| Variable type | Sub-type | Examples | Typical summary |
|---------------|----------|----------|-----------------|
| **Numerical (quantitative)** | continuous | price, height, temperature | mean, median, std |
| | discrete | number of bedrooms, support calls | mean, median, counts |
| **Categorical (qualitative)** | nominal (no order) | city, colour, payment method | counts, mode |
| | ordinal (ordered) | energy rating A–E, education level | counts, median (by rank) |

> **🔗 ML:** the type decides the preprocessing: numerical features get *scaled*; nominal features get *one-hot encoded*; ordinal features can be mapped to ordered integers (Module 7).

### A3. Mean, median and mode 🟥

**Mean (average):**
$$\bar x = \frac{1}{n}\sum_{i=1}^{n} x_i$$

**Median:** the middle value when sorted (the average of the two middle values if $n$ is even).

**Mode:** the most frequent value. It's the only one of the three that works for nominal categories.

*Example:* salaries in a small firm: 3,000; 3,200; 3,500; 3,800; 50,000 (the CEO). Mean = 12,700; median = 3,500. The **mean is pulled by the outlier**; the median represents a "typical" salary much better.

| Use | When |
|-----|------|
| Mean | symmetric data, no extreme outliers |
| Median | skewed data or outliers (incomes, house prices) |
| Mode | categorical data; most common category |

> **🔗 ML:** imputing missing values (median for skewed numeric, mode for categorical); the **mean** is what linear regression predicts for given inputs; a "predict the mean" model is the **baseline** every regression model must beat; MSE loss is minimised by the mean, MAE by the median.

### A4. Range 🟥

$$\text{range} = \max - \min$$

Simple, but determined entirely by the two most extreme values, so it's very sensitive to outliers. It's mainly useful as a **sanity check** (an age range of 3–99 in a university dataset signals errors).

> **🔗 ML:** min-max normalisation divides by the range: $x' = (x - \min)/(\max - \min)$.

### A5. Variance and standard deviation 🟥🟥

**Intuition:** how far, typically, are values from the mean?

**Variance** is the average squared deviation from the mean:
$$\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i - \mu)^2 \quad\text{(population)} \qquad s^2 = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar x)^2 \quad\text{(sample)}$$

**Standard deviation** is the square root of the variance, so it's back in the **original units**:
$$\sigma = \sqrt{\sigma^2}, \qquad s = \sqrt{s^2}$$

Why square the deviations? Positive and negative deviations would otherwise cancel (they always sum to zero), and squaring penalises large deviations more.

**Why $n-1$ for a sample (Bessel's correction)?** The deviations are measured from $\bar x$, which was computed from the same data and is therefore "too close" to the points. Dividing by $n-1$ corrects the resulting underestimate. For large $n$ the difference is negligible.

| Library | Default |
|---------|---------|
| `np.std(x)`, `np.var(x)` | population ($n$), `ddof=0` |
| `pd.Series.std()`, `.var()` | sample ($n-1$), `ddof=1` |
| `statistics.stdev` | sample |

*Worked example:* $x = [2, 4, 4, 4, 5, 5, 7, 9]$, $\bar x = 5$. Squared deviations: 9, 1, 1, 1, 0, 0, 4, 16 → sum = 32. Population variance = 32/8 = **4**, so σ = **2**. Sample variance = 32/7 ≈ 4.571, so s ≈ 2.138.

> **🔗 ML:** **standardisation** $z = (x - \mu)/\sigma$ is one of the most common preprocessing steps. Variance is also central to the **bias–variance trade-off**, to PCA (directions of maximum variance), and to the loss function MSE (which is a variance-like quantity of the errors).

### A6. Percentiles and quartiles 🟥

The **p-th percentile** is the value below which p% of the data falls.
**Quartiles** split the sorted data into four parts:
- $Q_1$ = 25th percentile
- $Q_2$ = 50th percentile = **median**
- $Q_3$ = 75th percentile

*Example:* a child's height "at the 90th percentile" is taller than 90% of children the same age.

(There are several slightly different interpolation conventions; NumPy and pandas use linear interpolation by default.)

### A7. Interquartile range (IQR) 🟥

$$\text{IQR} = Q_3 - Q_1$$

The spread of the **middle 50%** of the data. Unlike the range or std, it is **robust**: unaffected by extreme values.

### A8. Outliers 🟥

An **outlier** is an observation that differs markedly from the others.

**IQR rule (Tukey's fences)**, used by box plots:
$$\text{outlier if } x < Q_1 - 1.5\,\text{IQR} \quad\text{or}\quad x > Q_3 + 1.5\,\text{IQR}$$

**z-score rule** (for roughly normal data): $z_i = (x_i - \bar x)/s$; flag $|z| > 3$.

```
 Q1 − 1.5·IQR      Q1        median       Q3      Q3 + 1.5·IQR
  ───┼───────────────[==========|==========]───────────────┼───  •  ← outlier
      lower fence                                    upper fence
```

**What to do with outliers.** Investigate first. Then:
| Situation | Action |
|-----------|--------|
| Impossible value (age 250, negative price) | fix if possible, otherwise set to missing or drop |
| Genuine but extreme (a mansion) | usually keep; consider a log transform or a robust model |
| Unclear | try the analysis with and without, and report both |

> **🔗 ML:** outliers can drag linear-regression lines and inflate MSE, distort mean/std-based scaling (consider `RobustScaler`, which uses the median and IQR), and they're the target of **anomaly detection** (fraud, faults).

---

## Part B: Probability

### B1. Probability fundamentals 🟥

**Probability** measures how likely an event is, from 0 (impossible) to 1 (certain).

With equally likely outcomes:
$$P(A) = \frac{\text{number of outcomes in } A}{\text{total number of outcomes}}$$

As a long-run frequency: the proportion of times $A$ happens over many repetitions.

| Rule | Formula | Example |
|------|---------|---------|
| Complement | $P(\text{not }A) = 1 - P(A)$ | P(not rolling a 6) = 5/6 |
| Addition (OR) | $P(A \cup B) = P(A) + P(B) - P(A \cap B)$ | P(king or heart) = 4/52 + 13/52 − 1/52 = 16/52 |
| Multiplication (AND), independent events | $P(A \cap B) = P(A)\,P(B)$ | two heads in a row = 0.5 × 0.5 = 0.25 |

**Independent** events don't influence each other (coin flips). **Dependent** events do (drawing cards without replacement).

### B2. Conditional probability 🟥

The probability of $A$ **given that** $B$ has occurred:
$$P(A \mid B) = \frac{P(A \cap B)}{P(B)}$$

Intuition: restrict your attention to the cases where $B$ happened, then ask how often $A$ also happened.

*Example (from a table of 1,000 customers):*

| | Churned | Stayed | Total |
|-|---------|--------|-------|
| Month-to-month contract | 240 | 310 | 550 |
| Long-term contract | 60 | 390 | 450 |
| Total | 300 | 700 | 1000 |

- $P(\text{churn}) = 300/1000 = 0.30$
- $P(\text{churn} \mid \text{month-to-month}) = 240/550 \approx 0.436$
- $P(\text{churn} \mid \text{long-term}) = 60/450 \approx 0.133$

The contract type changes the churn probability a lot, so it's a **useful feature**.

**Bayes' theorem** 🟧 reverses the conditioning:
$$P(A \mid B) = \frac{P(B \mid A)\,P(A)}{P(B)}$$

*Classic example:* a disease affects 1% of people; a test catches 95% of cases but gives 5% false positives. If you test positive:
$$P(\text{disease} \mid +) = \frac{0.95 \times 0.01}{0.95 \times 0.01 + 0.05 \times 0.99} = \frac{0.0095}{0.059} \approx 0.161$$
Only about **16%**! Rare conditions produce many false alarms. That's the same reason **accuracy is misleading on imbalanced data**.

> **🔗 ML:** classifiers output conditional probabilities $P(y = 1 \mid \mathbf x)$; **Naive Bayes** is built directly on Bayes' theorem; precision and recall are conditional probabilities.

### B3. Random variables and probability distributions 🟥

A **random variable** is a numerical outcome of a random process (the result of a die roll; tomorrow's temperature).
A **probability distribution** describes how likely each value is.

- **Discrete** distributions assign probabilities to separate values: the **PMF** (probability mass function) $P(X = k)$.
- **Continuous** distributions describe densities over a range: the **PDF** (probability density function). The probability of an interval is the **area** under the curve, and the total area is 1.

The **expected value** $E[X]$ is the long-run average: $E[X] = \sum_k k\,P(X = k)$ for discrete variables.

### B4. Uniform distribution 🟧

Every value in a range is equally likely.
- Discrete example: a fair die, $P(X=k) = 1/6$ for $k = 1..6$; $E[X] = 3.5$.
- Continuous $U(a, b)$: density $1/(b-a)$ on $[a, b]$; mean $(a+b)/2$; variance $(b-a)^2/12$.

> **🔗 ML:** random initialisation of weights; random search over hyperparameters; `rng.random()` is $U(0, 1)$.

### B5. Normal (Gaussian) distribution 🟥🟥

The bell curve, described by its mean $\mu$ (centre) and standard deviation $\sigma$ (width):
$$f(x) = \frac{1}{\sigma\sqrt{2\pi}}\, e^{-\frac{(x-\mu)^2}{2\sigma^2}}$$

You won't need to compute with this formula by hand; recognise its shape and parameters.

**The 68–95–99.7 rule:**

```
                         ▁▂▄▆█████▆▄▂▁
                     ▁▃▅███████████████▅▃▁
                 ▁▂▅█████████████████████████▅▂▁
   ───────────┼────────┼────────┼────────┼────────┼────────┼───────────
            μ−3σ     μ−2σ     μ−σ       μ       μ+σ     μ+2σ     μ+3σ
                              |←── 68% ──→|
                     |←──────────── 95% ────────────→|
            |←──────────────────── 99.7% ──────────────────────→|
```

**Why it's everywhere: the Central Limit Theorem (CLT)** 🟧. The **average** of many independent random quantities is approximately normally distributed, *whatever* the shape of the individual quantities. Many measurements (heights, measurement errors) are sums of many small effects.

**Standard normal:** $Z \sim N(0, 1)$. Any normal value can be converted with $z = (x - \mu)/\sigma$. The z-score says "how many standard deviations from the mean".

> **🔗 ML:** linear regression assumes normally distributed errors; standardised features have mean 0 and std 1; weight initialisation; Gaussian Naive Bayes; anomaly detection via z-scores.

### B6. Bernoulli and binomial distributions 🟥

**Bernoulli($p$):** a single trial with two outcomes, 1 ("success") with probability $p$ and 0 otherwise. Mean $p$, variance $p(1-p)$.
*Example:* does this customer churn (1) or not (0)?

**Binomial($n$, $p$):** the number of successes in $n$ independent Bernoulli trials.
$$P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}, \qquad \binom{n}{k} = \frac{n!}{k!(n-k)!}$$
Mean $np$, variance $np(1-p)$.

*Example:* if 30% of customers churn, the probability that exactly 3 of 10 churn is $\binom{10}{3}(0.3)^3(0.7)^7 \approx 0.267$.

> **🔗 ML:** every binary classification label is a Bernoulli variable; **logistic regression** models its $p$; the log-loss (binary cross-entropy) comes from the Bernoulli likelihood; the binomial describes how many test predictions will be correct, which is why accuracy measured on a small test set is noisy.

---

## Part C: Sampling

### C1. Sampling 🟥

How you select the sample determines what you can conclude.

| Method | How | Note |
|--------|-----|------|
| **Simple random** | every member equally likely | the default ideal |
| **Stratified** | random sampling within groups, preserving proportions | keeps rare classes represented |
| **Systematic** | every k-th item | can go wrong if the data has a periodic pattern |
| **Convenience** | whatever is easy | prone to bias |
| **Bootstrap** 🟧 | resample *with replacement* from your sample | estimates the uncertainty of a statistic |

**Sampling variability:** different random samples give different statistics. The **standard error** of the mean measures this:
$$SE_{\bar x} = \frac{s}{\sqrt{n}}$$
Quadrupling the sample size halves the uncertainty.

> **🔗 ML:** `train_test_split` is random sampling; `stratify=y` is stratified sampling (essential for imbalanced classes); cross-validation repeats the sampling to average out variability; Random Forests use bootstrap samples.

### C2. Sampling bias 🟥

**Sampling bias** occurs when the sample systematically differs from the population, so conclusions don't generalise.

| Type | Example |
|------|---------|
| **Selection bias** | training a loan-default model only on customers who were *approved* in the past |
| **Survivorship bias** | studying only companies that still exist |
| **Non-response bias** | only satisfied customers answer the survey |
| **Time/coverage bias** | a model trained on 2019 data used in a very different 2024 market |

No amount of data or clever modelling fixes a biased sample. Collecting more of the same biased data only makes you more confident in the wrong answer.

> **🔗 ML:** a major cause of models that work in the lab and fail in production, and of unfair models (e.g. face recognition trained on unrepresentative photos).

---

## Part D: Relationships between variables

### D1. Covariance 🟧

**Intuition:** do two variables move together?
$$\text{cov}(X, Y) = \frac{1}{n-1}\sum_{i=1}^{n}(x_i - \bar x)(y_i - \bar y)$$

When both are above their means (or both below) at the same time, the products are positive → positive covariance. The problem is that its size depends on the **units** (cm vs m changes it by 100×), so it's hard to interpret on its own.

### D2. Correlation 🟥🟥

**Pearson correlation** standardises covariance into $[-1, +1]$:
$$r = \frac{\text{cov}(X, Y)}{s_X\, s_Y}$$

| $r$ | Meaning |
|-----|---------|
| +1 | perfect positive linear relationship |
| about ±0.7 to ±1 | strong |
| about ±0.3 to ±0.7 | moderate |
| about 0 to ±0.3 | weak |
| 0 | no **linear** relationship |
| −1 | perfect negative linear relationship |

(These thresholds are rough conventions that vary by field.)

Caveats:
- Measures **linear** relationships only. A perfect U-shape can have $r \approx 0$.
- **Sensitive to outliers** (Anscombe's quartet).
- **Spearman correlation** 🟧 (correlation of ranks) captures monotonic non-linear relationships and is more robust: `df.corr(method="spearman")`.

> **🔗 ML:** feature selection (features correlated with the target), detecting **multicollinearity** (features highly correlated with each other), and $R^2$ in simple linear regression equals $r^2$.

### D3. Correlation versus causation 🟥

**Correlation does not imply causation.** Two variables can move together because:
1. A causes B.
2. B causes A (reverse causation).
3. A **confounder** C causes both. *Ice-cream sales and drownings are correlated because hot weather drives both.*
4. Coincidence (with enough variables, some will correlate by chance).

Establishing causation requires **randomised controlled experiments** (A/B tests) or specialised causal-inference methods.

> **🔗 ML:** most ML models learn **correlations**, which is fine for *prediction* but dangerous for *decisions*. "Customers who use feature X churn less" doesn't mean forcing everyone to use X will reduce churn.

---

## Part E: Inference (introductory, conceptual)

### E1. Hypothesis testing 🟧

A framework for deciding whether an observed effect is likely real or could plausibly be due to random chance.

1. **Null hypothesis $H_0$:** "no effect / no difference" (e.g. internet access makes no difference to scores).
2. **Alternative $H_1$:** "there is an effect".
3. Compute a **test statistic** from the data (e.g. the difference in means).
4. Ask: **if $H_0$ were true, how surprising would a result this extreme be?** That probability is the **p-value**.
5. If the p-value is below a chosen **significance level** $\alpha$ (commonly 0.05), **reject $H_0$**.

**Errors:**
| | $H_0$ true | $H_0$ false |
|-|-----------|------------|
| Reject $H_0$ | **Type I error** (false positive), rate α | correct |
| Don't reject | correct | **Type II error** (false negative) |

Common tests: **t-test** (compare two means), **chi-square test** (association between categorical variables), **permutation test** (shuffle labels to simulate $H_0$; shown in the notebook, and very intuitive).

### E2. P-values: what they are and aren't 🟧

**The p-value is** the probability of seeing data at least as extreme as yours *assuming the null hypothesis is true*.

**It is NOT:**
- ❌ the probability that $H_0$ is true;
- ❌ the probability the result is due to chance;
- ❌ a measure of how *large* or *important* the effect is. With huge samples, tiny, useless effects get tiny p-values.

### E3. Confidence intervals 🟧

A range of plausible values for a population parameter, computed from a sample. For a mean (large $n$):
$$\bar x \pm 1.96 \times \frac{s}{\sqrt n} \qquad \text{(approximate 95\% CI)}$$

**Correct interpretation:** if we repeated the sampling many times, about 95% of the intervals built this way would contain the true mean. (Not "there's a 95% probability that the true mean is in *this* interval"; the true mean is fixed, and it's the interval that varies.)

Wider interval = more uncertainty. It narrows with larger $n$ and less variable data.

> **🔗 ML:** report model scores with uncertainty (e.g. accuracy 0.85 ± 0.03 across cross-validation folds); A/B testing a new model against the old one; deciding whether model A is *really* better than model B or just lucky on this test set.

---

## Formula sheet

| Quantity | Formula |
|----------|---------|
| Mean | $\bar x = \frac{1}{n}\sum x_i$ |
| Sample variance | $s^2 = \frac{1}{n-1}\sum (x_i - \bar x)^2$ |
| Sample std | $s = \sqrt{s^2}$ |
| z-score | $z = (x - \bar x)/s$ |
| IQR | $Q_3 - Q_1$ |
| IQR fences | $Q_1 - 1.5\,\text{IQR}$, $Q_3 + 1.5\,\text{IQR}$ |
| Conditional probability | $P(A\mid B) = P(A\cap B)/P(B)$ |
| Bayes | $P(A\mid B) = P(B\mid A)P(A)/P(B)$ |
| Bernoulli mean, var | $p$, $p(1-p)$ |
| Binomial PMF | $\binom{n}{k}p^k(1-p)^{n-k}$ |
| Binomial mean, var | $np$, $np(1-p)$ |
| Covariance | $\frac{1}{n-1}\sum (x_i-\bar x)(y_i - \bar y)$ |
| Correlation | $r = \text{cov}(X,Y)/(s_X s_Y)$ |
| Standard error of the mean | $s/\sqrt n$ |
| 95% CI for a mean (approx.) | $\bar x \pm 1.96\, s/\sqrt n$ |
