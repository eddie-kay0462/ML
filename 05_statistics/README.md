# Module 5: Statistics Refresher for Machine Learning

⏱ **Estimated time:** 1 week (9 hours) · **Prerequisites:** Modules 1–4 · **Next:** [Module 6: Mathematics](../06_mathematics/README.md)

## Why this module matters

ML is, to a large extent, applied statistics at scale. Standardising features uses the mean and standard deviation; outlier handling uses quartiles; classifiers output conditional probabilities; train/test splitting is random sampling; and comparing two models properly means accounting for chance. You don't need to be a statistician, but you need this vocabulary and the intuitions behind it.

## Learning objectives

- Distinguish population vs sample, and the types of variable.
- Compute and interpret mean, median, mode, range, variance, std, percentiles, quartiles and IQR.
- Detect outliers with the IQR and z-score rules and decide how to treat them.
- Compute basic and conditional probabilities; apply Bayes' theorem.
- Recognise uniform, normal, Bernoulli and binomial distributions.
- Explain sampling, the standard error, stratification and sampling bias.
- Compute and interpret covariance and correlation; distinguish correlation from causation.
- Explain hypothesis tests, p-values and confidence intervals conceptually.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [statistics_notes.md](statistics_notes.md) | All concepts: intuition, example, formula, ML relevance; formula sheet | 3 h |
| 2 | [01_statistics_in_python.ipynb](01_statistics_in_python.ipynb) | Every calculation demonstrated on real datasets; simulations of CLT, sampling bias, confounding; permutation test, t-test, CIs | 3.5 h |
| 3 | [Exercises](../exercises/05_statistics_exercises.md) | 5 + 5 + 2 | 2 h |

## Priority map

| Topic | Priority |
|-------|----------|
| Population vs sample | 🟥 ESSENTIAL |
| Variable types | 🟥 ESSENTIAL |
| Mean, median, mode | 🟥 ESSENTIAL |
| Range | 🟧 IMPORTANT |
| Variance, standard deviation | 🟥 ESSENTIAL |
| Percentiles, quartiles, IQR | 🟥 ESSENTIAL |
| Outliers (IQR, z-score) | 🟥 ESSENTIAL |
| Probability rules | 🟥 ESSENTIAL |
| Conditional probability | 🟥 ESSENTIAL |
| Bayes' theorem | 🟧 IMPORTANT |
| Normal distribution, 68–95–99.7 | 🟥 ESSENTIAL |
| Uniform distribution | 🟧 IMPORTANT |
| Bernoulli & binomial | 🟥 ESSENTIAL (Bernoulli) / 🟧 IMPORTANT (binomial) |
| Central Limit Theorem | 🟧 IMPORTANT |
| Sampling, stratification, standard error | 🟥 ESSENTIAL |
| Sampling bias | 🟥 ESSENTIAL |
| Covariance | 🟧 IMPORTANT |
| Correlation; correlation vs causation | 🟥 ESSENTIAL |
| Spearman correlation | 🟦 OPTIONAL |
| Hypothesis testing, p-values, CIs | 🟧 IMPORTANT (conceptual) |
| t-test / permutation test mechanics | 🟦 OPTIONAL |

## ✔ Checkpoint

- [ ] Explain, using the salary example, when the median is better than the mean.
- [ ] Compute the IQR fences for a column and list what they flag.
- [ ] Compute P(target | feature value) from a crosstab and explain why it matters for modelling.
- [ ] Explain why r ≈ 0 doesn't mean "no relationship".
- [ ] Explain what a p-value of 0.01 does and does not mean.
