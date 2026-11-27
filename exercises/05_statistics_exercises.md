# Module 5 Exercises: Statistics

[Solutions](../solutions/05_statistics_solutions.md) · Covers [Module 5](../05_statistics/README.md)

---

## A. Conceptual questions

**A1.** Explain the difference between a population and a sample, and why ML practitioners hold out a test set, in those terms.

**A2.** A city's household incomes have a mean of 9,200 and a median of 5,400. What does this tell you about the distribution? Which measure would you report as "typical income", and which would you use to impute missing incomes?

**A3.** Why do we divide by $n-1$ instead of $n$ when computing the sample variance? Which default does NumPy use, and which does pandas use?

**A4.** In your own words, what is a p-value? Give one thing it is commonly **mistaken** for.

**A5.** A study finds that people who own more books have children with higher test scores. Give two explanations other than "books cause higher scores".

---

## B. Practical coding exercises

**B1. (Beginner) By hand, then check.** For `x = [4, 8, 6, 5, 3, 10, 6]`, compute **by hand** the mean, median, mode, range, population variance and sample standard deviation. Then verify each with NumPy/pandas.

**B2. (Beginner) Quartiles and outliers.** For `house_prices.csv` (duplicates removed), compute Q1, Q3, the IQR and the IQR fences for `distance_to_center_km`. How many values lie outside the fences? Also compute the z-scores and count `|z| > 3`.

**B3. (Beginner → intermediate) Conditional probability.** Using `telecom_churn.csv` (duplicates removed), compute:
(a) P(churn); (b) P(churn | senior citizen) and P(churn | not senior); (c) P(churn | Fiber internet); (d) P(senior | churned). Is `senior_citizen` informative about churn?

**B4. (Intermediate) Distributions by simulation.** (a) Simulate 100,000 rolls of two dice and estimate P(sum = 7) (theory: 6/36). (b) A model is correct 80% of the time on each test example independently. Using the binomial formula **and** a simulation, find the probability it gets **at least 18 of 20** test examples right.

**B5. (Intermediate) Correlation.** Using `fitness_tracker.csv` (exclude `daily_steps ≥ 30000`), compute Pearson and Spearman correlations between `daily_steps` and every other numeric column. Then recompute the Pearson correlation between `daily_steps` and `calories_burned` **including** the outliers. What changed, and why?

---

## C. Challenge exercises

**C1. Is the difference real?** In `students_performance.csv` (duplicates removed), compare the `final_score` of students **with** vs **without** extracurricular activities.
(a) Compute the difference in means. (b) Run a permutation test with 10,000 shuffles and report a two-sided p-value. (c) Compute an approximate 95% confidence interval for the difference. (d) Write a conclusion in plain English, at α = 0.05.

**C2. Sampling bias simulation.** Use `house_prices.csv` (duplicates removed, `price < 1,000,000`) as the "population". (a) Compute the true mean price. (b) Draw 1,000 random samples of size 50 and plot the distribution of sample means; report the mean and std of the sample means and compare the std with $s/\sqrt{50}$. (c) Now simulate a **biased** survey that only reaches houses within 5 km of the centre: draw 1,000 samples of 50 from that subset only. How far off is the average estimate? Would collecting larger samples fix it?

---

## D. Mini-quiz

1. Which is most robust to outliers? (a) mean (b) range (c) standard deviation (d) median
2. In a normal distribution, about what % of values lie within 2 std of the mean? (a) 68% (b) 95% (c) 99.7% (d) 50%
3. A Bernoulli(0.2) variable has variance: (a) 0.2 (b) 0.04 (c) 0.16 (d) 0.8
4. r = −0.85 means: (a) weak negative (b) strong negative linear relationship (c) no relationship (d) causation
5. Using `stratify=y` in a train/test split mainly: (a) speeds up training (b) keeps class proportions equal in both sets (c) removes outliers (d) prevents all leakage
