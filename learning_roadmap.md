# Learning Roadmap

A realistic plan for working through the handbook **at 8–10 hours per week over 10 weeks** (about 90 hours in total). If you have more time, compress it. If you have less, stretch it. **Understanding matters more than speed.** Don't move to the next module until you pass its checkpoint.

---

## The big picture: how the tools connect

```
                ┌──────────────────────────────────────────────┐
                │            MACHINE LEARNING COURSE            │
                │   (scikit-learn, models, training, testing)   │
                └──────────────────────────────────────────────┘
                                     ▲
             Module 7: Data Science Workflow (load → clean → explore → prepare)
                                     ▲
     ┌───────────────┬───────────────┼────────────────┬───────────────┐
     │   Pandas (M3) │ Matplotlib(M4)│ Statistics (M5)│ Mathematics(M6)│
     │  tables of    │  pictures of  │  summarising & │ vectors,      │
     │  data         │  data         │  uncertainty   │ derivatives   │
     └───────┬───────┴───────┬───────┘                └───────────────┘
             │               │
             ▼               ▼
        ┌────────────────────────┐
        │     NumPy (M2)         │  fast arrays of numbers: the engine
        └───────────┬────────────┘  underneath Pandas, Matplotlib and ML
                    ▼
        ┌────────────────────────┐
        │     Python (M1)        │  the language everything is written in
        └────────────────────────┘
```

- **Python** is the language.
- **NumPy** stores numbers in fast arrays. Pandas, Matplotlib and scikit-learn are all built on it.
- **Pandas** wraps NumPy arrays in labelled tables (DataFrames), which is how most real datasets arrive.
- **Matplotlib** turns arrays and DataFrames into charts.
- **Statistics** tells you how to summarise data and reason about uncertainty.
- **Mathematics** (linear algebra + calculus) explains how ML models represent data and *learn*.
- **The workflow** module joins them into the process you'll repeat in every ML project.

---

## Week-by-week plan

| Week | Module / activity | Hours | Targets for the week | Checkpoint ✔ |
|------|-------------------|-------|----------------------|--------------|
| **1** | M1 Python, Part 1 (notebook 01) | 8–10 | Variables, types, operators, strings, lists/tuples/sets/dicts, indexing & slicing | Can build and slice lists and dictionaries without notes |
| **2** | M1 Python, Parts 2–3 (notebooks 02, 03) + exercises | 9–10 | Conditionals, loops, comprehensions, functions, lambda, scope, exceptions, modules, files, classes | Score ≥ 70% on `exercises/01_python_exercises.md` |
| **3** | M2 NumPy (notebooks 01–03) + exercises + **Project 1** | 10 | Arrays, shape, reshape, broadcasting, vectorisation, axis, boolean indexing, matrix multiplication | Can predict the output shape of `A @ B` and of `X.mean(axis=0)` |
| **4** | M3 Pandas, Parts 1–2 (notebooks 01, 02) | 9 | Loading, inspecting, selecting (`loc`/`iloc`), filtering, sorting, cleaning, dtypes, strings, apply/map | Can load a CSV and answer "how many rows, which columns are missing?" in 2 minutes |
| **5** | M3 Pandas, Part 3 (notebook 03) + exercises + **Project 2** | 10 | GroupBy, aggregation, merge/concat, dates, EDA checklist, export | Project 2 completed |
| **6** | M4 Matplotlib (notebooks 01, 02) + exercises + **Project 3** | 9 | Figure/axes, all core chart types, subplots, interpretation | Can choose the right chart for a question and explain what it shows |
| **7** | M5 Statistics (notes + notebook) + exercises | 9 | Central tendency, spread, IQR/outliers, probability, distributions, correlation, hypothesis-testing intuition | Can compute and *interpret* std, IQR and correlation |
| **8** | M6 Mathematics (notes + notebook) + exercises | 9–10 | Vectors, matrices, dot product, shapes; derivatives, gradients, chain rule; gradient descent; logs, Σ notation | Can read `ŷ = Xw + b` and `Σ(yᵢ − ŷᵢ)²` aloud and explain them |
| **9** | M7 Workflow (notes + notebook) + exercises + **Project 4** | 10 | Features/target, train/test split, leakage, scaling, encoding | Project 4 completed end to end |
| **10** | Revision + **Final Readiness Assessment** | 8–10 | Review weak areas using the prerequisite checklist; take the assessment under time limits | ≥ 70% overall and ≥ 60% in every section |

### A typical study week (≈ 9 hours)

| Day | Activity | Time |
|-----|----------|------|
| Mon | Read theory notes; start notebook | 1.5 h |
| Tue | Finish notebook, re-typing code and experimenting | 1.5 h |
| Wed | Next notebook | 1.5 h |
| Thu | Exercises (conceptual + coding) **without** solutions | 1.5 h |
| Fri | Check answers; redo anything you got wrong | 1 h |
| Sat | Project / challenge exercises | 1.5 h |
| Sun | **Revision session** (see below) + rest | 0.5 h |

### Revision sessions

At the end of every week, spend 20–30 minutes on **active recall**:

1. Close everything. On blank paper, write down the 5 most important ideas from the week.
2. From memory, write code for 3 operations you learned (e.g. "filter rows where price > 100").
3. Run your code. Fix errors. Note what you forgot.
4. Every **3rd week**, redo 3 exercises from an *earlier* module (spaced repetition).

---

## Milestones

| Milestone | When | Evidence |
|-----------|------|----------|
| 🏁 **M1: Python fluency** | End of week 2 | Python exercises ≥ 70% |
| 🏁 **M2: Array thinking** | End of week 3 | Project 1 done; can explain broadcasting |
| 🏁 **M3: Data wrangler** | End of week 5 | Project 2 done |
| 🏁 **M4: Visual storyteller** | End of week 6 | Project 3 report written |
| 🏁 **M5: Quantitative reasoning** | End of week 8 | Stats + maths exercises ≥ 70% |
| 🏁 **M6: Ready for ML** | End of week 10 | Project 4 done + Final Assessment ≥ 70% |

---

## Compressed and extended schedules

| Situation | Plan |
|-----------|------|
| **Full-time (25–30 h/week)** | 3.5–4 weeks: weeks 1–2 → 4 days, then roughly one module every 3 days. |
| **Very limited time (4–5 h/week)** | 18–20 weeks: spend two calendar weeks on each row of the table above. |
| **ML course starts sooner than expected** | Do all 🟥 ESSENTIAL topics first (see [prerequisite_checklist.md](prerequisite_checklist.md)), then Project 4. Leave 🟦 OPTIONAL topics for later. |

---

## When you get stuck

1. Re-read the error message from the **bottom line up**. The last line names the error type.
2. Print things: `print(type(x))`, `print(x.shape)`, `df.head()`. Most beginner bugs are "this isn't the shape/type I thought".
3. Reduce the problem: test on 5 rows instead of 5,000.
4. Look at the relevant notebook section again.
5. Only then look at the solution, and afterwards **close it and redo the exercise from scratch.**
