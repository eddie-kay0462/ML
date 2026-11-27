# ML Foundations Handbook
### Python and Data Science Preparation for Beginners Entering Machine Learning

This handbook gets you ready for your **first Machine Learning course**. It won't make you an expert in Python or mathematics, and it isn't trying to. It gives you a practical foundation, so that when your ML course starts you can follow the code, handle datasets, read the maths and build simple models, without getting stuck on prerequisites every few minutes.

---

## How this handbook is organised

```
ml-foundations-handbook/
├── README.md                     ← you are here
├── SETUP.md                      ← install Python, Jupyter and the libraries
├── learning_roadmap.md           ← 10-week study plan with checkpoints
├── prerequisite_checklist.md     ← tick off what you know before starting ML
├── requirements.txt
│
├── 01_python_foundations/        ← Module 1: the Python language
├── 02_numpy/                     ← Module 2: numerical computing with arrays
├── 03_pandas/                    ← Module 3: tabular data manipulation
├── 04_matplotlib/                ← Module 4: data visualisation
├── 05_statistics/                ← Module 5: statistics for ML
├── 06_mathematics/               ← Module 6: linear algebra, calculus, notation
├── 07_data_science_workflow/     ← Module 7: putting it all together
├── 08_practical_projects/         ← Projects 1–4 (briefs + starter notebooks)
│
├── exercises/                    ← end-of-module exercises and mini-quizzes
├── solutions/                    ← answer keys + full project solutions
├── datasets/                     ← all data files + the script that creates them
└── final_readiness_assessment/   ← "Am I ready for Machine Learning?"
```

Every module folder has the same layout:

| File | Purpose |
|------|---------|
| `README.md` | Module overview, learning objectives, priority map, reading order |
| `*_notes.md` / `*.md` | **Theory**: concepts, diagrams, formulas, common mistakes, "Why This Matters for ML" |
| `NN_*.ipynb` | **Practice**: executed notebooks. Each one has explanations, code and the real output that code produced |

**Recommended way to study each module:**

1. Read the module `README.md` (5 min).
2. Read the theory notes.
3. Work through the notebooks **by retyping or re-running the code yourself**, not just reading it. Change values and predict what will happen before you run a cell.
4. Do the exercises in `exercises/` **without looking at** `solutions/`.
5. Check your answers, then do the module's project if it has one.

---

## Modules

| # | Module | Main notebooks | Exercises | Project |
|---|--------|----------------|-----------|---------|
| 1 | [Python Foundations](01_python_foundations/README.md) | 3 | [ex](exercises/01_python_exercises.md) | – |
| 2 | [NumPy](02_numpy/README.md) | 3 | [ex](exercises/02_numpy_exercises.md) | [Project 1](08_practical_projects/project_1_numpy/README.md) |
| 3 | [Pandas](03_pandas/README.md) | 3 | [ex](exercises/03_pandas_exercises.md) | [Project 2](08_practical_projects/project_2_pandas/README.md) |
| 4 | [Matplotlib](04_matplotlib/README.md) | 2 | [ex](exercises/04_matplotlib_exercises.md) | [Project 3](08_practical_projects/project_3_visualization/README.md) |
| 5 | [Statistics](05_statistics/README.md) | 1 | [ex](exercises/05_statistics_exercises.md) | – |
| 6 | [Mathematics](06_mathematics/README.md) | 1 | [ex](exercises/06_mathematics_exercises.md) | – |
| 7 | [Data Science Workflow](07_data_science_workflow/README.md) | 1 | [ex](exercises/07_workflow_exercises.md) | [Project 4](08_practical_projects/project_4_full_eda/README.md) |
| ★ | [Final Readiness Assessment](final_readiness_assessment/README.md) | – | – | Mini EDA |

---

## Priority levels used throughout

Every topic is tagged so you know where to spend effort:

| Tag | Meaning |
|-----|---------|
| 🟥 **ESSENTIAL** | Be comfortable with this *before* your ML course starts. |
| 🟧 **IMPORTANT** | Understand it; full mastery can come later. |
| 🟦 **OPTIONAL** | Nice to know; you can come back to it during your ML course. |

Look out for the recurring box:

> **🔗 Why This Matters for Machine Learning**
> It explains how the topic shows up in real ML code and courses.

---

## Datasets

All datasets are **simulated but realistic**. They include missing values, duplicates, inconsistent text and outliers, because real data is messy. To regenerate them (output is identical each time, since the seed is fixed):

```bash
python datasets/generate_datasets.py
```

| File | Rows | Used in |
|------|------|---------|
| `students_performance.csv` | 512 | Module 3, Module 7 |
| `retail_sales.csv` + `customers.csv` | 1,520 + 300 | Module 3, Project 2 |
| `retail_sample.xlsx` | 100 + 50 | Module 3 (Excel loading) |
| `weather_stations.csv` | 365 | Module 2, Project 1 |
| `fitness_tracker.csv` | 400 | Module 4, Project 3 |
| `house_prices.csv` | 810 | Module 7, Project 4 |
| `telecom_churn.csv` | 608 | Final assessment |

See [datasets/README.md](datasets/README.md) for a data dictionary.

---

## Versions

Developed and executed with **Python 3.13, NumPy 2.x, pandas 3.0, Matplotlib 3.11, SciPy 1.18, scikit-learn 1.9**. (SciPy and scikit-learn appear only in Modules 5 and 7, to show the standard tools next to the from-scratch versions.) The code also runs on **pandas 2.2** and NumPy ≥ 1.26. The one visible difference is that text columns show their dtype as `object` in pandas 2 and as `str` in pandas 3. See [SETUP.md](SETUP.md).

## Where to start

1. Follow [SETUP.md](SETUP.md).
2. Read [learning_roadmap.md](learning_roadmap.md).
3. Open [01_python_foundations/README.md](01_python_foundations/README.md).
