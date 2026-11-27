# Final Readiness Assessment: Am I Ready for Machine Learning?

Take this at the end of week 10, after Project 4. It tests the full set of prerequisites under realistic conditions.

| File | Purpose |
|------|---------|
| [assessment.md](assessment.md) | The questions (Parts A–F) |
| [answer_key.md](answer_key.md) | Answers, executed code and marking guides. **Open only after finishing.** |

## Coverage

| Area | Where it's tested |
|------|-------------------|
| Python fundamentals | A1–A4, Part C |
| NumPy | A5–A8, D1, D2 |
| Pandas | A9–A12, D3–D5, Part F |
| Matplotlib | A13–A14, Part E, Part F |
| Statistics | A15–A17, B1–B3, Part F step 4 |
| Linear algebra | A18, B4, D2 |
| Calculus fundamentals | A19–A20, B5, D2 (gradient) |
| Data preparation | B6–B8, Part F step 5 |
| Exploratory data analysis | Part F |

## Conditions

- **Time:** about 4 hours (it can be split into two sittings: A–B, then C–F).
- **Parts A–B:** closed book.
- **Parts C–F:** Python and the official NumPy, pandas and Matplotlib documentation are allowed; this handbook's notebooks and solutions are not.
- Work in a new notebook **inside this folder** so `../datasets/telecom_churn.csv` resolves.

## Grading rubric

| Part | Points | Marking |
|------|--------|---------|
| A: Multiple choice | 20 | 1 per correct answer |
| B: Conceptual | 16 | 2 each: 1 for the core idea, 1 for precision or a correct example |
| C: Python coding | 12 | 4 each: 2 working logic, 1 edge cases / correct structure, 1 correct output |
| D: NumPy & pandas | 20 | 4 each: correct code and results (partial credit per sub-part) |
| E: Visualisation | 10 | 5 each: 3 correct, labelled charts; 2 sound interpretation |
| F: Mini EDA | 22 | see the step-by-step guide in the answer key |
| **Total** | **100** | |

To check your section balance, convert each part to a percentage and also compute these **area scores**:

| Area score | Made up of |
|------------|------------|
| **Coding** (Python, NumPy, pandas) | A1–A12 + C + D (44 points) |
| **Visualisation & EDA** | A13–A14 + E + F (34 points) |
| **Maths & statistics** | A15–A20 + B1–B5 (16 points) |
| **Data preparation** | B6–B8 + Part F step 5 (12 points) |

*(Some questions count towards more than one area; that's intentional.)*

## What your score means

| Result | Interpretation | What to do |
|--------|----------------|------------|
| **≥ 80 overall and ≥ 70% in every area** | **Ready, with a strong foundation.** You'll be able to focus on ML concepts rather than tooling. | Start your ML course. Revisit 🟦 OPTIONAL topics as they come up. |
| **70–79 overall and ≥ 60% in every area** | **Ready.** Prerequisites are in place; some details will need refreshing. | Start your ML course, and spend 2–3 hours on your weakest area in the first weeks. |
| **55–69 overall, or any area below 60%** | **Nearly ready.** Specific gaps will slow you down. | Spend 1–2 weeks on the weak modules: redo their exercises and the matching project, then retake Parts C–F. |
| **< 55 overall** | **Not yet ready.** | Repeat the roadmap from the weakest module, focusing on 🟥 ESSENTIAL topics and the checklist below. Retake in 3–4 weeks. |

**Two non-negotiables** regardless of total score. Without these you'll struggle in any introductory ML course:
1. You can load, clean and split a dataset into X/y train/test **without leakage** (Part F step 5 ≥ 4/6).
2. You can reason about **array shapes** (A5–A8 and D2 all correct, or at most one error).

## After the assessment

Use [../prerequisite_checklist.md](../prerequisite_checklist.md) to tick off what you've mastered and to find exactly which notebook to revisit for anything you haven't.
