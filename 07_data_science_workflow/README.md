# Module 7: The Essential Data Science Workflow

⏱ **Estimated time:** 1 week (10 hours, including Project 4) · **Prerequisites:** Modules 1–6 · **Next:** [Project 4](../08_practical_projects/project_4_full_eda/README.md) → [Final Readiness Assessment](../final_readiness_assessment/README.md)

## Why this module matters

Modules 1–6 gave you separate tools. This module joins them into **the process you'll repeat at the start of every ML project**: load → inspect → clean → explore → visualise → prepare X and y → split → scale/encode without leakage → export. It also introduces, at a beginner level, the ML vocabulary your course will assume: features, target, training/testing data, data leakage, standardisation, normalisation and encoding.

## Learning objectives

- Run the 15-step workflow end to end on a new dataset.
- Define and separate **features (X)** and **target (y)**; classify features as numerical, categorical (nominal/ordinal) or binary.
- Explain **why** we split into training and test sets, and do it correctly.
- Explain and avoid **data leakage** (target leakage, train–test contamination, duplicates).
- Apply **standardisation** and **min-max normalisation** correctly (fit on train, apply to both).
- **Encode** categorical variables (one-hot, ordinal, binary).
- Export an ML-ready dataset and verify it with a checklist.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [workflow_notes.md](workflow_notes.md) | The workflow diagram; X/y; feature types; train/test; leakage; scaling; encoding; glossary | 1.5 h |
| 2 | [01_end_to_end_workflow.ipynb](01_end_to_end_workflow.ipynb) | All 15 steps on the student dataset, manual and scikit-learn versions, leakage measured, Pipeline preview | 3 h |
| 3 | [Exercises](../exercises/07_workflow_exercises.md) | 5 + 5 + 2 | 1.5 h |
| 4 | [Project 4: Complete EDA](../08_practical_projects/project_4_full_eda/README.md) | house prices, end to end | 4 h |

> The notebook writes its prepared datasets to `07_data_science_workflow/output/`.

## Priority map

| Topic | Priority |
|-------|----------|
| The 15-step workflow | 🟥 ESSENTIAL |
| Features (X) and target (y) | 🟥 ESSENTIAL |
| Numerical vs categorical (nominal/ordinal) features | 🟥 ESSENTIAL |
| Train/test split, `random_state` | 🟥 ESSENTIAL |
| Stratified split | 🟧 IMPORTANT |
| Data leakage (all types) | 🟥 ESSENTIAL |
| fit-on-train / transform-both | 🟥 ESSENTIAL |
| Standardisation | 🟥 ESSENTIAL |
| Min-max normalisation | 🟥 ESSENTIAL |
| RobustScaler | 🟦 OPTIONAL |
| One-hot, ordinal, binary encoding | 🟥 ESSENTIAL |
| Baseline models | 🟧 IMPORTANT |
| scikit-learn Pipelines / ColumnTransformer | 🟦 OPTIONAL |

## ✔ Checkpoint

- [ ] List the 15 workflow steps from memory.
- [ ] Explain, with an example, two different kinds of data leakage.
- [ ] Say which preprocessing steps are safe before the split and which must come after.
- [ ] Standardise a column using training statistics and apply it to test data, by hand and with `StandardScaler`.
- [ ] Choose an encoding for: city, energy rating A–E, Yes/No.
