# Module 2: NumPy for Numerical Computing

⏱ **Estimated time:** 1 week (10 hours) · **Prerequisites:** Module 1 · **Next:** [Module 3: Pandas](../03_pandas/README.md)

## Why this module is especially important

NumPy is the **engine underneath the whole Python ML stack**. pandas stores its columns in NumPy arrays, Matplotlib plots NumPy arrays, and scikit-learn models take NumPy arrays in and give NumPy arrays back. Most of the confusing errors beginners meet in ML (*"Expected 2D array"*, *"shapes not aligned"*, *"could not be broadcast"*) are NumPy shape problems.

**Give five topics extra attention:** shapes & dimensions, reshaping, broadcasting, vectorisation, and matrix multiplication.

## Learning objectives

- Explain why arrays are faster than lists and how they differ.
- Create arrays and describe them by `ndim`, `shape`, `size` and `dtype`.
- Index, slice, reshape, flatten, join and split arrays.
- Apply broadcasting rules and predict output shapes.
- Replace loops with vectorised expressions.
- Aggregate along `axis=0` and `axis=1` correctly.
- Filter with boolean masks; select with fancy indexing.
- Generate reproducible random numbers.
- Detect and handle `NaN`/`inf`.
- Compute dot products, matrix products and transposes, and implement `X @ w + b`.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [numpy_notes.md](numpy_notes.md) | Theory, shape cheat sheet, broadcasting rules, error catalogue | 1 h |
| 2 | [01_arrays_shapes_indexing.ipynb](01_arrays_shapes_indexing.ipynb) | arrays vs lists · creation · shape/dtype · indexing · reshape · flatten · join/split · boolean & fancy indexing | 2.5 h |
| 3 | [02_operations_broadcasting_aggregation.ipynb](02_operations_broadcasting_aggregation.ipynb) | element-wise ops · **broadcasting** · **vectorisation** · aggregation · **axis** · NaN/inf · random · ML operations | 3 h |
| 4 | [03_linear_algebra_with_numpy.ipynb](03_linear_algebra_with_numpy.ipynb) | vectors · dot product · **matrix multiplication** · transpose · identity · `X @ w + b` | 1.5 h |
| 5 | [Exercises](../exercises/02_numpy_exercises.md) | 5 + 5 + 2 | 1.5 h |
| 6 | [Project 1: NumPy Numerical Analysis](../08_practical_projects/project_1_numpy/README.md) | weather-station analysis | 2 h |

## Priority map

| Topic | Priority |
|-------|----------|
| Arrays vs lists, creating arrays | 🟥 ESSENTIAL |
| `shape`, `ndim`, `dtype`, understanding dimensions | 🟥 ESSENTIAL |
| Indexing & slicing (incl. `X[:, j]`) | 🟥 ESSENTIAL |
| `reshape` (esp. `reshape(-1, 1)`) | 🟥 ESSENTIAL |
| Flatten / ravel | 🟧 IMPORTANT |
| Joining & splitting | 🟧 IMPORTANT |
| Broadcasting | 🟥 ESSENTIAL |
| Vectorisation | 🟥 ESSENTIAL |
| Aggregations & `axis` | 🟥 ESSENTIAL |
| Boolean indexing | 🟥 ESSENTIAL |
| Fancy indexing | 🟧 IMPORTANT |
| Random numbers & seeds | 🟥 ESSENTIAL |
| NaN / inf handling | 🟥 ESSENTIAL |
| Dot product, `@`, transpose | 🟥 ESSENTIAL |
| Identity matrix | 🟧 IMPORTANT |
| Inverse, normal equation | 🟦 OPTIONAL |

## ✔ Checkpoint

- [ ] Given `X.shape == (150, 4)`, state the shapes of `X[:, 0]`, `X[:, :2]`, `X.mean(axis=0)`, `X.mean(axis=1)`, `X.T @ X`.
- [ ] Explain, using the right-alignment rule, why `(4, 3) + (4,)` fails and how to fix it.
- [ ] Standardise every column of a matrix in one line.
- [ ] Compute accuracy from two label arrays without a loop.
