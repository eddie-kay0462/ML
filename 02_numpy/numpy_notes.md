# NumPy: Theory Notes and Reference

Read this before the notebooks for the concepts; return to it as a cheat sheet.

---

## 1. The ndarray mental model

A NumPy array is a **block of memory holding numbers of one type**, plus a description of how to interpret it as a grid (its **shape**). This explains three facts:

1. **All elements share one dtype.** Mixing ints and floats gives floats; mixing numbers and strings gives strings, which is useless for maths.
2. **Operations are fast.** NumPy loops over raw memory in C rather than over Python objects.
3. **Reshaping is cheap.** `reshape` usually just changes the description, not the data.

## 2. Dimensions and shapes 🟥

| Object | ndim | Example shape | ML meaning |
|--------|------|---------------|------------|
| Scalar | 0 | `()` | a loss value, a learning rate |
| Vector | 1 | `(n,)` | one sample's features; all labels `y` |
| Matrix | 2 | `(m, n)` | a dataset `X`: m samples × n features |
| 3-D tensor | 3 | `(h, w, 3)` | one RGB image |
| 4-D tensor | 4 | `(batch, h, w, 3)` | a batch of images |

**Golden rule of ML data:** `X.shape == (n_samples, n_features)` and `y.shape == (n_samples,)`.

`(n,)` vs `(n, 1)` vs `(1, n)`: three different shapes.

```
(3,)    [1 2 3]          1-D, no notion of row/column
(3, 1)  [[1],[2],[3]]    2-D column: 3 samples × 1 feature
(1, 3)  [[1 2 3]]        2-D row:    1 sample  × 3 features
```

## 3. Indexing cheat sheet

| Expression | Selects | Result shape for `X.shape == (100, 5)` |
|------------|---------|----------------------------------------|
| `X[0]` | first row | `(5,)` |
| `X[:, 0]` | first column | `(100,)` |
| `X[:, [0]]` | first column, kept 2-D | `(100, 1)` |
| `X[:10]` | first 10 rows | `(10, 5)` |
| `X[:, 1:3]` | columns 1–2 | `(100, 2)` |
| `X[:, -1]` | last column | `(100,)` |
| `X[mask]` (mask shape `(100,)`) | rows where mask is True | `(k, 5)` |
| `X[[3, 7, 9]]` | rows 3, 7, 9 | `(3, 5)` |

**Views vs copies:** basic slices (`X[1:5]`) are **views** that share memory with the original. Boolean and fancy indexing return **copies**. Use `.copy()` when you intend to modify a slice independently.

## 4. Reshaping

- `a.reshape(r, c)`: the new shape must have the same `size`. One dimension may be `-1` ("infer it").
- `a.reshape(-1, 1)`: 1-D → column (the scikit-learn fix for a single feature).
- `a.flatten()` (copy) / `a.ravel()` (view if possible): any shape → 1-D.
- `a[:, np.newaxis]`: adds an axis, the same as `reshape(-1, 1)` for 1-D.

## 5. Broadcasting rules 🟥

To combine arrays of different shapes:

1. Write the shapes **right-aligned**.
2. Compare each pair of dimensions from the right. They're compatible if **equal** or if **one is 1** (missing dims count as 1).
3. The result takes the **larger** size in every dimension.

```
 X        (100, 5)          X        (100, 5)         X        (100, 5)
 mu            (5,)         col      (100, 1)         bad          (100,)
 ─────────────────          ─────────────────         ─────────────────
 result   (100, 5) ✔        result   (100, 5) ✔        5 vs 100 ✘ ERROR
```

## 6. Axis 🟥

`axis=k` = **the axis that is collapsed**.

```
X.shape = (n_samples, n_features)
X.mean(axis=0) -> (n_features,)   "per column / per feature"
X.mean(axis=1) -> (n_samples,)    "per row / per sample"
```

Use `keepdims=True` to keep the collapsed axis as size 1 so the result broadcasts back against `X`.

## 7. Function reference

| Category | Functions |
|----------|-----------|
| Create | `array, zeros, ones, full, arange, linspace, eye, empty_like, zeros_like` |
| Inspect | `.shape, .ndim, .size, .dtype, .astype()` |
| Reshape | `reshape, flatten, ravel, newaxis, T / transpose` |
| Combine/split | `concatenate, vstack, hstack, column_stack, split, array_split` |
| Element-wise maths | `+ - * / ** , sqrt, exp, log, abs, round, clip` |
| Aggregate | `sum, mean, median, min, max, argmin, argmax, std, var, percentile, cumsum` |
| NaN-safe | `nansum, nanmean, nanmedian, nanstd, nanmin, nanmax, isnan, isinf, isfinite, nan_to_num` |
| Logic | `where, any, all, unique, intersect1d` |
| Random | `rng = np.random.default_rng(seed)`; `rng.random, integers, uniform, normal, choice, permutation, shuffle` |
| Linear algebra | `@, dot, linalg.norm, linalg.inv, linalg.solve, eye` |

## 8. Vectorisation mindset

When you're about to write `for i in range(len(x)):` over numbers, ask: *"Can this be one expression on the whole array?"*

| Loop idea | Vectorised |
|-----------|-----------|
| add 1 to each element | `x + 1` |
| keep elements > 0 | `x[x > 0]` |
| count matches | `(a == b).sum()` |
| if/else per element | `np.where(cond, a, b)` |
| distance from each row to a point | `np.linalg.norm(X - p, axis=1)` |
| weighted sum per row | `X @ w` |

## 9. Error catalogue

| Error message (abridged) | Cause | Fix |
|--------------------------|-------|-----|
| `operands could not be broadcast together with shapes (4,3) (4,)` | trailing dims mismatch | `v.reshape(-1, 1)` or check which axis you meant |
| `matmul: Input operand 1 has a mismatch in its core dimension 0` | inner dims differ in `A @ B` | transpose one operand; print both shapes |
| `cannot reshape array of size 6 into shape (4,2)` | sizes don't match | product of the new shape must equal `size` |
| `The truth value of an array ... is ambiguous` | used `and`/`or`/`if` on an array | use `&`, `|`, `~` with parentheses, or `.any()`/`.all()` |
| `IndexError: too many indices for array` | `a[i, j]` on a 1-D array | check `ndim` |
| Result is `nan` | NaN in the input | `np.isnan(a).sum()`, then `nanmean` or impute |
| Original array changed unexpectedly | modified a view | `.copy()` |

> **🔗 Why This Matters for ML:** in your ML course you will constantly convert between pandas and NumPy (`df.to_numpy()`, `df[["col"]].values`), check `X.shape` before fitting, and read model internals such as `model.coef_` (an array). These notes are the vocabulary for all of that.
