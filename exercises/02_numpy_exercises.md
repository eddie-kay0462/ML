# Module 2 Exercises: NumPy

[Solutions](../solutions/02_numpy_solutions.md) · Covers [Module 2](../02_numpy/README.md)

Start every coding answer with `import numpy as np`.

---

## A. Conceptual questions

**A1.** Give two reasons why NumPy arrays are preferred over Python lists for numerical work in ML.

**A2.** An array `X` has shape `(250, 6)`. In ML terms, what do 250 and 6 usually represent? What are `X.ndim` and `X.size`?

**A3.** State the broadcasting rule in your own words. Will these combinations work? If so, what is the result shape?
(a) `(5, 3) + (3,)` (b) `(5, 3) + (5,)` (c) `(5, 1) * (1, 4)` (d) `(4, 3) @ (3,)`

**A4.** What does `axis=0` mean in `X.mean(axis=0)` for a dataset of shape `(n_samples, n_features)`? What shape does the result have?

**A5.** What is the difference between `A * B` and `A @ B`? Give the shape requirements for each.

---

## B. Practical coding exercises

**B1. (Beginner) Creating and inspecting.** Create (a) a 1-D array of the integers 0–19, (b) reshape it to 4 rows × 5 columns, (c) print its shape, ndim, size and dtype, (d) create a 3×3 identity matrix and a 2×4 array of zeros with dtype `float32`.

**B2. (Beginner) Indexing.** Using `M = np.arange(1, 21).reshape(4, 5)`, extract: (a) the element in row 2, column 3; (b) the last row; (c) the second column as a 1-D array; (d) the second column as a 2-D column `(4, 1)`; (e) the 2×2 block in the bottom-right corner.

**B3. (Beginner → intermediate) Boolean filtering.** Generate 1,000 exam scores with `rng = np.random.default_rng(0); scores = rng.normal(65, 12, 1000).round(1)`. Find: (a) how many scores are above 80; (b) the mean of the scores between 50 and 70 (inclusive); (c) the fraction of failing scores (< 50); (d) a new array where scores above 100 are clipped to 100 and below 0 to 0.

**B4. (Intermediate) Axis aggregation and broadcasting.** For
```python
sales = np.array([[120, 135, 150, 160],
                  [ 80,  90,  85, 100],
                  [200, 210, 190, 220]])   # 3 shops x 4 quarters
```
compute: (a) total sales per shop; (b) average sales per quarter; (c) each shop's sales as a percentage of that shop's annual total (use `keepdims=True`); (d) each value minus its quarter's average (broadcasting).

**B5. (Intermediate) Missing values.** Given
```python
data = np.array([[1.0, 200.0, np.nan],
                 [2.0, np.nan, 3.5],
                 [np.nan, 180.0, 4.0],
                 [4.0, 220.0, 3.0]])
```
(a) count the NaNs per column; (b) compute each column's mean ignoring NaNs; (c) replace every NaN with its column mean; (d) verify no NaNs remain.

---

## C. Challenge exercises

**C1. Standardise and find nearest neighbours.** Create the dataset
```python
rng = np.random.default_rng(1)
X = np.column_stack([rng.uniform(18, 70, 50),          # age
                     rng.uniform(20000, 120000, 50)])  # income
query = np.array([35, 60000])
```
(a) Standardise `X` column-wise (mean 0, std 1) with broadcasting; transform `query` with the **same** means and stds. (b) Compute the Euclidean distance from the query to every row (without a loop). (c) Return the indices of the 3 nearest rows (hint: `np.argsort`). (d) Repeat (b) and (c) **without** standardising and compare. Which feature dominates the unscaled distances, and why does that matter for k-nearest-neighbours?

**C2. Linear model predictions and MSE in matrix form.** Given
```python
X = np.array([[1200, 3, 15], [850, 2, 30], [2000, 4, 5], [1500, 3, 20]], dtype=float)
w = np.array([150.0, 10000.0, -1200.0])
b = 25000.0
y = np.array([230000, 155000, 345000, 260000], dtype=float)
```
(a) State the shapes of `X`, `w` and the predictions before computing. (b) Compute predictions with one matrix operation. (c) Compute MSE, RMSE and MAE in vectorised form. (d) Compute the gradient of the MSE with respect to `w`, $\frac{2}{n}X^T(\hat y - y)$, and state its shape.

---

## D. Mini-quiz

1. `np.arange(12).reshape(3, -1).shape` is: (a) `(3, 3)` (b) `(3, 4)` (c) `(4, 3)` (d) error
2. `np.array([1, 2, 3]) * np.array([[1], [2]])` has shape: (a) `(3,)` (b) `(2, 3)` (c) `(3, 2)` (d) error
3. Which returns a **view** (shares memory)? (a) `a[1:4]` (b) `a[[1, 2, 3]]` (c) `a[a > 2]` (d) `a.copy()`
4. `np.mean(np.array([1, np.nan, 3]))` returns: (a) 2.0 (b) 1.33 (c) nan (d) error
5. `(2, 3) @ (3, 4)` gives shape: (a) `(2, 4)` (b) `(3, 3)` (c) `(2, 3)` (d) error
