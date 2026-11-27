# Module 2 Solutions: NumPy

[Back to exercises](../exercises/02_numpy_exercises.md)

---

## A. Conceptual answers

**A1.** (1) **Speed:** operations run in compiled C over contiguous memory, typically tens of times faster than Python loops. (2) **Vectorised maths:** `a * 2` or `a + b` work element-wise, matching mathematical notation; lists would repeat or concatenate instead. (Also: lower memory use, multi-dimensional support, and every ML library expects arrays.)

**A2.** 250 samples (rows/observations) and 6 features (columns). `X.ndim == 2`, `X.size == 1500`.

**A3.** Compare shapes from the **right**; each pair of dimensions must be equal or one of them must be 1 (a missing dimension counts as 1). The size-1 dimension is stretched.
- (a) `(5, 3) + (3,)` → ✔ `(5, 3)`
- (b) `(5, 3) + (5,)` → ✘ error (3 vs 5). Reshape to `(5, 1)` to add one value per row.
- (c) `(5, 1) * (1, 4)` → ✔ `(5, 4)`
- (d) `(4, 3) @ (3,)` → ✔ `(4,)`. This is matrix multiplication (inner dims 3 = 3), not broadcasting.

**A4.** `axis=0` collapses the rows (samples), computing one value **per column/feature**. The result has shape `(n_features,)`.

**A5.** `A * B` is **element-wise** multiplication: shapes must be equal or broadcastable. `A @ B` is **matrix multiplication**: the inner dimensions must match, `(m, n) @ (n, p) → (m, p)`.

---

## B. Coding solutions

**B1.**
```python
import numpy as np
a = np.arange(20)
M = a.reshape(4, 5)
print(M)
print("shape:", M.shape, "ndim:", M.ndim, "size:", M.size, "dtype:", M.dtype)
I = np.eye(3)
Z = np.zeros((2, 4), dtype=np.float32)
print(I)
print(Z, Z.dtype)
```

**B2.**
```python
import numpy as np
M = np.arange(1, 21).reshape(4, 5)
print(M)
print("(a)", M[2, 3])              # 14
print("(b)", M[-1])                # [16 17 18 19 20]
print("(c)", M[:, 1])              # [ 2  7 12 17]
print("(d)", M[:, [1]].shape)      # (4, 1)   or M[:, 1].reshape(-1, 1)
print("(e)\n", M[-2:, -2:])        # [[14 15] [19 20]]
```

**B3.**
```python
import numpy as np
rng = np.random.default_rng(0)
scores = rng.normal(65, 12, 1000).round(1)

print("(a) above 80:", (scores > 80).sum())
mid = scores[(scores >= 50) & (scores <= 70)]
print("(b) mean of 50-70:", round(mid.mean(), 2))
print("(c) fail fraction:", (scores < 50).mean())
clipped = np.clip(scores, 0, 100)
print("(d) min/max before:", scores.min(), scores.max(), "| after:", clipped.min(), clipped.max())
```
With a mean of 65 and a std of 12, theory predicts about 10.6% above 80 and about 10.6% below 50; the output is close to that. With this seed the maximum is 101.8, an impossible exam score, so clipping matters here.

**B4.**
```python
import numpy as np
sales = np.array([[120, 135, 150, 160],
                  [ 80,  90,  85, 100],
                  [200, 210, 190, 220]])

per_shop = sales.sum(axis=1)                       # collapse quarters -> one per shop
per_quarter = sales.mean(axis=0)                   # collapse shops -> one per quarter
pct_of_shop = sales / sales.sum(axis=1, keepdims=True) * 100   # (3,4) / (3,1)
centred = sales - per_quarter                      # (3,4) - (4,)

print("(a)", per_shop)                             # [565 355 820]
print("(b)", per_quarter.round(2))
print("(c)\n", pct_of_shop.round(1))
print("    rows sum to 100:", pct_of_shop.sum(axis=1).round(6))
print("(d)\n", centred.round(2))
```

**B5.**
```python
import numpy as np
data = np.array([[1.0, 200.0, np.nan],
                 [2.0, np.nan, 3.5],
                 [np.nan, 180.0, 4.0],
                 [4.0, 220.0, 3.0]])

print("(a)", np.isnan(data).sum(axis=0))           # [1 1 1]
col_means = np.nanmean(data, axis=0)
print("(b)", col_means.round(3))                   # [2.333 200. 3.5]

filled = data.copy()
rows, cols = np.where(np.isnan(filled))
filled[rows, cols] = col_means[cols]
# Alternative one-liner: filled = np.where(np.isnan(data), col_means, data)   (broadcasting)
print("(c)\n", filled.round(3))
print("(d) NaNs left:", np.isnan(filled).sum())
```

---

## C. Challenge solutions

**C1.**
```python
import numpy as np
rng = np.random.default_rng(1)
X = np.column_stack([rng.uniform(18, 70, 50), rng.uniform(20000, 120000, 50)])
query = np.array([35, 60000])
np.set_printoptions(suppress=True)   # plain numbers instead of scientific notation

# (a) standardise with the data's own mean/std; apply the SAME parameters to the query
mu, sd = X.mean(axis=0), X.std(axis=0)
X_std = (X - mu) / sd
q_std = (query - mu) / sd

# (b) distances without a loop
d_std = np.sqrt(((X_std - q_std) ** 2).sum(axis=1))
# (c) three nearest
nearest_std = np.argsort(d_std)[:3]
print("scaled   nearest:", nearest_std)
print(X[nearest_std].round(0))

# (d) unscaled
d_raw = np.linalg.norm(X - query, axis=1)
nearest_raw = np.argsort(d_raw)[:3]
print("unscaled nearest:", nearest_raw)
print(X[nearest_raw].round(0))
```
**Interpretation:** without scaling, **income dominates**. A difference of 1,000 in income outweighs a difference of 30 years in age, so the "nearest" rows are simply those with the closest income, whatever their age. After standardising, both features contribute comparably and the neighbours are close in age *and* income. kNN relies entirely on distances, so unscaled features silently decide the result. That's why scaling is mandatory for distance-based models.

**C2.**
```python
import numpy as np
X = np.array([[1200, 3, 15], [850, 2, 30], [2000, 4, 5], [1500, 3, 20]], dtype=float)
w = np.array([150.0, 10000.0, -1200.0])
b = 25000.0
y = np.array([230000, 155000, 345000, 260000], dtype=float)

# (a) X: (4, 3), w: (3,), predictions: (4,)
y_hat = X @ w + b                                   # (b)
print("predictions:", y_hat)

err = y_hat - y                                     # (c)
mse = np.mean(err ** 2)
print(f"MSE = {mse:,.0f}  RMSE = {np.sqrt(mse):,.1f}  MAE = {np.mean(np.abs(err)):,.1f}")

grad_w = (2 / len(y)) * X.T @ err                   # (d) (3,4) @ (4,) -> (3,)
print("gradient:", grad_w, "shape:", grad_w.shape)
```
By hand for the first house: 1200·150 + 3·10000 − 15·1200 + 25000 = 180000 + 30000 − 18000 + 25000 = **217,000**. The gradient has one entry per weight, `(3,)`, which is exactly what gradient descent needs to update `w`.

---

## D. Mini-quiz answers

1. **(b)** `(3, 4)`
2. **(b)** `(2, 3)`: `(3,)` with `(2, 1)` broadcasts to `(2, 3)`.
3. **(a)** Basic slices are views; fancy and boolean indexing return copies.
4. **(c)** `nan`. Use `np.nanmean`.
5. **(a)** `(2, 4)`
