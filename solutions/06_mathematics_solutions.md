# Module 6 Solutions: Mathematics

[Back to exercises](../exercises/06_mathematics_exercises.md)

---

## A. Conceptual answers

**A1.** "The vector of predictions, y-hat, equals the data matrix X times the weight vector w, plus the bias b." Shapes: $X$: (200, 5); $\mathbf w$: (5,); $X\mathbf w$: (200,); $b$: scalar (broadcast); $\hat{\mathbf y}$: (200,), one prediction per sample.

**A2.** (1) A **weighted sum** of the features: a linear model's score, e.g. price = 1500·size + 10000·bedrooms. (2) A measure of **similarity/alignment** between vectors: e.g. cosine similarity between two documents' word-count vectors, or between user and item vectors in a recommender.

**A3.** The sign gives the direction: a **positive** derivative means $J$ increases as $w$ increases, so **decrease** $w$; a **negative** derivative means **increase** $w$. (The update $w - \alpha\frac{dJ}{dw}$ does this automatically.) The size says how sensitive $J$ is to $w$ at this point: large → steep, so a big step is taken; near zero → close to a flat region or minimum.

**A4.** Multiplying many probabilities (each < 1) produces numbers so small that computers round them to 0 (**underflow**). Logs turn products into **sums** ($\log\prod p_i = \sum\log p_i$), which are numerically stable, and sums are easier to differentiate. Because log is increasing, maximising the log-likelihood gives the same answer as maximising the likelihood.

**A5.** (a) Too small: convergence is very slow, so many steps are needed. (b) Too large: steps overshoot the minimum, oscillate and can **diverge** (the loss explodes to inf/nan). Scaling helps because unscaled features with very different ranges create a long, narrow loss valley; no single learning rate suits every direction, so gradient descent zig-zags or diverges. Standardised features give a rounder valley where one α works well for all weights.

---

## B. Solutions

**B1.**
(a) $x = \mu + z\sigma = 70 + 1.5 \times 8 = $ **82**.
(b) $e^{5 - 2 - 1} = $ **$e^2$** ≈ 7.389.
(c) $\log_{10}(0.001) = $ **−3**; $\ln(e^4) = $ **4**.
(d) $3 + 5 + 7 + 9 = $ **24**.
```python
import numpy as np
print("(a)", 70 + 1.5 * 8)
print("(b)", np.exp(5) * np.exp(-2) / np.exp(1), "=", np.exp(2))
print("(c)", np.log10(0.001), np.log(np.exp(4)))
print("(d)", sum(2 * i + 1 for i in range(1, 5)))
```

**B2.**
(a) $\mathbf a + \mathbf b = [3, 3, 3]$; $3\mathbf a = [6, -3, 9]$; $\mathbf a\cdot\mathbf b = 2 - 4 + 0 = $ **−2**; $\|\mathbf a\| = \sqrt{4 + 1 + 9} = \sqrt{14} \approx 3.742$.
(b) $A$ is (2, 3); $A^T$ is (3, 2). $A\mathbf a = [1\cdot2 + 0\cdot(-1) + 2\cdot3,\; -1\cdot2 + 3\cdot(-1) + 1\cdot3] = $ **[8, −2]**.
(c) $AA$: (2,3)(2,3), inner dims 3 ≠ 2, so **undefined**. $AA^T$: (2,3)(3,2) = **(2, 2)**:
$AA^T = \begin{bmatrix}1+0+4 & -1+0+2\\ -1+0+2 & 1+9+1\end{bmatrix} = \begin{bmatrix}5 & 1\\ 1 & 11\end{bmatrix}$
```python
import numpy as np
a, b = np.array([2, -1, 3]), np.array([1, 4, 0])
A = np.array([[1, 0, 2], [-1, 3, 1]])
print(a + b, 3 * a, a @ b, round(np.linalg.norm(a), 3))
print(A.shape, A.T.shape, A @ a)
try:
    A @ A
except ValueError:
    print("A @ A is undefined")
print(A @ A.T)
```

**B3.**
(a) $f'(x) = 6x - 4$ → $f'(2) = $ **8**.
(b) $g'(x) = 3(2x-1)^2 \cdot 2 = 6(2x - 1)^2$ → $g'(2) = 6 \cdot 9 = $ **54**.
(c) $h'(x) = 5/x$ → $h'(2) = $ **2.5**.
(d) $k'(x) = 3e^{3x}$ → $k'(2) = 3e^6 \approx$ **1210.29**.
```python
import numpy as np
def num_deriv(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

cases = [
    ("3x^2-4x+7", lambda x: 3 * x**2 - 4 * x + 7, lambda x: 6 * x - 4),
    ("(2x-1)^3",  lambda x: (2 * x - 1) ** 3,     lambda x: 6 * (2 * x - 1) ** 2),
    ("5 ln x",    lambda x: 5 * np.log(x),        lambda x: 5 / x),
    ("e^(3x)",    lambda x: np.exp(3 * x),        lambda x: 3 * np.exp(3 * x)),
]
for name, f, df in cases:
    print(f"{name:10s} rule {df(2.0):10.4f} | numerical {num_deriv(f, 2.0):10.4f}")
```

**B4.**
(a) Let $e = 2w + b - 5$, so $J = e^2$. Then $\frac{\partial J}{\partial w} = 2e \cdot 2 = 4(2w + b - 5)$ and $\frac{\partial J}{\partial b} = 2e \cdot 1 = 2(2w + b - 5)$.
(b) At (1, 1): $e = 2 + 1 - 5 = -2$, so the gradient is $[-8, -4]$.
(c) $w = 1 - 0.1(-8) = 1.8$, $b = 1 - 0.1(-4) = 1.4$. $J$ goes from $(-2)^2 = 4$ to $(3.6 + 1.4 - 5)^2 = 0$. In this case one step reaches the minimum exactly.
```python
J = lambda w, b: (2 * w + b - 5) ** 2
w, b, lr = 1.0, 1.0, 0.1
e = 2 * w + b - 5
grad = (4 * e, 2 * e)
print("gradient:", grad, "| J before:", J(w, b))
w, b = w - lr * grad[0], b - lr * grad[1]
print("new (w, b):", (round(w, 4), round(b, 4)), "| J after:", round(J(w, b), 10))
```

**B5.**
(a) (32, 10)(10, 4) = (32, 4), plus the bias (4,) broadcast across the 32 rows → **(32, 4)**. (b) The inner dimension, **10**: the number of input features must equal $W$'s number of rows. (c) (32, 10)(4, 10) fails because 10 ≠ 4; use $W^T$ (`X @ W.T`) or store $W$ as (10, 4).
```python
import numpy as np
rng = np.random.default_rng(0)
X, W, b = rng.normal(size=(32, 10)), rng.normal(size=(10, 4)), rng.normal(size=4)
print((X @ W + b).shape)
W_wrong = W.T                       # shape (4, 10)
try:
    X @ W_wrong
except ValueError as e:
    print("error:", str(e)[:60], "...")
print("fixed:", (X @ W_wrong.T + b).shape)
```

---

## C. Challenge solutions

**C1.**
(a) $f'(x) = 2x - 6 = 0 \Rightarrow x = 3$, $f(3) = 9 - 18 + 13 = 4$. Minimum at **(3, 4)**.
```python
import numpy as np
import matplotlib.pyplot as plt
f = lambda x: x**2 - 6 * x + 13
df = lambda x: 2 * x - 6

fig, ax = plt.subplots(figsize=(8, 4.5))
for lr in [0.01, 0.1, 0.5, 0.9, 1.1]:
    x, values = 10.0, []
    for _ in range(50):
        values.append(f(x) - 4)         # distance above the minimum value (log-scale friendly)
        x = x - lr * df(x)
    print(f"alpha={lr:<4}: final x = {x:.6g}")
    ax.plot(np.array(values) + 1e-16, label=f"α = {lr}")
ax.set_yscale("log")
ax.set(title="Gradient descent on f(x) = x² − 6x + 13", xlabel="step", ylabel="f(x) − f_min (log scale)")
ax.legend()
plt.show()
```
(d) Each step multiplies the distance to the minimum by $(1 - 2\alpha)$. With **α = 0.5** the factor is 0, so the **first step lands exactly on x = 3**. With **α = 0.9** the factor is −0.8: it overshoots and oscillates around 3 but still converges. With **α = 1.1** the factor is −1.2, so each step overshoots by **more** than the last and the iterates **diverge** (|x| grows without bound). α = 0.01 is stable but slow (factor 0.98): still about 2.6 away from the minimum after 50 steps.

**C2.**
```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
h = pd.read_csv("../datasets/house_prices.csv").drop_duplicates().dropna(subset=["size_sqm"])
h = h[(h["price"] < 1_000_000) & (h["size_sqm"] < 1000)]
x, y = h["size_sqm"].to_numpy(), h["price"].to_numpy()

mu, sd = x.mean(), x.std()                       # (a)
z = (x - mu) / sd

w, b, lr = 0.0, 0.0, 0.1                         # (b)
for epoch in range(500):
    err = (w * z + b) - y
    w -= lr * 2 * np.mean(err * z)
    b -= lr * 2 * np.mean(err)

w_orig = w / sd                                  # (c)
b_orig = b - w * mu / sd
print(f"price ≈ {w_orig:,.0f} × size + {b_orig:,.0f}")

slope, intercept = np.polyfit(x, y, 1)           # (d)
print(f"polyfit: {slope:,.0f} × size + {intercept:,.0f}")

fig, ax = plt.subplots(figsize=(8, 4.5))         # (e)
ax.scatter(x, y, s=8, alpha=0.4)
xs = np.linspace(x.min(), x.max(), 100)
ax.plot(xs, w_orig * xs + b_orig, color="#f47230", lw=2.5, label="gradient-descent fit")
ax.set(title="Price vs size", xlabel="size (m²)", ylabel="price")
ax.legend()
plt.show()
```
**Interpretation of w:** each additional square metre is associated with roughly **2,000 more** in price, on average. That's higher than the 1,800 per m² used to simulate the data, because size also stands in for the extra bathrooms that come with bigger houses. The gradient-descent result matches `np.polyfit` to within rounding.

---

## D. Mini-quiz answers

1. **(c)** 1 + 4 + 9 = 14
2. **(a)** 3 × 5
3. **(b)** $4x^3$
4. **(b)** steepest increase
5. **(c)** 0
