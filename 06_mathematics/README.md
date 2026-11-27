# Module 6: Mathematics Refresher for Machine Learning

⏱ **Estimated time:** 1 week (9–10 hours) · **Prerequisites:** Modules 1–2 (NumPy), Module 5 helpful · **Next:** [Module 7: Workflow](../07_data_science_workflow/README.md)

## The goal: recognition, not proofs

This isn't a mathematics textbook. It covers what you need to **recognise, understand and apply** when an ML course writes $\hat{\mathbf y} = X\mathbf w + b$, $J(\theta) = \frac{1}{n}\sum(y_i - \hat y_i)^2$ or $\mathbf w \leftarrow \mathbf w - \alpha\nabla J$. Every idea is paired with code, so you can check your understanding by computing.

## Learning objectives

- Manipulate simple equations; use exponent and logarithm rules; read Σ notation and translate it to NumPy.
- Read standard ML notation ($\mathbf x, X, \hat y, \theta, \nabla, \alpha, \arg\min$, …).
- Work with vectors and matrices: dimensions, addition, scalar multiplication, dot product, matrix multiplication, transpose, identity; **track shapes**.
- Explain eigenvectors intuitively (for PCA).
- Explain functions, slopes, derivatives, partial derivatives, gradients and the chain rule.
- Explain and implement **gradient descent**, including the effect of the learning rate and of feature scaling.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [basic_math_and_notation.md](basic_math_and_notation.md) | **Part C**: algebra, exponents, logs, Σ, ML notation, reading equations | 1.5 h |
| 2 | [linear_algebra.md](linear_algebra.md) | **Part A**: scalars → matrices, dot/matrix products, transpose, identity, shapes, eigen-intuition | 2 h |
| 3 | [calculus.md](calculus.md) | **Part B**: functions, slopes, derivatives, partials, gradients, chain rule, optimisation, gradient descent | 2 h |
| 4 | [01_math_for_ml_in_python.ipynb](01_math_for_ml_in_python.ipynb) | All of the above in code, ending with **linear regression trained by gradient descent from scratch** | 2.5 h |
| 5 | [Exercises](../exercises/06_mathematics_exercises.md) | 5 + 5 + 2 | 1.5 h |

> Part C is listed first because its notation is used in Parts A and B.

## Priority map

| Topic | Priority |
|-------|----------|
| Algebraic manipulation | 🟥 ESSENTIAL |
| Exponents, $e^x$ | 🟥 ESSENTIAL |
| Logarithms | 🟥 ESSENTIAL |
| Summation notation | 🟥 ESSENTIAL |
| ML notation | 🟥 ESSENTIAL |
| Scalars, vectors, matrices, dimensions | 🟥 ESSENTIAL |
| Vector addition, scalar multiplication | 🟥 ESSENTIAL |
| Norms / distances | 🟧 IMPORTANT |
| Dot product | 🟥 ESSENTIAL |
| Matrix multiplication & shapes | 🟥 ESSENTIAL |
| Transpose | 🟥 ESSENTIAL |
| Identity matrix | 🟧 IMPORTANT |
| Inverse | 🟦 OPTIONAL |
| Eigenvalues/eigenvectors (intuition) | 🟦 OPTIONAL (revisit with PCA) |
| Functions, graphs, independent/dependent variables | 🟥 ESSENTIAL |
| Slopes and derivatives (meaning + basic rules) | 🟥 ESSENTIAL |
| Partial derivatives, gradients | 🟥 ESSENTIAL |
| Chain rule | 🟧 IMPORTANT (🟥 if your course covers neural networks) |
| Optimisation intuition, convexity | 🟧 IMPORTANT |
| Gradient descent & learning rate | 🟥 ESSENTIAL |

## ✔ Checkpoint

- [ ] Read $\text{MSE} = \frac{1}{n}\sum_{i=1}^n (y_i - \hat y_i)^2$ aloud and write it in one line of NumPy.
- [ ] Give the result shape of $(n \times d)(d \times h)$ and explain when matrix multiplication is impossible.
- [ ] Explain what the sign of a derivative tells gradient descent to do.
- [ ] Write the gradient-descent update rule and explain the role of α.
- [ ] Explain why unscaled features slow down gradient descent.
