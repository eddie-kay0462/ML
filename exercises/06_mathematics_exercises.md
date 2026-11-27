# Module 6 Exercises: Mathematics

[Solutions](../solutions/06_mathematics_solutions.md) · Covers [Module 6](../06_mathematics/README.md)

Do the "by hand" parts on paper first, then check with code.

---

## A. Conceptual questions

**A1.** Read this formula aloud in words and state the shape of every symbol, given $X$ has 200 rows and 5 columns:
$$\hat{\mathbf y} = X\mathbf w + b$$

**A2.** What two things does the dot product $\mathbf w \cdot \mathbf x$ represent in ML? Give an example of each.

**A3.** What does the **sign** of the derivative $\frac{dJ}{dw}$ at the current $w$ tell gradient descent to do? What does its **size** tell you?

**A4.** Explain why ML works with **log**-probabilities rather than multiplying raw probabilities.

**A5.** What happens to gradient descent if the learning rate is (a) too small, (b) too large? Why does feature scaling help?

---

## B. Practical exercises

**B1. (Beginner) Algebra, exponents and logs, by hand.**
(a) Solve $z = \frac{x - \mu}{\sigma}$ for $x$. If $z = 1.5$, $\mu = 70$, $\sigma = 8$, what is $x$?
(b) Simplify $\frac{e^{5} \cdot e^{-2}}{e^{1}}$.
(c) Compute $\log_{10}(0.001)$ and $\ln(e^{4})$.
(d) Write $\sum_{i=1}^{4} (2i + 1)$ out in full and evaluate it.
Check (a)–(d) with Python.

**B2. (Beginner) Vectors and matrices by hand.** With $\mathbf a = [2, -1, 3]$, $\mathbf b = [1, 4, 0]$, $A = \begin{bmatrix}1 & 0 & 2\\ -1 & 3 & 1\end{bmatrix}$:
(a) $\mathbf a + \mathbf b$, $3\mathbf a$, $\mathbf a \cdot \mathbf b$, $\|\mathbf a\|$
(b) the shape of $A$ and of $A^T$; compute $A\mathbf a$
(c) Is $A A$ defined? Is $A A^T$? Give the shape if so, and compute $AA^T$.
Check with NumPy.

**B3. (Beginner → intermediate) Derivatives.** By hand, find the derivative of each, then evaluate it at $x = 2$:
(a) $f(x) = 3x^2 - 4x + 7$ (b) $g(x) = (2x - 1)^3$ (chain rule) (c) $h(x) = 5\ln x$ (d) $k(x) = e^{3x}$ (chain rule)
Verify each with the numerical central difference $\frac{f(x+h) - f(x-h)}{2h}$, $h = 10^{-5}$.

**B4. (Intermediate) Partial derivatives and gradient.** For $J(w, b) = (2w + b - 5)^2$:
(a) find $\frac{\partial J}{\partial w}$ and $\frac{\partial J}{\partial b}$ by hand (chain rule); (b) evaluate the gradient at $(w, b) = (1, 1)$; (c) do one gradient-descent step with $\alpha = 0.1$ and confirm $J$ decreased.

**B5. (Intermediate) Shape reasoning.** A neural-network layer receives a batch $X$ of shape (32, 10), has weights $W$ of shape (10, 4) and bias $\mathbf b$ of shape (4,). (a) What is the shape of $XW + \mathbf b$? (b) Which dimension had to match? (c) What would go wrong with $W$ of shape (4, 10), and how would you fix it? Verify with NumPy.

---

## C. Challenge exercises

**C1. Gradient descent for a quadratic, with learning rates.** Minimise $f(x) = x^2 - 6x + 13$.
(a) Find the minimum analytically (set $f'(x) = 0$). (b) Implement gradient descent from $x_0 = 10$ for 50 steps with $\alpha \in \{0.01, 0.1, 0.5, 0.9, 1.1\}$; report the final $x$ for each. (c) Plot $f(x_t)$ against step for each α on one chart (log y-axis). (d) Explain the behaviour of $\alpha = 0.5$ and $\alpha = 1.1$.

**C2. Simple linear regression by gradient descent on real data.** Using `house_prices.csv` (drop duplicates, rows with missing `size_sqm`, and outliers `price ≥ 1,000,000` or `size_sqm ≥ 1,000`), fit $\text{price} \approx w \cdot \text{size} + b$:
(a) Standardise `size_sqm`. (b) Implement gradient descent on the MSE for 500 epochs with α = 0.1. (c) Convert $w$ and $b$ back to original units and interpret $w$ in a sentence. (d) Compare with `np.polyfit(size, price, 1)`. (e) Plot the data and your fitted line.

---

## D. Mini-quiz

1. $\sum_{i=1}^{3} i^2 =$ (a) 6 (b) 9 (c) 14 (d) 36
2. $(3 \times 2)$ matrix times $(2 \times 5)$ matrix gives: (a) $3 \times 5$ (b) $2 \times 2$ (c) $5 \times 3$ (d) undefined
3. $\frac{d}{dx} x^4 =$ (a) $x^3$ (b) $4x^3$ (c) $4x^4$ (d) $3x^4$
4. The gradient of a function points in the direction of: (a) steepest decrease (b) steepest increase (c) the minimum (d) zero
5. $\ln(1) =$ (a) 1 (b) $e$ (c) 0 (d) undefined
