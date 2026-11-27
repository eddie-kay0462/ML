# Part C: Basic Mathematical Concepts and ML Notation

Read this **first** in Module 6: it gives you the vocabulary used in Parts A and B. Computations are demonstrated in [01_math_for_ml_in_python.ipynb](01_math_for_ml_in_python.ipynb).

---

## C1. Algebraic manipulation 🟥

Algebra means manipulating equations while keeping both sides equal: **whatever you do to one side, do to the other.**

| Goal | Example |
|------|---------|
| Isolate a variable | $y = 2x + 3 \;\Rightarrow\; y - 3 = 2x \;\Rightarrow\; x = \frac{y-3}{2}$ |
| Expand | $(a + b)^2 = a^2 + 2ab + b^2$; $(y - \hat y)^2 = y^2 - 2y\hat y + \hat y^2$ |
| Factor | $3x + 6 = 3(x + 2)$ |
| Fractions | $\frac{a}{b} + \frac{c}{b} = \frac{a + c}{b}$; $\frac{a/b}{c} = \frac{a}{bc}$ |

*ML example:* standardisation $z = \frac{x - \mu}{\sigma}$. Solving for $x$ gives $x = \mu + z\sigma$. That's how you **undo** scaling to turn standardised predictions back into real units.

## C2. Exponents 🟥

$a^n$ means $a$ multiplied by itself $n$ times.

| Rule | Example |
|------|---------|
| $a^m \cdot a^n = a^{m+n}$ | $2^3 \cdot 2^2 = 2^5 = 32$ |
| $\frac{a^m}{a^n} = a^{m-n}$ | $10^5/10^2 = 10^3$ |
| $(a^m)^n = a^{mn}$ | $(3^2)^3 = 3^6$ |
| $a^0 = 1$ | |
| $a^{-n} = \frac{1}{a^n}$ | $10^{-3} = 0.001$ (a typical learning rate!) |
| $a^{1/2} = \sqrt a$ | $9^{1/2} = 3$ |

**The exponential function** $e^x$, where $e \approx 2.71828$: always positive, grows very fast, $e^0 = 1$. Written `np.exp(x)`.

*ML:* scientific notation for learning rates (`1e-3`), squared errors, the sigmoid $\frac{1}{1 + e^{-z}}$, softmax, exponential decay of learning rates.

## C3. Logarithms 🟥

The logarithm answers: *"what power do I raise the base to, to get this number?"*
$$\log_b(x) = y \iff b^y = x$$
$\log_{10}(1000) = 3$ because $10^3 = 1000$. The **natural log** $\ln x = \log_e x$ is the default in ML and in `np.log`.

| Rule | Why it's useful |
|------|-----------------|
| $\log(ab) = \log a + \log b$ | turns **products into sums**, which are numerically stable |
| $\log(a/b) = \log a - \log b$ | |
| $\log(a^n) = n \log a$ | |
| $\log(1) = 0$; $\log(x) < 0$ for $0 < x < 1$ | log of a probability is negative |
| $\log(x)$ undefined for $x \le 0$ | why we clip probabilities away from 0 |
| $\ln(e^x) = x$ | log and exp undo each other |

```
 log(x)                 grows quickly at first, then slowly:
   ▲               ____...---
   │        _..--''              log(1) = 0
 0 ┼──────/────────────────▶ x   log(10) ≈ 2.30
   │     /                       log(100) ≈ 4.61   (100× bigger, only 2× the log)
   │    |
   │    |   → −∞ as x → 0
```

*ML:*
1. **Log transforms** compress right-skewed features (prices, incomes): $\log(1+x)$ is `np.log1p`.
2. **Log-loss / cross-entropy** for classification: $-\left[y\log\hat p + (1-y)\log(1-\hat p)\right]$.
3. **Log-likelihood:** multiplying many small probabilities underflows to 0, but adding logs doesn't.

## C4. Summation and product notation 🟥🟥

$$\sum_{i=1}^{n} x_i = x_1 + x_2 + \dots + x_n$$

Read it as: "**sum** over $i$ from 1 to $n$ of $x_i$". It's a `for` loop, or simply `np.sum(x)`.

| Notation | Meaning | NumPy |
|----------|---------|-------|
| $\sum_{i=1}^{n} x_i$ | sum | `x.sum()` |
| $\frac{1}{n}\sum_{i=1}^{n} x_i$ | mean | `x.mean()` |
| $\sum_{i=1}^{n} (y_i - \hat y_i)^2$ | sum of squared errors | `((y - y_hat)**2).sum()` |
| $\sum_{j=1}^{d} w_j x_j$ | weighted sum = dot product | `w @ x` |
| $\sum_i c\,x_i = c\sum_i x_i$ | constants come out | |
| $\sum_i (a_i + b_i) = \sum_i a_i + \sum_i b_i$ | sums split | |
| $\prod_{i=1}^{n} x_i$ | product $x_1 \cdot x_2 \cdots x_n$ | `np.prod(x)` |

**Mean squared error decoded:**
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}\left(y_i - \hat y_i\right)^2$$
"For each of the $n$ samples, take the error (true minus predicted), square it, add them all up, divide by $n$."

## C5. Functions and notation commonly used in ML 🟥

| Symbol | Read as | Meaning in ML |
|--------|---------|---------------|
| $x$, $\mathbf x$ | x, "bold x" | a feature value; a feature **vector** (one sample) |
| $X$ | capital X | the feature **matrix** (all samples), shape $n \times d$ |
| $x_i$ or $\mathbf x^{(i)}$ | x sub i; x superscript i | the $i$-th sample (course-dependent) |
| $x_{ij}$ | x i j | feature $j$ of sample $i$ = `X[i, j]` |
| $y$, $\mathbf y$ | y | target(s) / true labels |
| $\hat y$ | "y-hat" | **prediction** (the hat means "estimated") |
| $w$, $\mathbf w$, $\theta$, $\beta$ | weights, theta, beta | model **parameters** learned from data |
| $b$, $w_0$, $\beta_0$ | bias, intercept | constant term |
| $n$ or $m$ | | number of samples |
| $d$ or $p$ | | number of features |
| $f(\mathbf x)$, $h_\theta(\mathbf x)$ | "f of x", "h theta of x" | the model / hypothesis function |
| $L$, $J(\theta)$, $\mathcal L$ | loss, cost | quantity to **minimise** in training |
| $\nabla J$ | "nabla J", gradient | vector of partial derivatives |
| $\alpha$ or $\eta$ | alpha, eta | learning rate |
| $\lambda$ | lambda | regularisation strength |
| $\sigma(\cdot)$ | sigma | sigmoid function (also used for std, from context) |
| $\mathbf a^T$ | a transpose | transpose |
| $\|\mathbf x\|$, $\|\mathbf x\|_2$ | norm | length of a vector |
| $\in$ | "in" | is an element of: $y \in \{0, 1\}$ |
| $\mathbb R^d$ | R d | the set of vectors of $d$ real numbers |
| $\arg\min_\theta J(\theta)$ | arg min | the value of θ that minimises $J$ |
| $:=$ or $\leftarrow$ | "is updated to" | assignment in algorithms |
| $\approx$, $\propto$ | approximately; proportional to | |
| $E[X]$, $P(A)$ | expectation, probability | Module 5 |

## C6. Reading equations in ML tutorials: a method 🟥

1. **Identify every symbol.** Is it a scalar, vector or matrix? What's its shape?
2. **Read it aloud** in words.
3. **Check the shapes** line up (Module 2 rules).
4. **Plug in tiny numbers** by hand, or in NumPy.
5. **Translate to code.** If the code reproduces your hand calculation, you've understood it.

**Worked example: linear regression**
$$\hat{\mathbf y} = X\mathbf w + b, \qquad J(\mathbf w, b) = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat y_i)^2$$

1. $X$: matrix $n \times d$; $\mathbf w$: vector $d$; $b$: scalar; $\hat{\mathbf y}$: vector $n$; $J$: scalar.
2. "Predictions equal the data matrix times the weights plus the bias. The cost is the mean of the squared errors."
3. $(n \times d)(d) \to (n)$, plus a scalar broadcast → $(n)$ ✔
4. With $X = \begin{bmatrix}1 & 2\\ 3 & 4\end{bmatrix}$, $\mathbf w = [0.5, 1]$, $b = 1$: $\hat{\mathbf y} = [1\cdot0.5 + 2\cdot1 + 1,\; 3\cdot0.5 + 4\cdot1 + 1] = [3.5, 6.5]$.
5. `y_hat = X @ w + b; J = np.mean((y - y_hat) ** 2)`

**Worked example: logistic regression**
$$\hat p = \sigma(\mathbf w^T\mathbf x + b) = \frac{1}{1 + e^{-(\mathbf w^T\mathbf x + b)}}$$
"Compute the weighted sum (a dot product plus bias), then squash it into (0, 1) with the sigmoid to get a probability." Code: `p = 1 / (1 + np.exp(-(x @ w + b)))`.
