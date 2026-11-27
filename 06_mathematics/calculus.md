# Part B: Calculus for Machine Learning

**Why calculus?** Training a model means **adjusting its parameters to make the error smaller**. Calculus tells us *which direction* to adjust each parameter and *by how much*. That's all of it: derivatives → gradients → gradient descent. You need to understand the ideas and recognise the notation. You will rarely compute derivatives by hand in practice, because libraries do it automatically.

Code for every idea here is in [01_math_for_ml_in_python.ipynb](01_math_for_ml_in_python.ipynb).

---

## B1. Functions 🟥

A **function** takes an input and produces exactly one output: $f(x) = x^2$ maps $3 \mapsto 9$.
In Python: `def f(x): return x ** 2`.

Common shapes in ML:

| Function | Formula | Shape | Where |
|----------|---------|-------|-------|
| Linear | $f(x) = wx + b$ | straight line | linear regression |
| Quadratic | $f(x) = (x - 3)^2$ | U-shaped bowl, minimum at 3 | squared-error loss |
| Exponential | $e^x$ | rapid growth | sigmoid, softmax |
| Logarithm | $\ln x$ | slow growth | log-loss |
| Sigmoid | $\frac{1}{1+e^{-x}}$ | S-curve from 0 to 1 | logistic regression |
| ReLU | $\max(0, x)$ | flat then linear | neural networks |

## B2. Independent and dependent variables 🟥

In $y = f(x)$, $x$ is the **independent** variable (input, what you choose or observe) and $y$ is the **dependent** variable (output; it depends on $x$).

*ML:* features are the independent variables; the target is the dependent variable. **But in training, the roles shift:** the loss $J$ is a function of the **parameters** $\mathbf w$ (the data is held fixed), and we're looking for the $\mathbf w$ that makes $J$ smallest.

## B3. Graphs of functions 🟥

A graph plots all the points $(x, f(x))$. From a graph you can read:
- where the function is **increasing** or **decreasing**;
- where it reaches a **minimum** or **maximum**;
- how **steep** it is at each point.

```
 J(w) ▲  loss as a function of one weight
      │\                    /
      │ \                  /
      │  \                /      the goal of training:
      │   \__          __/       find the w at the bottom
      │      ‾‾‾‾‾‾‾‾‾‾
      └────────────●──────────▶ w
                 minimum
```

## B4. Slopes 🟥

For a straight line, the **slope** is rise over run:
$$\text{slope} = \frac{\Delta y}{\Delta x} = \frac{y_2 - y_1}{x_2 - x_1}$$
Slope 2 means $y$ increases by 2 for each unit increase in $x$. A negative slope means it decreases; zero means flat.

*ML:* in $\hat y = wx + b$, the weight $w$ **is** a slope: "each extra m² adds $w$ to the price".

## B5. Derivatives 🟥🟥

A curve's steepness changes from point to point. The **derivative** $f'(x)$ (also written $\frac{df}{dx}$) is the slope of the curve **at a single point**: the slope of the tangent line there. It's the limit of the slope between two points as they get infinitely close:
$$f'(x) = \lim_{h \to 0}\frac{f(x + h) - f(x)}{h}$$

You can approximate it numerically with a tiny $h$, which is a handy way to check your work (see the notebook).

**Rules you should recognise:**

| Function | Derivative | Example |
|----------|-----------|---------|
| constant $c$ | $0$ | $\frac{d}{dx}5 = 0$ |
| $x^n$ | $nx^{n-1}$ | $\frac{d}{dx}x^3 = 3x^2$ |
| $cx$ | $c$ | $\frac{d}{dx}4x = 4$ |
| $e^x$ | $e^x$ | |
| $\ln x$ | $1/x$ | |
| sum $f + g$ | $f' + g'$ | $\frac{d}{dx}(x^2 + 3x) = 2x + 3$ |
| constant multiple $c\,f$ | $c\,f'$ | |
| sigmoid $\sigma(x)$ | $\sigma(x)(1 - \sigma(x))$ | used in logistic regression and neural networks |

*Worked example:* $f(x) = (x - 3)^2 = x^2 - 6x + 9$, so $f'(x) = 2x - 6$.
- At $x = 5$: $f'(5) = 4 > 0$. The function is **increasing**, so moving **left** decreases it.
- At $x = 1$: $f'(1) = -4 < 0$. The function is **decreasing**, so moving **right** decreases it.
- At $x = 3$: $f'(3) = 0$. Flat: **the minimum**.

**Key insight:** to decrease a function, step **opposite to the sign of the derivative**. That's gradient descent in one sentence.

## B6. Derivatives as rates of change 🟥

$f'(x)$ answers: *"If I nudge $x$ by a tiny amount, how much does $f$ change, per unit of nudge?"*
- Position → derivative = velocity. Cost of production → derivative = marginal cost.
- **ML:** $\frac{dJ}{dw}$ = "how much the loss changes if I nudge this weight". A large magnitude means the loss is very sensitive to this weight.

## B7. Partial derivatives 🟥

Models have **many** parameters. A **partial derivative** measures the rate of change with respect to **one** variable while holding all others fixed. Notation: $\frac{\partial f}{\partial x}$ ("partial f, partial x").

*Example:* $f(x, y) = x^2 + 3xy + y^2$.
- $\frac{\partial f}{\partial x} = 2x + 3y$ (treat $y$ as a constant).
- $\frac{\partial f}{\partial y} = 3x + 2y$ (treat $x$ as a constant).
At $(1, 2)$: $\frac{\partial f}{\partial x} = 8$, $\frac{\partial f}{\partial y} = 7$.

## B8. Gradients 🟥🟥

The **gradient** collects all the partial derivatives into one vector:
$$\nabla f = \begin{bmatrix}\frac{\partial f}{\partial x_1}\\ \vdots \\ \frac{\partial f}{\partial x_n}\end{bmatrix}$$

**Meaning:** the gradient points in the direction of **steepest increase**. Its negative, $-\nabla f$, points **downhill**, the direction of steepest decrease.

*Mountain analogy:* standing on a foggy hillside, you can't see the valley, but you can feel the slope under your feet. Step in the steepest downhill direction, then repeat.

For linear regression with MSE, $J(\mathbf w, b) = \frac{1}{n}\sum_i(\hat y_i - y_i)^2$ where $\hat y_i = \mathbf w^T\mathbf x_i + b$, the gradient is:
$$\frac{\partial J}{\partial \mathbf w} = \frac{2}{n}X^T(\hat{\mathbf y} - \mathbf y), \qquad \frac{\partial J}{\partial b} = \frac{2}{n}\sum_i(\hat y_i - y_i)$$
You don't need to derive this, but you should be able to check the shapes: $(d\times n)(n) = (d)$, one entry per weight ✔.

## B9. The chain rule 🟥

For **composed** functions (a function of a function), $y = f(g(x))$:
$$\frac{dy}{dx} = \frac{dy}{dg}\cdot\frac{dg}{dx}$$
"The outer derivative (evaluated at the inner function) times the inner derivative."

*Example:* $y = (3x + 1)^2$. Outer: $u^2 \to 2u$; inner: $u = 3x + 1 \to 3$. So $\frac{dy}{dx} = 2(3x+1)\cdot 3 = 6(3x + 1)$.

*ML example:* the squared error of one prediction, $L = (wx + b - y)^2$. Inner: $e = wx + b - y$, with $\frac{\partial e}{\partial w} = x$. Outer: $L = e^2$, with $\frac{dL}{de} = 2e$.
$$\frac{\partial L}{\partial w} = 2e\cdot x = 2(wx + b - y)\,x$$

**Why it's essential:** a neural network is a long chain of composed functions (layer after layer). **Backpropagation** is just the chain rule applied systematically from the loss backwards through each layer. Libraries like PyTorch do it automatically ("autograd").

## B10. Basic intuition behind optimisation 🟥

**Optimisation** means finding the input that makes a function as small (or large) as possible:
$$\mathbf w^* = \arg\min_{\mathbf w} J(\mathbf w)$$

- At a minimum of a smooth function, the derivative (gradient) is **zero**.
- **Convex** functions (bowl-shaped, like MSE for linear regression) have **one** minimum, which is the global one.
- **Non-convex** functions (neural network losses) can have many local minima and flat regions. Gradient descent still works well in practice, but doesn't guarantee the global best.

```
   convex                       non-convex
   \         /                  \    /\      /\    /
    \       /                    \__/  \    /  \__/
     \_____/                     local  \__/
        ↑                               global
   single minimum
```

## B11. Gradient descent 🟥🟥

The algorithm that trains most ML models:

```
1. Start with some initial parameters w (e.g. zeros or small random numbers).
2. Repeat:
       compute predictions and the loss J(w)
       compute the gradient ∇J(w)
       w := w − α · ∇J(w)          ← step downhill
3. Stop when the loss stops decreasing (or after a fixed number of steps).
```

$$\mathbf w_{\text{new}} = \mathbf w_{\text{old}} - \alpha\,\nabla J(\mathbf w_{\text{old}})$$

The **learning rate** $\alpha$ controls the step size:

| α | Behaviour |
|---|-----------|
| too small | tiny steps: converges, but very slowly |
| about right | steady, fast convergence |
| too large | overshoots the minimum, oscillates, or **diverges** (the loss explodes) |

```
 too small        about right        too large
 \    /           \       /           \       /
  \  /             \     /         ●───\──────/──●   bouncing
   •••••••→         •  •              \    /     outward...
                    \ •/
```

**Variants** (you'll meet them in your course): **batch** GD (gradient on all data), **stochastic** GD (one sample per step), **mini-batch** GD (small batches, the standard choice), and adaptive optimisers such as **Adam**.

**Why feature scaling matters for gradient descent:** if one feature ranges 0–1 and another 0–100,000, the loss surface is a long, thin valley, and gradient descent zig-zags slowly. Standardising features makes the valley rounder, so convergence is much faster (demonstrated in the notebook). This is a key reason for scaling in Module 7.
