# Part A: Linear Algebra for Machine Learning

**Why linear algebra?** ML represents data as **vectors** (one sample) and **matrices** (a dataset), and models as operations on them. You need to *recognise* and *reason about* these objects. Heavy computation is the computer's job. The NumPy side of everything here is in [Module 2, notebook 03](../02_numpy/03_linear_algebra_with_numpy.ipynb) and in this module's notebook.

---

## A1. Scalars, vectors and matrices 🟥

| Object | Notation | Example | ML meaning |
|--------|----------|---------|------------|
| Scalar | $a$ (italic, lowercase) | $3.5$ | learning rate, loss value, one feature |
| Vector | $\mathbf v$ (bold lowercase) | $\begin{bmatrix}2\\1\\3\end{bmatrix}$ | one sample's features; the weights $\mathbf w$; targets $\mathbf y$ |
| Matrix | $A$ (capital) | $\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}$ | the dataset $X$; a layer's weight matrix $W$ |

**Geometric intuition:** a vector with 2 components is an arrow (or a point) in the plane; with 3 components, in 3-D space. A sample with 20 features is a point in 20-dimensional space. We can't picture it, but the maths works the same way. "Similar samples are close together" is the idea behind k-nearest-neighbours and clustering.

```
  y ▲
    │      • v = (3, 2)
  2 ┤     ╱
    │    ╱
  1 ┤   ╱
    │  ╱
    └─┼──┼──┼───▶ x
        1  2  3
```

## A2. Vector dimensions 🟥

The **dimension** of a vector is its number of components: $\mathbf v \in \mathbb R^3$ means "$\mathbf v$ is a list of 3 real numbers". By convention, vectors in maths are **column vectors** (written vertically). In NumPy a 1-D array of shape `(3,)` plays this role.

## A3. Matrix dimensions 🟥

A matrix with $m$ rows and $n$ columns is "$m \times n$" (rows first, **always**). $A_{ij}$ is the entry in row $i$, column $j$.

$$X = \begin{bmatrix} x_{11} & x_{12} & \cdots & x_{1d}\\ x_{21} & x_{22} & \cdots & x_{2d}\\ \vdots & & \ddots & \vdots\\ x_{n1} & x_{n2} & \cdots & x_{nd}\end{bmatrix} \in \mathbb R^{n \times d}$$

Row $i$ = sample $i$; column $j$ = feature $j$.

## A4. Vector addition and subtraction 🟥

Same dimension required; component by component:
$$\begin{bmatrix}1\\2\end{bmatrix} + \begin{bmatrix}3\\-1\end{bmatrix} = \begin{bmatrix}4\\1\end{bmatrix}$$

Geometrically, put the arrows head to tail. **Subtraction** $\mathbf a - \mathbf b$ gives the arrow from $\mathbf b$ to $\mathbf a$, and its length is the **distance** between the two points.

*ML:* the error vector $\mathbf y - \hat{\mathbf y}$; the gradient-descent update $\mathbf w - \alpha\nabla J$; centring data $\mathbf x - \boldsymbol\mu$.

## A5. Scalar multiplication 🟥

Multiply every component: $3\begin{bmatrix}1\\2\end{bmatrix} = \begin{bmatrix}3\\6\end{bmatrix}$. This stretches the arrow (or flips it, if the scalar is negative).

*ML:* scaling a gradient by the learning rate: $\alpha \nabla J$.

## A6. Vector length (norm) 🟧

$$\|\mathbf v\| = \sqrt{v_1^2 + v_2^2 + \dots + v_n^2}$$
This is Pythagoras in $n$ dimensions. $\|(3, 4)\| = 5$. The distance between points is $\|\mathbf a - \mathbf b\|$.

*ML:* Euclidean distance in kNN; L2 regularisation penalises $\|\mathbf w\|^2$; normalising vectors to unit length.

## A7. Dot product 🟥🟥

$$\mathbf a \cdot \mathbf b = \mathbf a^T\mathbf b = \sum_{i=1}^{n} a_i b_i$$

$[1, 2, 3]\cdot[4, 5, 6] = 4 + 10 + 18 = 32$. The result is a **scalar**.

**Two interpretations:**
1. **Weighted sum.** $\mathbf w \cdot \mathbf x$ scores a sample by weighting each feature. *This is the heart of linear models and neurons.*
2. **Alignment.** $\mathbf a\cdot\mathbf b = \|\mathbf a\|\|\mathbf b\|\cos\theta$. Positive means the vectors point the same way, zero means perpendicular, negative means opposite. Dividing by the norms gives **cosine similarity**, used for comparing documents, embeddings and recommendations.

## A8. Matrix multiplication 🟥🟥

For $A$ ($m \times n$) and $B$ ($n \times p$):
$$(AB)_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} = (\text{row } i \text{ of } A)\cdot(\text{column } j \text{ of } B)$$

```
        (m × n) · (n × p) = (m × p)
               └─ must ─┘
                 match
```

$$\begin{bmatrix}1&2\\3&4\end{bmatrix}\begin{bmatrix}5\\6\end{bmatrix} = \begin{bmatrix}1\cdot5 + 2\cdot6\\3\cdot5 + 4\cdot6\end{bmatrix} = \begin{bmatrix}17\\39\end{bmatrix}$$

**Properties:**
- **Not commutative:** $AB \neq BA$ in general (often $BA$ doesn't even exist).
- Associative: $(AB)C = A(BC)$.
- Matrix × vector = a **new vector**: the matrix *transforms* the vector (rotates, stretches, projects it).

**The single most important equation in introductory ML:**
$$\hat{\mathbf y} = X\mathbf w + b \qquad (n\times d)(d) \rightarrow (n)$$
Every sample's prediction, in one operation. A neural-network layer is the same with a weight matrix: $H = XW + \mathbf b$, $(n \times d)(d \times h) \to (n \times h)$.

## A9. Transpose 🟥

$A^T$ swaps rows and columns: $(A^T)_{ij} = A_{ji}$; shape $m \times n \to n \times m$.
$$\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix}^T = \begin{bmatrix}1&4\\2&5\\3&6\end{bmatrix}$$

Rules: $(A^T)^T = A$; $(AB)^T = B^TA^T$ (order reverses). A column vector transposed is a row vector, so $\mathbf a^T\mathbf b$ is the dot product written as a matrix product: $(1\times n)(n\times 1) = (1 \times 1)$.

*ML:* $X^TX$ ($d \times d$) appears in the normal equation for linear regression and in covariance matrices; transposes fix mismatched shapes in gradient formulas, e.g. $\nabla_{\mathbf w} J = \frac{2}{n}X^T(\hat{\mathbf y} - \mathbf y)$.

## A10. Identity matrix 🟧

$I_n$: square, 1s on the diagonal, 0s elsewhere. $AI = IA = A$; it's the matrix "1".
$$I_3 = \begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix}$$

The **inverse** $A^{-1}$ (when it exists, only for square matrices) satisfies $AA^{-1} = I$. 🟦 It appears in the closed-form solution of linear regression, $\mathbf w = (X^TX)^{-1}X^T\mathbf y$; in practice libraries solve this more stably without forming the inverse.

## A11. Understanding matrix shapes: the survival skill 🟥🟥

When reading any formula, annotate the shapes:

| Expression | Shapes | Result |
|------------|--------|--------|
| $X\mathbf w$ | $(n\times d)(d)$ | $(n)$: one prediction per sample |
| $\mathbf w^T\mathbf x$ | $(d)\cdot(d)$ | scalar: one prediction |
| $X^T\mathbf e$ | $(d\times n)(n)$ | $(d)$: one gradient entry per weight |
| $X^TX$ | $(d\times n)(n\times d)$ | $(d\times d)$ |
| $XW + \mathbf b$ | $(n\times d)(d\times h) + (h)$ | $(n\times h)$ |

If the shapes don't work out on paper, the code won't run either.

## A12. Eigenvalues and eigenvectors: basic intuition 🟦

Most vectors change **direction** when a matrix multiplies them. An **eigenvector** of a square matrix $A$ is a special direction that only gets **stretched or shrunk**, not rotated:
$$A\mathbf v = \lambda\mathbf v$$
The **eigenvalue** $\lambda$ is the stretch factor.

*Example:* $A = \begin{bmatrix}2&0\\0&3\end{bmatrix}$ stretches the x-direction by 2 and the y-direction by 3. So $[1,0]$ is an eigenvector with $\lambda = 2$, and $[0,1]$ one with $\lambda = 3$. The vector $[1,1]$ becomes $[2,3]$: its direction changed, so it's not an eigenvector.

**Where you'll meet it:** **Principal Component Analysis (PCA).** The eigenvectors of a dataset's covariance matrix are the directions along which the data varies most, and the eigenvalues say how much variance lies along each. PCA keeps the top few directions to reduce the number of features. You only need this intuition before your ML course.

```
     data cloud stretched along a diagonal
          .  . ..:.
        . .:::::::.  ↗  1st eigenvector (direction of most variance, large λ)
      ..::::::::.
      .:::::.  .    ↖  2nd eigenvector (perpendicular, small λ)
```
