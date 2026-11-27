# Python Foundations: Theory Notes and Reference

These notes are the **conceptual companion** to the three notebooks. Read them first for the ideas, then use the notebooks for runnable examples with real outputs. Come back here later as a quick reference.

---

## 1. The mental model: names, values, types

Python programs manipulate **values** (objects in memory). **Variables** are names that *refer* to values. Every value has a **type** that determines which operations are allowed.

```
 name ──refers to──▶ value  (has a type)
 price ────────────▶ 249.99 (float)
 city  ────────────▶ "Accra" (str)
```

Two consequences you must internalise:

1. **Assignment never copies.** `b = a` makes `b` refer to the *same* object. For mutable objects (lists, dicts, NumPy arrays, DataFrames) a change through one name is visible through the other. Use `.copy()` when you need independence.
2. **The type decides the behaviour.** `"3" + "4"` is `"34"` (joining text), but `3 + 4` is `7`. When results look strange, check `type(x)`.

## 2. Data types and conversion 🟥

| Type | Literal | Convert with | Notes |
|------|---------|--------------|-------|
| `int` | `42` | `int("42")`, `int(3.9)` → `3` | `int()` on a float **truncates** toward zero |
| `float` | `3.14`, `1e-3` | `float("2.5")` | approximate: `0.1 + 0.2 != 0.3` |
| `str` | `"hi"`, `'hi'` | `str(42)` | immutable |
| `bool` | `True`, `False` | `bool(x)` | `0`, `""`, `[]`, `{}`, `None` are falsy |
| `None` | `None` | – | "no value"; test with `x is None` |

> **🔗 Why This Matters for ML:** files deliver numbers as text, and ML models need numbers. Converting types is step one of data cleaning. Floats being approximate is why model results are compared with tolerances.

## 3. Operators 🟥

| Group | Operators | Remember |
|-------|-----------|----------|
| Arithmetic | `+ - * / // % **` | `/` always returns a float; `**` is power (not `^`) |
| Comparison | `== != < > <= >=` | always produce `bool`; chaining works: `0 <= p <= 1` |
| Logical | `and or not` | in pandas/NumPy you'll use `& | ~` instead (Module 3) |
| Assignment | `= += -= *= /=` | `=` assigns, `==` compares |
| Membership | `in`, `not in` | `"a" in "cat"`, `3 in [1, 2, 3]` |
| Identity | `is`, `is not` | use only for `None`: `x is None` |

Precedence (high → low): `**` → `* / // %` → `+ -` → comparisons → `not` → `and` → `or`. When in doubt, use parentheses.

## 4. Strings 🟥

Most-used methods: `.strip()`, `.lower()`, `.upper()`, `.title()`, `.replace(a, b)`, `.split(sep)`, `sep.join(list)`, `.startswith()`, `.endswith()`, `.count()`, `.find()`, plus `len(s)` and `in`.

f-strings: `f"{value}"`, `f"{x:.2f}"` (2 decimals), `f"{x:.1%}"` (percentage), `f"{n:,}"` (thousands separator), `f"{s:>10}"` (right-align in 10 characters).

## 5. Collections 🟥

| | list | tuple | set | dict |
|-|------|-------|-----|------|
| Literal | `[1, 2]` | `(1, 2)` | `{1, 2}` | `{"k": 1}` |
| Empty | `[]` | `()` | `set()` ⚠️ not `{}` | `{}` |
| Ordered | ✅ | ✅ | ❌ | ✅ |
| Mutable | ✅ | ❌ | ✅ | ✅ |
| Duplicates | ✅ | ✅ | ❌ | unique keys |
| Access | by position | by position | membership only | by key |
| ML example | list of losses per epoch | array shape `(100, 4)` | unique class labels | hyperparameters |

**Key list methods:** `append`, `extend`, `insert`, `remove`, `pop`, `sort` (in place), `sorted()` (new list), `index`, `count`, `copy`.
**Key dict methods:** `d[key]`, `d.get(key, default)`, `d.keys()`, `d.values()`, `d.items()`, `d.update()`, `d.pop(key)`, `key in d`.

## 6. Indexing and slicing 🟥

```
 s = [ 'a', 'b', 'c', 'd', 'e' ]
        0    1    2    3    4
       -5   -4   -3   -2   -1

 s[1:4]   -> ['b','c','d']    start included, stop EXCLUDED
 s[:2]    -> ['a','b']        first two
 s[-2:]   -> ['d','e']        last two
 s[::2]   -> ['a','c','e']    every 2nd
 s[::-1]  -> reversed
```

Length of `s[a:b]` is `b - a` (when both are in range). This same rule carries over directly to NumPy (`X[:, 1:3]`) and pandas (`df.iloc[0:5]`).

## 7. Control flow 🟥

- `if / elif / else`: only the **first** true branch runs. Indentation (4 spaces) defines blocks.
- `for item in iterable:` loops over items. Use `range(n)` for counting, `enumerate(seq)` for (index, item), `zip(a, b)` for parallel iteration.
- `while condition:` repeats until the condition is false. Make sure something inside changes the condition.
- `break` leaves the loop; `continue` jumps to the next iteration.

> **🔗 Why This Matters for ML:** training loops (`for epoch in range(100)`), early stopping (`break`), and thresholding predictions (`1 if p >= 0.5 else 0`) are all control flow. But for numeric arrays, **prefer vectorised NumPy over Python loops**. It's typically 10–100× faster.

## 8. Comprehensions 🟥

```python
[expr for x in items]                    # transform
[expr for x in items if cond]            # filter + transform
{k_expr: v_expr for x in items}          # dict comprehension
```

## 9. Functions 🟥

```python
def name(required, optional=default):
    """Docstring."""
    ...
    return value          # without return -> None
```

- **Parameter** = name in the definition; **argument** = value passed in the call.
- Positional arguments come first, keyword arguments (`decimals=3`) after.
- A function can return several values as a tuple: `return a, b` → `x, y = f()`.
- Avoid mutable defaults (`def f(items=[])`). Use `None` instead.

**Lambda** 🟧: `lambda x: x * 2` is a one-expression function, used mainly as an argument: `sorted(data, key=lambda r: r[1])`, `df["col"].apply(lambda v: ...)`.

**Scope** 🟧: names created inside a function are local. Functions can read globals but assigning creates a new local. Pass data in through parameters and out through `return`.

## 10. Exceptions 🟧

Read tracebacks **bottom-up**. Handle specific, expected failures:

```python
try:
    value = float(text)
except ValueError:
    value = None
```

Raise errors for invalid input: `raise ValueError("explain the problem")`.

## 11. Modules and imports 🟥

```python
import numpy as np                 # standard aliases: np, pd, plt
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path           # import specific names
```

## 12. Files 🟧

```python
with open("file.txt", "w") as f:   # "r" read, "w" overwrite, "a" append
    f.write("text\n")
```

Everything read from a text file is a `str`. In practice you'll load data with `pd.read_csv()`.

## 13. Object-oriented basics 🟥 (using) / 🟦 (designing)

- **Class** = blueprint; **object** = instance; **attribute** = data (`df.shape`, no parentheses); **method** = function attached to an object (`df.head()`, with parentheses).
- `__init__` runs on creation; `self` refers to the instance.
- The scikit-learn pattern: `model = Model(params)` → `model.fit(X, y)` → `model.predict(X_new)` → learned attributes end in `_` (`model.coef_`).

## 14. Clean code 🟧

Descriptive `snake_case` names · constants in `UPPER_CASE` · small single-purpose functions · docstrings · imports at the top · comments explain *why* · consistent spacing (PEP 8).

---

## Catalogue of common beginner mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| `"Age: " + 21` | `TypeError: can only concatenate str` | `f"Age: {21}"` or `str(21)` |
| `if x = 5:` | `SyntaxError` | `==` for comparison |
| Off-by-one slicing | missing last element | remember `stop` is excluded |
| `b = a` then modifying `b` | `a` also changes | `b = a.copy()` |
| `s.upper()` without assigning | string unchanged | `s = s.upper()` |
| Function prints instead of returns | result is `None` | use `return` |
| Calling `df.shape()` | `TypeError: 'tuple' object is not callable` | attributes have no `()` |
| Forgetting `()` on a method | `<bound method ...>` printed | `df.head()` |
| Comparing floats with `==` | unexpected `False` | `math.isclose(a, b)` |
| Bare `except:` | bugs silently hidden | catch specific exceptions |
| Mixed tabs/spaces | `IndentationError` | use 4 spaces |
| Empty set as `{}` | it's a dict | `set()` |
| Running notebook cells out of order | mysterious `NameError` or wrong values | Restart & Run All |

---

**Practice:** notebooks [01](01_basics_and_data_structures.ipynb) → [02](02_control_flow_and_functions.ipynb) → [03](03_errors_modules_files_oop.ipynb), then [exercises](../exercises/01_python_exercises.md).
