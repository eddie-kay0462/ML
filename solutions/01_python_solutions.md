# Module 1 Solutions: Python Foundations

[Back to exercises](../exercises/01_python_exercises.md)

> Every code block below is self-contained and has been executed. Your solution may differ and still be correct. Compare the *outputs*.

---

## A. Conceptual answers

**A1.** `=` is **assignment**: it stores a value under a name (`score = 90`). `==` is **comparison**: it asks whether two values are equal and returns `True`/`False` (`score == 90`). Writing `if score = 90:` is a `SyntaxError`.

**A2.**
- (a) Image shape → **tuple** `(28, 28)`: a fixed record that shouldn't change.
- (b) Loss per epoch → **list**: ordered and growing (`losses.append(loss)`).
- (c) Unique labels → **set**: automatically removes duplicates; fast membership tests.
- (d) Hyperparameters → **dict** `{"max_depth": 5, "n_estimators": 100}`: look up a value by its name.

**A3.** A **parameter** is the variable name in the function definition (`def f(x):`, where `x` is a parameter); an **argument** is the actual value passed in a call (`f(5)`, where `5` is an argument). A function with no `return` returns `None`.

**A4.** `a` is `[1, 2, 3, 4]`. `b = a` doesn't copy the list; both names refer to the **same** list object, so changing it through `b` is visible through `a`. Use `b = a.copy()` (or `list(a)`, or `a[:]`) to get an independent list.

**A5.** `fit` is a **method** (a function belonging to the object), called with parentheses and arguments. `shape` is an **attribute** (stored data), accessed without parentheses. Writing `df.shape()` raises `TypeError: 'tuple' object is not callable`.

---

## B. Coding solutions

**B1.**
```python
raw = ["12", "7.5", "3", "10.25"]
values = [float(v) for v in raw]
total = sum(values)
average = total / len(values)
print(values)
print(f"sum = {total}, average = {average:.2f}")
```
Output: `[12.0, 7.5, 3.0, 10.25]` and `sum = 32.75, average = 8.19`.

**B2.**
```python
data = list(range(10, 101, 10))
print(data[:3])          # [10, 20, 30]
print(data[-2:])         # [90, 100]
print(data[::2])         # [10, 30, 50, 70, 90]
print(data[::-1])        # [100, 90, ..., 10]
split = int(len(data) * 0.8)
train, test = data[:split], data[split:]
print(train, test)       # 8 values, 2 values
```

**B3.**
```python
labels = ["spam", "ham", "ham", "spam", "ham", "ham", "spam", "ham"]

counts = {}
for label in labels:
    counts[label] = counts.get(label, 0) + 1
print(counts)                                    # {'spam': 3, 'ham': 5}
print(f"spam proportion: {counts['spam'] / len(labels):.3f}")   # 0.375

counts_1line = {label: labels.count(label) for label in set(labels)}
print(counts_1line == counts)                    # True
```

**B4.**
```python
def precision_recall(y_true, y_pred):
    """Return (precision, recall) for binary 0/1 labels."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"length mismatch: {len(y_true)} vs {len(y_pred)}")
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 1)
    fp = sum(1 for t, p in zip(y_true, y_pred) if t == 0 and p == 1)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t == 1 and p == 0)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return precision, recall

p, r = precision_recall([1, 0, 1, 1, 0, 1], [1, 0, 0, 1, 1, 1])
print(f"precision = {p:.2f}, recall = {r:.2f}")   # TP=3, FP=1, FN=1 -> 0.75, 0.75

try:
    precision_recall([1, 0], [1])
except ValueError as e:
    print("ValueError:", e)
```
Guarding against division by zero (`if (tp + fp) > 0`) is good practice: a model that never predicts 1 has no defined precision.

**B5.**
```python
students = [("Ama", 82), ("Kofi", 67), ("Esi", 91), ("Yaw", 58), ("Akua", 74)]

passed_70 = [name for name, score in students if score >= 70]
print(passed_70)                                         # ['Ama', 'Esi', 'Akua']

ranked = sorted(students, key=lambda s: s[1], reverse=True)
print(ranked)                                            # Esi 91, Ama 82, Akua 74, Kofi 67, Yaw 58

status = {name: ("pass" if score >= 60 else "fail") for name, score in students}
print(status)                                            # only Yaw fails
```

---

## C. Challenge solutions

**C1.**
```python
readings = ["21.5", "22.1", "error", "", "23.0", "-999", "22.8", None, "21.9"]
MISSING_CODE = -999.0

def clean_readings(values):
    """Return only valid float readings."""
    valid = []
    for v in values:
        try:
            x = float(v)               # float(None) -> TypeError; float("error") / float("") -> ValueError
        except (ValueError, TypeError):
            continue
        if x == MISSING_CODE:
            continue
        valid.append(x)
    return valid

def summarise(values):
    valid = clean_readings(values)
    return {
        "count": len(valid),
        "mean": round(sum(valid) / len(valid), 3) if valid else None,
        "min": min(valid) if valid else None,
        "max": max(valid) if valid else None,
        "n_invalid": len(values) - len(valid),
    }

summary = summarise(readings)
for key, value in summary.items():
    print(f"{key:>9}: {value}")
```
Output: count 5, mean 22.26, min 21.5, max 23.0, n_invalid 4.
Key points: catch **both** `ValueError` and `TypeError`; treat the sentinel `-999` explicitly; handle the empty case.

**C2.**
```python
class MajorityClassifier:
    """Always predicts the most frequent training label (a baseline)."""

    def __init__(self):
        self.majority_ = None

    def fit(self, y):
        counts = {}
        for label in y:
            counts[label] = counts.get(label, 0) + 1
        self.majority_ = max(counts, key=counts.get)     # key with the largest count
        return self

    def predict(self, n):
        if self.majority_ is None:
            raise RuntimeError("call fit() before predict()")
        return [self.majority_] * n

    def score(self, y_true):
        preds = self.predict(len(y_true))
        return sum(p == t for p, t in zip(preds, y_true)) / len(y_true)

clf = MajorityClassifier().fit(["cat", "dog", "cat", "cat", "bird"])
print("majority:", clf.majority_)                       # cat
print("predict(3):", clf.predict(3))
print("accuracy:", clf.score(["cat", "dog", "dog", "cat"]))   # 0.5

try:
    MajorityClassifier().predict(2)
except RuntimeError as e:
    print("RuntimeError:", e)
```
**Why a baseline?** Any real model must beat "always predict the most common class". On imbalanced data (e.g. 95% "not fraud") this trivial model already scores 95% accuracy, which shows why accuracy alone can be misleading. scikit-learn provides it as `DummyClassifier(strategy="most_frequent")`.

---

## D. Mini-quiz answers

1. **(b)** `float`. `/` always returns a float.
2. **(b)** `"at"`. Indices 1 and 2.
3. **(c)** tuple.
4. **(a)** `[0, 3]`. `range(6)` stops at 5.
5. **(b)** `d["z"]`. `get` returns `None`; `in` returns `False`.
