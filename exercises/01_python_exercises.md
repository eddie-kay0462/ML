# Module 1 Exercises: Python Foundations

[Solutions](../solutions/01_python_solutions.md) · Covers notebooks 01–03 of [Module 1](../01_python_foundations/README.md)

---

## A. Conceptual questions (beginner)

**A1.** What is the difference between `=` and `==`? Give an example of each.

**A2.** You need to store (a) the shape of an image, (b) the training loss after each epoch, (c) the set of unique class labels, (d) a model's hyperparameters by name. Which collection type would you use for each, and why?

**A3.** Explain the difference between a *parameter* and an *argument*, and what a function returns if it has no `return` statement.

**A4.** After `a = [1, 2, 3]` and `b = a`, you run `b.append(4)`. What is `a`, and why? How would you avoid this?

**A5.** In the expression `model.fit(X, y)` and in `df.shape`, which one is a method and which is an attribute? How can you tell?

---

## B. Practical coding exercises

**B1. (Beginner) Type conversion.** Given `raw = ["12", "7.5", "3", "10.25"]`, produce a list of floats, then print their sum and their average rounded to 2 decimals using an f-string.

**B2. (Beginner) Slicing.** Given `data = list(range(10, 101, 10))` (i.e. `[10, 20, ..., 100]`), use slicing to get: (a) the first three values, (b) the last two, (c) every second value starting from the first, (d) the list reversed, (e) an 80/20 train/test split.

**B3. (Beginner → intermediate) Dictionary counting.** Given
```python
labels = ["spam", "ham", "ham", "spam", "ham", "ham", "spam", "ham"]
```
build a dictionary with the count of each label **using a loop**, then compute the proportion of "spam". Finally, write the same counting in one line with a dictionary comprehension over `set(labels)`.

**B4. (Intermediate) Functions.** Write a function `precision_recall(y_true, y_pred)` that takes two equal-length lists of 0/1 labels and returns a tuple `(precision, recall)`, where
- precision = true positives / (true positives + false positives)
- recall = true positives / (true positives + false negatives)

Raise a `ValueError` if the lists have different lengths. Test it with `y_true = [1, 0, 1, 1, 0, 1]` and `y_pred = [1, 0, 0, 1, 1, 1]`.

**B5. (Intermediate) Comprehensions and lambda.** Given
```python
students = [("Ama", 82), ("Kofi", 67), ("Esi", 91), ("Yaw", 58), ("Akua", 74)]
```
(a) use a list comprehension to get the names of students scoring ≥ 70; (b) sort the list by score, highest first, using `sorted` with a `lambda`; (c) build a dict `{name: "pass"/"fail"}` with a dict comprehension (pass mark 60).

---

## C. Challenge exercises (introductory practical application)

**C1. Robust data parser.** You receive sensor readings as strings:
```python
readings = ["21.5", "22.1", "error", "", "23.0", "-999", "22.8", None, "21.9"]
```
`-999` is the sensor's code for "no reading". Write a function `clean_readings(values)` that returns a list containing only the valid floats (skip invalid, empty, `None` and `-999` values), using `try/except`. Then write `summarise(values)` that returns a dictionary with keys `count`, `mean`, `min`, `max` and `n_invalid` (the number of rejected entries). Print the summary nicely.

**C2. A tiny class in scikit-learn style.** Write a class `MajorityClassifier` with:
- `fit(self, y)`: learns the most frequent label in `y` and stores it in `self.majority_`; returns `self`.
- `predict(self, n)`: returns a list of `n` copies of `majority_` (raise a `RuntimeError` if `fit` hasn't been called).
- `score(self, y_true)`: returns the accuracy of always predicting `majority_` on `y_true`.

Fit it on `["cat", "dog", "cat", "cat", "bird"]` and score it on `["cat", "dog", "dog", "cat"]`. Why is this kind of model a useful **baseline** in ML?

---

## D. Mini-quiz

1. `type(10 / 2)` is: (a) `int` (b) `float` (c) `str` (d) error
2. `"Data"[1:3]` is: (a) `"Da"` (b) `"at"` (c) `"ata"` (d) `"ta"`
3. Which is **immutable**? (a) list (b) dict (c) tuple (d) set
4. `[x for x in range(6) if x % 3 == 0]` gives: (a) `[0, 3]` (b) `[3]` (c) `[0, 3, 6]` (d) `[1, 2, 4, 5]`
5. Which line raises a `KeyError`? (a) `d.get("z")` (b) `d["z"]` (when "z" isn't a key) (c) `"z" in d` (d) `d.keys()`
