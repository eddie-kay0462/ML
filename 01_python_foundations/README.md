# Module 1: Python Foundations Refresher

⏱ **Estimated time:** 2 weeks (17–20 hours) · **Prerequisites:** none · **Next:** [Module 2: NumPy](../02_numpy/README.md)

## Why this module exists

Every ML course assumes you can read and write ordinary Python. When an ML tutorial goes wrong for a beginner, the cause is usually not the ML. It's a list being sliced incorrectly, a dictionary key typo, or a function that prints instead of returning. This module removes those obstacles.

## Learning objectives

By the end of this module you can:

- Create variables and work with `int`, `float`, `str`, `bool` and convert between them.
- Use operators correctly, including `/` versus `//`, `=` versus `==`, and `and`/`or`/`not`.
- Choose between lists, tuples, sets and dictionaries, and index/slice sequences.
- Control program flow with `if`/`elif`/`else`, `for`, `while`, `break` and `continue`.
- Write list and dict comprehensions.
- Define functions with parameters, defaults and return values; use lambdas; understand scope.
- Handle exceptions and read tracebacks.
- Import libraries with standard aliases; read and write files.
- Read class-based code (`object.method()`, `object.attribute`) and recognise the `fit`/`predict` pattern.
- Write clean, readable code.

## Files (study in this order)

| # | File | Content | Time |
|---|------|---------|------|
| 1 | [python_foundations_notes.md](python_foundations_notes.md) | Theory and reference: every topic summarised, mistakes catalogue | 1.5 h |
| 2 | [01_basics_and_data_structures.ipynb](01_basics_and_data_structures.ipynb) | Python & why · variables · types · conversion · operators · strings · lists/tuples/sets/dicts · indexing & slicing | 4 h |
| 3 | [02_control_flow_and_functions.ipynb](02_control_flow_and_functions.ipynb) | if/elif/else · for/while · comprehensions · functions · lambda · scope | 4 h |
| 4 | [03_errors_modules_files_oop.ipynb](03_errors_modules_files_oop.ipynb) | exceptions · imports · files · classes/objects · clean code | 3 h |
| 5 | [../exercises/01_python_exercises.md](../exercises/01_python_exercises.md) | 5 conceptual + 5 coding + 2 challenge (+ mini-quiz) | 3 h |

## Priority map

| Topic | Priority |
|-------|----------|
| Variables, data types, type conversion | 🟥 ESSENTIAL |
| Operators | 🟥 ESSENTIAL |
| Strings & f-strings | 🟥 ESSENTIAL |
| Lists, tuples, dictionaries | 🟥 ESSENTIAL |
| Sets | 🟧 IMPORTANT |
| Indexing & slicing | 🟥 ESSENTIAL |
| Conditionals, loops | 🟥 ESSENTIAL |
| List comprehensions | 🟥 ESSENTIAL |
| Functions (params, return, defaults) | 🟥 ESSENTIAL |
| Lambda functions | 🟧 IMPORTANT |
| Scope | 🟧 IMPORTANT |
| Exception handling | 🟧 IMPORTANT (reading tracebacks: 🟥) |
| Imports & aliases | 🟥 ESSENTIAL |
| File handling (plain Python) | 🟧 IMPORTANT |
| OOP: using objects, attributes vs methods | 🟥 ESSENTIAL |
| OOP: writing classes, inheritance | 🟦 OPTIONAL |
| Clean code / PEP 8 | 🟧 IMPORTANT |

## ✔ Checkpoint: move on when you can...

- [ ] Explain the difference between a list and a tuple, and give an ML example of each.
- [ ] Predict the output of `nums[1:4]`, `nums[::-1]` and `nums[-2:]` without running code.
- [ ] Write a function that takes two lists and returns the accuracy between them.
- [ ] Explain why `x = model.fit` and `x = model.fit(X, y)` are different.
- [ ] Score ≥ 70% on the Module 1 exercises.
