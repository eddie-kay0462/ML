# Environment Setup

This guide gets you from nothing to running the handbook's notebooks. Allow 20–40 minutes.

## Key terms first

| Term | Meaning |
|------|---------|
| **Python interpreter** | The program that reads and runs Python code. |
| **Package / library** | Code someone else wrote that you can install and reuse (e.g. NumPy). |
| **pip** | Python's standard tool for installing packages. |
| **Virtual environment** | An isolated folder with its own Python and packages, so projects don't interfere with each other. |
| **Jupyter Notebook (`.ipynb`)** | An interactive document mixing code cells, their output and text. The standard tool for data science learning. |
| **Kernel** | The Python process that runs a notebook's code behind the scenes. |
| **Terminal** | A text window where you type commands (Terminal on macOS/Linux, PowerShell or Command Prompt on Windows). |

---

## Option A: Python + venv (recommended, lightweight)

### 1. Install Python 3.11 or newer

- **Windows / macOS:** download from <https://www.python.org/downloads/>.
  On Windows, **tick "Add python.exe to PATH"** in the installer.
- **Linux:** usually pre-installed; otherwise `sudo apt install python3 python3-venv python3-pip`.

Check in a terminal:

```bash
python --version      # Windows
python3 --version     # macOS / Linux
```

You should see `Python 3.11.x` or higher.

### 2. Create a virtual environment inside the handbook folder

```bash
cd path/to/ml-foundations-handbook
python -m venv .venv          # use python3 on macOS/Linux
```

### 3. Activate it

```bash
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Windows (Command Prompt)
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate
```

Your prompt now begins with `(.venv)`. **Activate it every time** you open a new terminal to work on the handbook.

### 4. Install the libraries

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Launch Jupyter

```bash
jupyter lab
```

A browser tab opens. Navigate to `01_python_foundations/` and open the first notebook.

---

## Option B: Anaconda / Miniconda

If you prefer conda (common in universities):

```bash
conda create -n mlprep python=3.12 numpy pandas matplotlib openpyxl scipy scikit-learn jupyterlab -y
conda activate mlprep
jupyter lab
```

---

## Option C: No installation (Google Colab)

Go to <https://colab.research.google.com>, choose **File → Upload notebook**, and upload any `.ipynb` file from this handbook. Colab already includes NumPy, pandas, Matplotlib, SciPy and scikit-learn.
**Note:** you must also upload the CSV file a notebook uses and change the path from `../datasets/file.csv` to `file.csv`.

---

## Verify your setup

Run this in a notebook cell or in `python`:

```python
import sys
import numpy as np
import pandas as pd
import matplotlib
import scipy
import sklearn

print("Python    :", sys.version.split()[0])
print("NumPy     :", np.__version__)
print("pandas    :", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("SciPy     :", scipy.__version__)
print("sklearn   :", sklearn.__version__)
```

If all six lines print without errors, you're ready.

## Jupyter basics in 60 seconds

| Action | How |
|--------|-----|
| Run the current cell | `Shift + Enter` |
| Insert a cell below | `Esc` then `B` |
| Change a cell to Markdown | `Esc` then `M` |
| Change a cell to Code | `Esc` then `Y` |
| Restart and run everything | Menu: **Kernel → Restart Kernel and Run All Cells** |

> ⚠️ **Common notebook mistake:** running cells out of order. A variable defined in cell 10 doesn't exist if you've only run cells 1–5. If you get a confusing `NameError`, restart the kernel and run all cells from the top.

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'pandas'` | The virtual environment isn't active, or Jupyter is using a different kernel. Activate `.venv` and run `pip install -r requirements.txt` again. |
| `'python' is not recognized` (Windows) | Re-run the installer and tick "Add to PATH", or use `py` instead of `python`. |
| `FileNotFoundError` when loading a CSV | Notebooks use paths like `../datasets/...` relative to their own folder. Launch Jupyter from the handbook root and open notebooks from their folders. |
| Plots don't appear | Make sure the cell ends with `plt.show()`. |
| Excel loading fails | `pip install openpyxl`. |
