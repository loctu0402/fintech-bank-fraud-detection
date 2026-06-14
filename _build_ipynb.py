"""Build the single combined analysis notebook.

Reads `notebooks/01_eda.py` ... `05_deliver.py`, concatenates them via jupytext
into one Jupyter notebook, then executes the whole thing top-to-bottom so the
HTML version downstream renders all charts and printouts.

Output: `fraud_analysis.ipynb` at the project root.
"""
import sys
import tempfile
from pathlib import Path

import jupytext
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = ROOT / "notebooks"
STAGES = ["01_eda.py", "02_prep.py", "03_model.py", "04_eval.py", "05_deliver.py"]

OUT_PATH = ROOT / "fraud_analysis.ipynb"


def load_cells(py_path: Path):
    """Return the cells of a jupytext-formatted .py file."""
    return jupytext.read(py_path).cells


def main(execute: bool = True):
    combined = nbformat.v4.new_notebook()
    combined.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    combined.metadata["language_info"] = {"name": "python"}

    combined.cells.append(nbformat.v4.new_markdown_cell(
        "# Fintech Bank Fraud Detection - End-to-End Notebook\n\n"
        "Single notebook combining M1 (EDA + preprocessing) through "
        "M5 (executive summary + production handoff)."
    ))

    for stage in STAGES:
        path = NOTEBOOKS / stage
        if not path.exists():
            print(f"[skip] {stage} not found")
            continue
        cells = load_cells(path)
        combined.cells.extend(cells)
        print(f"[merged] {stage} ({len(cells)} cells)")

    nbformat.write(combined, OUT_PATH)
    print(f"\nWrote unexecuted notebook -> {OUT_PATH}")

    if execute:
        print("Executing notebook end-to-end (this can take several minutes)...")
        client = NotebookClient(
            combined,
            timeout=900,
            kernel_name="python3",
            resources={"metadata": {"path": str(NOTEBOOKS)}},
        )
        client.execute()
        nbformat.write(combined, OUT_PATH)
        print(f"Executed notebook saved -> {OUT_PATH}")


if __name__ == "__main__":
    execute = "--no-execute" not in sys.argv
    main(execute=execute)
