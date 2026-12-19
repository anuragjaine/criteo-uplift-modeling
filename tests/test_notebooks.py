from __future__ import annotations

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def test_new_notebooks_are_valid_and_use_reusable_pipeline():
    expectations = {
        "07-evaluation-qini-auuc.ipynb": "run_evaluation",
        "08-business-strategy-and-roi.ipynb": "run_business_analysis",
    }
    for filename, function_name in expectations.items():
        notebook = nbformat.read(ROOT / "notebooks" / filename, as_version=4)
        nbformat.validate(notebook)
        source = "\n".join(cell.source for cell in notebook.cells)
        assert function_name in source
        assert notebook.cells
        assert all(not cell.get("outputs") for cell in notebook.cells if cell.cell_type == "code")
