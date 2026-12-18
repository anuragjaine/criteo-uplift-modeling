import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_evaluation_notebook_code_cells_compile():
    notebook_path = ROOT / "notebooks" / "07-evaluation-and-business-impact.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert code_cells, "Notebook should contain executable code cells"
    for index, cell in enumerate(code_cells):
        source = "".join(cell["source"])
        compile(source, f"{notebook_path.name}:cell-{index}", "exec")


def test_streamlit_app_compiles():
    app_path = ROOT / "streamlit_app" / "app.py"
    compile(app_path.read_text(encoding="utf-8"), str(app_path), "exec")
