"""The notebook carries its own copy of the analysis so that it runs alone in Colab. Both copies must agree."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def functions(source): return {n.name: ast.dump(n) for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}


def test_notebook_uses_the_same_analysis():
    cells = json.loads((ROOT/"notebooks/run_documents.ipynb").read_text(encoding="utf-8"))["cells"]
    nb = {}
    for c in cells:
        if c["cell_type"] == "code": nb.update(functions("".join(c["source"])))
    pkg = functions((ROOT/"calibration_floor/estimation.py").read_text(encoding="utf-8"))
    for name in ("recal", "sigma", "contracts", "auc", "analyse"): assert nb[name] == pkg[name], name
